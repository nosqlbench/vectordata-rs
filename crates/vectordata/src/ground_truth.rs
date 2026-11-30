// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. Ground truth as what it means: the neighbors a row
//! names, how many there are, and the rows a predicate admits.
//!
//! A ground-truth facet is a file of fixed-width rows, one per query.
//! A row has as many slots as the facet is wide, and names fewer
//! neighbors than that when fewer exist — a predicate that admits
//! three rows has three nearest neighbors, whatever depth was asked
//! for. The slots left over hold a sentinel.
//!
//! What a sentinel is, where it may sit, and what the entries before
//! it must be is the **definition of a ground-truth row**. It is stated
//! here, once, so that no reader of a dataset restates it:
//!
//! > A row's **live neighbors** are its entries before the first
//! > negative entry, in rank order. Every entry from there to the end
//! > of the row is exactly `-1`. Each live neighbor is a position in
//! > the profile's base vectors — at least zero and less than the base
//! > count — and no neighbor appears twice.
//!
//! The same definition holds for the unfiltered truth
//! (`neighbor_indices`) and for both filtered truths
//! (`prefiltered_neighbor_indices`, `postfiltered_neighbor_indices`).
//!
//! ## Verified where it is published, relied on where it is read
//!
//! That a dataset's rows meet the definition is established **once**,
//! by verification: [`TestDataView::verify`], which `veks check` runs,
//! holds every row of every truth to it ([`live_depth`]) and the
//! filtered truths to the rows their predicates admit. The readers
//! here are what a measurement reads through, and they do not
//! establish it again: [`GroundTruth::neighbors`] returns the entries
//! before the first negative one, and [`OrdinalSet::contains`] is a
//! binary search that relies on the order. Re-checking a published
//! guarantee per row would spend the measurement's own time on it.
//!
//! - [`GroundTruth`] reads a facet's rows as live neighbors, and counts
//!   its [coverage](GroundTruth::coverage) at a depth.
//! - [`AdmittedRows`] reads `metadata_results`: the base positions each
//!   query's predicate admits, as an [`OrdinalSet`] a caller can keep
//!   and ask for membership.
//!
//! ## Positions are within the profile's base
//!
//! Every position these facets hold counts from the first base vector
//! of the profile. The dataset pipeline writes the unfiltered and
//! prefiltered truths that way and writes the admitted rows as
//! positions in the metadata facet; the two agree when the profile's
//! base starts at the start of its file, which is every profile the
//! pipeline lays out. A profile whose base window starts past zero has
//! filtered facets in two numberings, so the filtered readers here
//! refuse it ([`Error::IncoherentFacet`])
//! rather than hand back positions that do not line up.
//!
//! (`docs/design/srd-ground-truth-rows.md`.)

use std::sync::Arc;

use crate::dataset::facet::FacetShape;
use crate::records::{RecordFacet, SharedBytes};
use crate::typed_access::ElementType;
use crate::view::{TestDataView, TestDataViewExt};
use crate::{Error, Result, VectorReader};

/// Which ground truth of a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TruthKind {
    /// The exact nearest neighbors of each query among every base
    /// vector: `neighbor_indices`.
    Unfiltered,
    /// The exact nearest neighbors among the base vectors the query's
    /// predicate admits — what a filtering index must reproduce:
    /// `prefiltered_neighbor_indices`.
    Prefiltered,
    /// The unfiltered neighbors with those the predicate does not admit
    /// removed — the most a search that filters after ranking can
    /// return: `postfiltered_neighbor_indices`.
    Postfiltered,
}

impl TruthKind {
    /// Every kind.
    pub const ALL: [TruthKind; 3] = [TruthKind::Unfiltered, TruthKind::Prefiltered, TruthKind::Postfiltered];

    /// The facet holding this truth's neighbor positions.
    pub fn indices_facet(self) -> &'static str {
        match self {
            TruthKind::Unfiltered => "neighbor_indices",
            TruthKind::Prefiltered => "prefiltered_neighbor_indices",
            TruthKind::Postfiltered => "postfiltered_neighbor_indices",
        }
    }

    /// The facet holding this truth's distances, row for row.
    pub fn distances_facet(self) -> &'static str {
        match self {
            TruthKind::Unfiltered => "neighbor_distances",
            TruthKind::Prefiltered => "prefiltered_neighbor_distances",
            TruthKind::Postfiltered => "postfiltered_neighbor_distances",
        }
    }

    /// Whether the truth depends on a predicate.
    pub fn is_filtered(self) -> bool {
        !matches!(self, TruthKind::Unfiltered)
    }
}

/// The facet holding, per query, the base positions its predicate
/// admits.
pub const ADMITTED_FACET: &str = "metadata_results";

/// Where a row departs from the definition of a ground-truth row, and
/// how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowDefect {
    /// The position in the row.
    pub position: usize,
    /// Which part of the definition the entry there breaks.
    pub kind: DefectKind,
    /// What is wrong there, in words.
    pub defect: String,
}

/// The part of the row definition a defect breaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefectKind {
    /// Padding that is not a tail of `-1`: a neighbor after the
    /// sentinel, or a negative entry other than `-1`. In an admitted
    /// row, a negative position or a record that is not whole.
    Padding,
    /// A position that names no base vector.
    OutOfRange,
    /// A neighbor named twice. In an admitted row, positions that are
    /// not strictly ascending.
    Repeated,
}

/// How many neighbors a ground-truth row names: the number of entries
/// before its first negative one.
///
/// The read. It relies on the row meeting the [definition](self),
/// which verification establishes; [`live_depth`] is the check.
///
/// ```
/// use vectordata::ground_truth::live_prefix;
/// assert_eq!(live_prefix(&[7, 2, 9, -1, -1]), 3);
/// assert_eq!(live_prefix(&[7, 2, 9]), 3);
/// assert_eq!(live_prefix(&[-1, -1]), 0);
/// ```
#[inline]
pub fn live_prefix(row: &[i64]) -> usize {
    row.iter().position(|&e| e < 0).unwrap_or(row.len())
}

/// A ground-truth row's live depth, **checked** against the whole
/// [definition](self): what verification runs on every row.
///
/// `row` is the row as stored, and `base_count` the number of base
/// vectors in the profile. The live neighbors are `row[..depth]`.
///
/// ```
/// use vectordata::ground_truth::live_depth;
/// assert_eq!(live_depth(&[7, 2, 9, -1, -1], 10), Ok(3));
/// assert_eq!(live_depth(&[7, 2, 9], 10), Ok(3), "a full row");
/// assert_eq!(live_depth(&[-1, -1], 10), Ok(0), "a row with no neighbor");
/// // A sentinel inside a row, and anything but -1 as one, are defects.
/// assert_eq!(live_depth(&[7, -1, 9], 10).unwrap_err().position, 2);
/// assert_eq!(live_depth(&[7, -2], 10).unwrap_err().position, 1);
/// // So are a position past the base and a neighbor named twice.
/// assert_eq!(live_depth(&[7, 10], 10).unwrap_err().position, 1);
/// assert_eq!(live_depth(&[7, 2, 7], 10).unwrap_err().position, 2);
/// ```
pub fn live_depth(row: &[i64], base_count: u64) -> std::result::Result<usize, RowDefect> {
    let depth = row.iter().position(|&e| e < 0).unwrap_or(row.len());
    for (position, &entry) in row.iter().enumerate().skip(depth) {
        if entry != -1 {
            return Err(RowDefect {
                position,
                kind: DefectKind::Padding,
                defect: if entry < 0 {
                    format!("holds {entry}; the only sentinel is -1")
                } else {
                    format!(
                        "holds {entry} after the sentinel at position {depth}; a row's neighbors come \
                         before its padding, never after"
                    )
                },
            });
        }
    }
    for (position, &entry) in row[..depth].iter().enumerate() {
        if entry as u64 >= base_count {
            return Err(RowDefect {
                position,
                kind: DefectKind::OutOfRange,
                defect: format!("holds {entry}, which names no base vector of {base_count}"),
            });
        }
        // Rows are a hundred or so wide; a scan of what came before is
        // cheaper than a set and allocates nothing.
        if let Some(first) = row[..position].iter().position(|&e| e == entry) {
            return Err(RowDefect {
                position,
                kind: DefectKind::Repeated,
                defect: format!("names base vector {entry}, which position {first} already names"),
            });
        }
    }
    Ok(depth)
}

/// How a ground truth covers a depth: how many of its rows have that
/// many neighbors, and the best score any search could reach against
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coverage {
    /// The depth asked about.
    pub k: usize,
    /// The facet's rows: its queries.
    pub rows: u64,
    /// Rows with at least `k` live neighbors.
    pub full: u64,
    /// Rows with no live neighbor.
    pub empty: u64,
    /// Live neighbors within the first `k` of every row, summed: the
    /// numerator of the ceiling.
    pub live: u64,
}

impl Coverage {
    /// The **ceiling**: the recall at `k` a perfect search scores when
    /// every row is scored out of `k`. One for a truth whose every row
    /// is full; less by exactly the share of slots no neighbor exists
    /// for. `1.0` for a facet with no rows.
    pub fn ceiling(&self) -> f64 {
        let slots = self.rows * self.k as u64;
        if slots == 0 { 1.0 } else { self.live as f64 / slots as f64 }
    }
}

/// Where the profile's base vectors start in their file: the start of
/// the window `base_vectors` declares, or zero.
fn base_window_start<V: TestDataView + ?Sized>(view: &V) -> Result<u64> {
    let manifest = view.facet_manifest();
    let Some(base) = manifest.get("base_vectors") else { return Ok(0) };
    Ok(veks_apicore::view::facet_declared_window(base)?
        .0
        .first()
        .map(|interval| interval.min_incl)
        .unwrap_or(0))
}

/// Refuse a filtered facet on a profile whose base does not start at
/// the start of its file. See the [module](self).
fn require_base_from_zero<V: TestDataView + ?Sized>(view: &V, facet: &str) -> Result<()> {
    let start = base_window_start(view)?;
    if start != 0 {
        return Err(Error::IncoherentFacet {
            facet: facet.to_string(),
            reason: format!(
                "the profile's base vectors start at {start} of their file, and a filtered ground \
                 truth and the admitted rows it was computed from are numbered consistently only \
                 for a base that starts at 0"
            ),
        });
    }
    Ok(())
}

/// A profile's ground truth, read as live neighbors.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use vectordata::ground_truth::{GroundTruth, TruthKind};
/// # let tmp = tempfile::tempdir()?;
/// # let dir = tmp.path();
/// # let rows: [[i32; 3]; 3] = [[4, 1, 7], [2, -1, -1], [-1, -1, -1]];
/// # let mut bytes = Vec::new();
/// # for row in rows { bytes.extend_from_slice(&3i32.to_le_bytes()); for e in row { bytes.extend_from_slice(&e.to_le_bytes()); } }
/// # std::fs::write(dir.join("f.ivec"), bytes)?;
/// # std::fs::write(dir.join("dataset.yaml"),
/// #     "name: g\nprofiles:\n  default:\n    base_count: 8\n    prefiltered_neighbor_indices: f.ivec\n")?;
/// let view = vectordata::TestDataGroup::load(dir.to_str().unwrap())?.profile("default").unwrap();
/// // Three queries, depth 3: the predicates admit many rows, one row, none.
/// let truth = GroundTruth::open(&*view, TruthKind::Prefiltered)?;
/// assert_eq!((truth.queries(), truth.width()), (3, 3));
/// assert_eq!(truth.neighbors(0)?, [4, 1, 7]);
/// assert_eq!(truth.neighbors(1)?, [2]);          // the padding is not a neighbor
/// assert_eq!(truth.depth(2)?, 0);
///
/// let at3 = truth.coverage(3, &mut vectordata::NoProgress)?;
/// assert_eq!((at3.full, at3.empty, at3.live), (1, 1, 4));
/// assert_eq!(at3.ceiling(), 4.0 / 9.0);          // the best any search can score at 3
/// let at1 = truth.coverage(1, &mut vectordata::NoProgress)?;
/// assert_eq!((at1.full, at1.empty), (2, 1));     // a row with one neighbor is full at depth 1
/// # Ok(()) }
/// ```
pub struct GroundTruth {
    kind: TruthKind,
    rows: Arc<dyn VectorReader<i64>>,
}

impl std::fmt::Debug for GroundTruth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroundTruth")
            .field("kind", &self.kind)
            .field("queries", &self.queries())
            .field("width", &self.width())
            .finish()
    }
}

impl GroundTruth {
    /// Open `kind` of `view`'s ground truths.
    ///
    /// Reads the facet's header; no row is read until one is asked
    /// for. A filtered kind on a profile whose base does not start at
    /// zero is refused ([`Error::IncoherentFacet`]) — a property of
    /// the profile's declaration, checked here once.
    pub fn open<V: TestDataView + ?Sized>(view: &V, kind: TruthKind) -> Result<Self> {
        let facet = kind.indices_facet();
        if kind.is_filtered() {
            require_base_from_zero(view, facet)?;
        }
        // Any integer type reads as i64. An unsigned file cannot hold a
        // sentinel, so every entry of it is a neighbor.
        let rows = view.facet_as::<i64>(facet)?;
        Ok(GroundTruth { kind, rows })
    }

    /// Which truth this is.
    pub fn kind(&self) -> TruthKind {
        self.kind
    }

    /// How many rows the facet has: one per query.
    pub fn queries(&self) -> usize {
        self.rows.count()
    }

    /// How many slots a row has: the depth the truth was computed to.
    /// A row may name fewer neighbors than this; see
    /// [`depth`](Self::depth).
    pub fn width(&self) -> usize {
        self.rows.dim()
    }

    /// The live neighbors of `query`, in rank order, into `out`.
    /// Returns how many there are.
    ///
    /// `out` is cleared and refilled, so one buffer serves a loop. The
    /// row is not checked: see the [module](self) on where that is
    /// done.
    pub fn neighbors_into(&self, query: usize, out: &mut Vec<u64>) -> Result<usize> {
        let row = self.rows.get(query)?;
        let depth = live_prefix(&row);
        out.clear();
        out.extend(row[..depth].iter().map(|&e| e as u64));
        Ok(depth)
    }

    /// The live neighbors of `query`, in rank order.
    pub fn neighbors(&self, query: usize) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        self.neighbors_into(query, &mut out)?;
        Ok(out)
    }

    /// The **live depth** of `query`'s row: how many neighbors it
    /// names.
    ///
    /// For the prefiltered truth this is how many rows a correct
    /// filtered search returns at this depth — the lesser of the width
    /// and the number of rows the query's predicate admits.
    pub fn depth(&self, query: usize) -> Result<usize> {
        Ok(live_prefix(&self.rows.get(query)?))
    }

    /// How the facet covers depth `k`: full rows, empty rows and the
    /// [ceiling](Coverage::ceiling).
    ///
    /// Reads every row once. `k` may be less than the
    /// [width](Self::width), in which case a row is full when it has at
    /// least `k` neighbors; a `k` past the width is refused, since the
    /// facet says nothing beyond its own depth.
    ///
    /// `progress` hears `(label, done, total)` in rows. A facet of ten
    /// thousand queries at depth one hundred is four megabytes; a
    /// remote one is fetched to be read.
    pub fn coverage(&self, k: usize, progress: &mut dyn crate::ProgressSink) -> Result<Coverage> {
        let (rows, width) = (self.queries(), self.width());
        let facet = self.kind.indices_facet();
        if k == 0 || k > width {
            return Err(Error::Other(format!(
                "facet '{facet}' holds {width} neighbors per row and cannot say how it covers depth {k}"
            )));
        }
        let label = format!("coverage of {facet}");
        let mut coverage = Coverage { k, rows: rows as u64, full: 0, empty: 0, live: 0 };
        let per_block = (SCAN_BLOCK / width).max(1);
        let mut block = vec![0i64; per_block * width];
        let mut done = 0usize;
        progress.report(&label, 0, rows as u64);
        while done < rows {
            let got = self.rows.read_into(done, &mut block)?;
            if got == 0 {
                break;
            }
            for row in block[..got * width].chunks_exact(width) {
                let depth = live_prefix(row);
                coverage.live += depth.min(k) as u64;
                coverage.full += (depth >= k) as u64;
                coverage.empty += (depth == 0) as u64;
            }
            done += got;
            progress.report(&label, done as u64, rows as u64);
        }
        Ok(coverage)
    }
}

/// Indices per scan block: 64 Ki.
const SCAN_BLOCK: usize = 1 << 16;

/// The base positions one query's predicate admits: a set to ask for
/// membership, and a list to read in order.
///
/// It has no lifetime — `Clone + Send + Sync + 'static`, and a clone
/// shares its storage — so a caller may read it before issuing a query
/// and consult it when the results come back, on any thread. It is one
/// record of `metadata_results` behind its shared owner: the mapping
/// itself when the facet is mapped, so making one copies nothing.
///
/// The positions are **strictly ascending**, which is what makes
/// membership a binary search. That order is a publishing guarantee:
/// the evaluator that writes these records refuses to write one out of
/// order, and verification reads them to hold them to it
/// ([`FilteredRows::Every`](crate::verify::FilteredRows::Every)).
/// Making a set does not read the record — a predicate admitting a
/// tenth of a hundred-million-row base has a forty-megabyte record,
/// and a pass over it per query would be the measurement's own time
/// spent re-establishing what is already established.
///
/// ```
/// use vectordata::ground_truth::OrdinalSet;
/// let admitted = OrdinalSet::from_ordinals(&[3, 8, 21]);
/// assert!(admitted.contains(8) && !admitted.contains(9));
/// assert_eq!((admitted.len(), admitted.is_empty()), (3, false));
/// assert_eq!(admitted.iter().collect::<Vec<_>>(), [3, 8, 21]);
/// assert_eq!(format!("{admitted:?}"), "OrdinalSet[3, 8, 21]");
/// ```
#[derive(Clone)]
pub struct OrdinalSet {
    /// Packed little-endian ordinals, each `width` bytes.
    bytes: SharedBytes,
    width: usize,
}

impl OrdinalSet {
    /// A set from ordinals in ascending order, for a test or a caller
    /// with ordinals of its own. Ordinals out of order are sorted and
    /// repeats dropped, so the result is always a well-formed set.
    pub fn from_ordinals(ordinals: &[u64]) -> Self {
        let mut sorted = ordinals.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        OrdinalSet {
            bytes: SharedBytes::from_vec(sorted.iter().flat_map(|o| o.to_le_bytes()).collect()),
            width: 8,
        }
    }

    /// The record as a set, **without** reading it: only that it is a
    /// whole number of integer positions, which its length says.
    fn of_record(bytes: SharedBytes, element: ElementType) -> std::result::Result<Self, RowDefect> {
        let width = element.byte_width();
        if !element.is_integer() {
            return Err(RowDefect {
                position: 0,
                kind: DefectKind::Padding,
                defect: format!("holds {} elements, which are not positions", element.name()),
            });
        }
        if !bytes.len().is_multiple_of(width) {
            return Err(RowDefect {
                position: bytes.len() / width,
                kind: DefectKind::Padding,
                defect: format!("is {} bytes, not a whole number of {width}-byte positions", bytes.len()),
            });
        }
        Ok(OrdinalSet { bytes, width })
    }

    /// Read every position and hold it to the definition: strictly
    /// ascending, at least zero, less than `base_count`. What
    /// verification runs; not part of making or using a set.
    pub(crate) fn check_order(&self, element: ElementType, base_count: u64) -> std::result::Result<(), RowDefect> {
        let width = self.width;
        let signed = matches!(element.kind(), veks_datatypes::ElementKind::Signed);
        let set = self;
        let mut previous: Option<u64> = None;
        for position in 0..set.len() {
            let raw = set.raw(position);
            // A negative position reads as a value above the signed
            // maximum of its width.
            if signed && raw >> (width * 8 - 1) != 0 {
                return Err(RowDefect {
                    position,
                    kind: DefectKind::Padding,
                    defect: "holds a negative position".to_string(),
                });
            }
            if raw >= base_count {
                return Err(RowDefect {
                    position,
                    kind: DefectKind::OutOfRange,
                    defect: format!("holds {raw}, which names no base vector of {base_count}"),
                });
            }
            if previous.is_some_and(|p| p >= raw) {
                return Err(RowDefect {
                    position,
                    kind: DefectKind::Repeated,
                    defect: format!(
                        "holds {raw} after {}; admitted positions are strictly ascending",
                        previous.unwrap_or_default()
                    ),
                });
            }
            previous = Some(raw);
        }
        Ok(())
    }

    /// The element at `index`, zero-extended.
    #[inline]
    fn raw(&self, index: usize) -> u64 {
        let mut le = [0u8; 8];
        let at = index * self.width;
        le[..self.width].copy_from_slice(&self.bytes[at..at + self.width]);
        u64::from_le_bytes(le)
    }

    /// How many positions are admitted.
    pub fn len(&self) -> usize {
        self.bytes.len() / self.width
    }

    /// Whether none is.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Whether `ordinal` is admitted.
    pub fn contains(&self, ordinal: u64) -> bool {
        let (mut lo, mut hi) = (0usize, self.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.raw(mid).cmp(&ordinal) {
                std::cmp::Ordering::Equal => return true,
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        false
    }

    /// The admitted position at `index` of the ascending order.
    pub fn get(&self, index: usize) -> Option<u64> {
        (index < self.len()).then(|| self.raw(index))
    }

    /// The admitted positions, ascending.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        (0..self.len()).map(|i| self.raw(i))
    }
}

impl PartialEq for OrdinalSet {
    /// The same positions, however each is stored.
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl Eq for OrdinalSet {}

impl std::fmt::Debug for OrdinalSet {
    /// The positions themselves, so a failure message or a dry run
    /// shows what was admitted. A long set is cut short, with its size.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const SHOWN: usize = 16;
        write!(f, "OrdinalSet[")?;
        for (i, ordinal) in self.iter().take(SHOWN).enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{ordinal}")?;
        }
        if self.len() > SHOWN {
            write!(f, ", … {} in all", self.len())?;
        }
        write!(f, "]")
    }
}

/// How the admitted rows are stored.
enum AdmittedSource {
    /// A slab: each record the packed 32-bit positions of one query.
    Records(RecordFacet),
    /// A variable-length or fixed integer vector file: each record the
    /// positions of one query, at the file's element type.
    Elements(veks_apicore::reader::AnyVvecReader),
}

/// A profile's `metadata_results`: for each query, the base positions
/// its predicate admits.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use vectordata::ground_truth::AdmittedRows;
/// # let tmp = tempfile::tempdir()?;
/// # let dir = tmp.path();
/// # let rows: [&[i32]; 3] = [&[1, 4, 6], &[], &[7]];
/// # let mut bytes = Vec::new();
/// # for row in rows { bytes.extend_from_slice(&(row.len() as i32).to_le_bytes()); for e in row { bytes.extend_from_slice(&e.to_le_bytes()); } }
/// # std::fs::write(dir.join("r.ivvec"), bytes)?;
/// # std::fs::write(dir.join("dataset.yaml"),
/// #     "name: a\nprofiles:\n  default:\n    base_count: 8\n    metadata_results: r.ivvec\n")?;
/// let view = vectordata::TestDataGroup::load(dir.to_str().unwrap())?.profile("default").unwrap();
/// let admitted = AdmittedRows::open(&*view)?;
/// assert_eq!(admitted.queries(), 3);
///
/// // Read before the query is issued; consulted when its rows return.
/// let set = admitted.get(0)?;
/// assert_eq!(set.len(), 3);
/// assert!(set.contains(4) && !set.contains(5));
/// assert!(admitted.get(1)?.is_empty());
/// # Ok(()) }
/// ```
pub struct AdmittedRows {
    source: AdmittedSource,
    element: ElementType,
}

impl std::fmt::Debug for AdmittedRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmittedRows")
            .field("queries", &self.queries())
            .field("element", &self.element)
            .finish()
    }
}

impl AdmittedRows {
    /// Open `view`'s admitted rows.
    ///
    /// Reads what locating a record needs — a slab's tail, or a vector
    /// file's offset index — and no record until one is asked for. A
    /// profile whose base does not start at zero is refused
    /// ([`Error::IncoherentFacet`]).
    pub fn open<V: TestDataView + ?Sized>(view: &V) -> Result<Self> {
        require_base_from_zero(view, ADMITTED_FACET)?;
        Self::open_any_window(view)
    }

    /// Open the facet without the base-window refusal: for
    /// verification, which reports that condition itself.
    pub(crate) fn open_any_window<V: TestDataView + ?Sized>(view: &V) -> Result<Self> {
        let (source, element) = match view.facet_shape(ADMITTED_FACET)? {
            // The slab form holds packed 32-bit positions; that is the
            // pipeline's encoding and the slab carries no other.
            FacetShape::Records => (
                AdmittedSource::Records(
                    view.open_facet_records(ADMITTED_FACET).map_err(|e| Error::Other(e.to_string()))?,
                ),
                ElementType::I32,
            ),
            FacetShape::Elements => {
                let reader = view.open_vvec_facet_native(ADMITTED_FACET)?;
                let element = reader.element_type();
                (AdmittedSource::Elements(reader), element)
            }
        };
        Ok(AdmittedRows { source, element })
    }

    /// How many rows the facet has: one per query.
    pub fn queries(&self) -> usize {
        match &self.source {
            AdmittedSource::Records(facet) => facet.count().unwrap_or(0) as usize,
            AdmittedSource::Elements(reader) => reader.count(),
        }
    }

    /// The positions `query`'s predicate admits.
    ///
    /// For a mapped facet this locates the record and reads nothing of
    /// it: the set is a handle to the record, and membership a binary
    /// search within it. The record's order is not checked here; see
    /// [`OrdinalSet`]. A record that is not a whole number of positions
    /// is [`Error::MalformedRow`], which its length alone shows.
    pub fn get(&self, query: usize) -> Result<OrdinalSet> {
        OrdinalSet::of_record(self.record(query)?, self.element).map_err(|d| self.malformed(query, d))
    }

    /// The record of `query`, behind its shared owner.
    fn record(&self, query: usize) -> Result<SharedBytes> {
        Ok(match &self.source {
            AdmittedSource::Records(facet) => {
                facet.record_shared(query as u64).map_err(|e| Error::Other(e.to_string()))?
            }
            AdmittedSource::Elements(reader) => SharedBytes::from_vec(reader.get_bytes(query)?),
        })
    }

    fn malformed(&self, query: usize, d: RowDefect) -> Error {
        Error::MalformedRow {
            facet: ADMITTED_FACET.to_string(),
            row: query,
            position: d.position,
            defect: d.defect,
        }
    }

    /// The positions of `query`, read whole and held to strictly
    /// ascending positions of a base of `base_count`: what
    /// verification runs.
    pub(crate) fn get_checked(&self, query: usize, base_count: u64) -> Result<OrdinalSet> {
        let set = self.get(query)?;
        set.check_order(self.element, base_count).map_err(|d| self.malformed(query, d))?;
        Ok(set)
    }

    /// How many positions `query`'s predicate admits.
    ///
    /// Read from the record's extent, not its contents: for a mapped
    /// facet this touches the page that locates the record and nothing
    /// of the record itself.
    pub fn count_at(&self, query: usize) -> Result<usize> {
        match &self.source {
            AdmittedSource::Records(_) => Ok(self.get(query)?.len()),
            AdmittedSource::Elements(reader) => Ok(reader.dim_at(query)?),
        }
    }
}
