// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. Verify that a profile's facets belong together, before
//! a vector of it is used.
//!
//! [`TestDataView::verify`] proves a
//! profile's base, queries and ground truth agree:
//!
//! | Check | What it proves |
//! |-------|----------------|
//! | V1 | every facet opens: a positive dimension and a whole number of records |
//! | V2 | the queries have the base's dimension |
//! | V3 | a ground truth has one row per query (equal, not at least) |
//! | V4 | a ground truth's rows are not empty |
//! | V5 | every ground-truth row meets the [row definition](crate::ground_truth): neighbors before padding, the padding `-1`, each neighbor a base vector (`0..base count`) named once |
//! | V6 | a ground truth's distances have its rows and its width, and are `+∞` exactly where its row is padding |
//! | V7 | a declared `base_count` is the base's record count |
//! | V10 | the filtered truths agree with the rows their predicates admit (`metadata_results`), and the profile's base starts at zero |
//!
//! V5 is the one check that proves the truth was computed against this
//! base: one pass over `queries × k` indices, reported through
//! [`VerifyProgress`]. It holds all three truths to one definition.
//!
//! V10 is what ties a filtered truth to its predicate: one admitted row
//! per query; a prefiltered row with exactly as many neighbors as its
//! width and its predicate allow, every one of them admitted; a
//! postfiltered row equal to the unfiltered row with what is not
//! admitted removed. The admitted rows of a large profile run to tens
//! of gigabytes, so by default every query's *depth* is checked and a
//! spread of queries is checked for membership;
//! [`FilteredRows::Every`] reads every admitted row. It runs only when
//! the admitted rows are here, so verifying never fetches them.
//!
//! Opening a view never runs these; a caller asks.
//!
//! (`docs/design/srd-loose-files-overlays-integrity.md` §5.1,
//! `docs/design/srd-ground-truth-rows.md`.)

pub use veks_apicore::verify::*;


use crate::view::{TestDataView, TestDataViewExt};
use crate::VectorReader;


/// Whether the base is unit length: [`NORMALIZATION_SAMPLE`] vectors
/// (every one, when there are fewer) a fixed stride apart across the
/// whole base, read as `f32`, each within [`UNIT_NORM_TOLERANCE`] of
/// norm 1. A base that does not widen to `f32` is the error its open
/// gives.
pub fn measure_normalization<V: TestDataView + ?Sized>(view: &V) -> crate::Result<Measured<bool>> {
    let base = view.facet_as::<f32>("base_vectors")?;
    let n = base.count();
    let sample = n.min(NORMALIZATION_SAMPLE);
    let stride = n.checked_div(sample).unwrap_or(1);
    let mut worst = 0.0f64;
    for i in 0..sample {
        let v = base.get(i * stride)?;
        let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        worst = worst.max((norm - 1.0).abs());
    }
    Ok(Measured { value: sample > 0 && worst <= UNIT_NORM_TOLERANCE, sample, worst_deviation: worst })
}

/// The file `view`'s measurements are recorded in: the dataset's
/// directory of the cache it is kept in.
fn measured_path<V: TestDataView + ?Sized>(view: &V) -> Option<std::path::PathBuf> {
    let name = view.cache_name()?;
    crate::settings::dataset_cache_location(view.cache_dir().as_deref()).ok().map(|c| c.join(name).join(MEASURED_FILE))
}

/// The file name measurements are recorded in, in a dataset's cache
/// directory.
pub const MEASURED_FILE: &str = "measured.yaml";

/// One recorded measurement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RecordedMeasure {
    value: bool,
    sample: usize,
    worst_deviation: f64,
}

/// Every measurement in a `measured.yaml`, by the content identity of
/// the bytes measured, then by attribute.
type MeasuredFile = std::collections::BTreeMap<String, std::collections::BTreeMap<String, RecordedMeasure>>;

/// The base's unit-length measurement: the one recorded for these bytes
/// when there is one, else a sample taken now
/// ([`measure_normalization`]) and recorded. Recorded by the base's
/// content identity as the cache knows it — a published `.mref` root,
/// or the root recorded once a fetch completed — so a measurement is
/// never re-taken for the same bytes nor applied to others. A local
/// base, whose identity is a read of the whole file, is measured each
/// time (1000 rows) and not recorded; neither is one partly fetched.
/// Returns the measurement and the file it is recorded in.
pub fn recorded_normalization<V: TestDataView + ?Sized>(view: &V) -> crate::Result<(Measured<bool>, Option<String>)> {
    let key = view.open_facet_storage("base_vectors").ok().and_then(|s| s.known_content_id()).map(|c| c.hex());
    let path = measured_path(view);
    let read = |p: &std::path::Path| -> MeasuredFile {
        std::fs::read_to_string(p).ok().and_then(|t| serde_yaml::from_str(&t).ok()).unwrap_or_default()
    };
    if let (Some(key), Some(path)) = (&key, &path)
        && let Some(r) = read(path).get(key).and_then(|m| m.get("is_normalized"))
    {
        return Ok((Measured { value: r.value, sample: r.sample, worst_deviation: r.worst_deviation }, Some(path.display().to_string())));
    }
    let m = measure_normalization(view)?;
    let (Some(key), Some(path)) = (key, path) else { return Ok((m, None)) };
    let mut all = read(&path);
    all.entry(key)
        .or_default()
        .insert("is_normalized".to_string(), RecordedMeasure { value: m.value, sample: m.sample, worst_deviation: m.worst_deviation });
    let text = format!(
        "# Measured by vectordata, by the content identity of the bytes measured. Machine-written.\n{}",
        serde_yaml::to_string(&all).map_err(|e| crate::Error::Other(e.to_string()))?
    );
    let recorded = path
        .parent()
        .map(std::fs::create_dir_all)
        .transpose()
        .and_then(|_| crate::atomic_file::replace_config(&path, text.as_bytes(), false))
        .is_ok();
    Ok((m, recorded.then(|| path.display().to_string())))
}

/// Whether `view`'s base is unit length, and on whose word
/// ([`Normalization`]). A declared value the sample contradicts is kept
/// and marked; when an overlay declared it, the contradiction is a
/// warning, once (OV-5), and [`TestDataView::verify`] reports it as
/// V8 either way.
pub fn normalization<V: TestDataView + ?Sized>(view: &V) -> crate::Result<Normalization> {
    let declared = view.dataset_attribute("is_normalized").and_then(|v| v.as_bool());
    let (measured, file) = recorded_normalization(view)?;
    Ok(match declared {
        Some(value) => {
            let source = view.dataset_attribute_source("is_normalized").unwrap_or(crate::overlay::AttributeSource::Dataset);
            let contradicted = value != measured.value;
            if contradicted && matches!(source, crate::overlay::AttributeSource::Overlay { .. }) {
                crate::overlay::warn_contradiction(
                    &view.cache_name().unwrap_or_else(|| "the dataset".to_string()),
                    "is_normalized",
                    &value.to_string(),
                    &format!("a sample of {} base vectors with a norm {:.3e} from 1", measured.sample, measured.worst_deviation),
                    &source,
                );
            }
            Normalization { value, source, measured, contradicted }
        }
        None => Normalization { value: measured.value, source: crate::overlay::AttributeSource::Measured { file }, measured, contradicted: false },
    })
}

use crate::ground_truth::{ADMITTED_FACET, AdmittedRows, TruthKind, live_depth};

/// Indices per scan block: 64 Ki.
const SCAN_BLOCK: usize = 1 << 16;

/// Run every check on `view`. The checks [`TestDataView::verify`](crate::TestDataView::verify)
/// and [`TestDataView::verify_report`](crate::TestDataView::verify_report) make.
pub(crate) fn verify_view<V: TestDataView + ?Sized>(
    view: &V,
    options: &VerifyOptions,
    progress: &mut dyn VerifyProgress,
) -> VerifyReport {
    let mut report = VerifyReport::default();
    let manifest = view.facet_manifest();
    let present = |name: &str| {
        if !manifest.contains_key(name) {
            return false;
        }
        if !options.skip_absent {
            return true;
        }
        // A series has no single path (`facet_source` is `None`) and is
        // checked; a local file that is not there is skipped.
        match view.facet_source(name) {
            Some(src) if !crate::transport::is_remote_url(&src) => std::path::Path::new(&src).exists(),
            _ => true,
        }
    };
    let file = |name: &str| view.facet_source(name);
    let fail = |report: &mut VerifyReport, check, facet: &str, found: String| {
        report.failures.push(VerifyFailure { check, facet: facet.to_string(), file: file(facet), found });
    };

    // V1: each facet that matters here opens, at its own type.
    let open = |report: &mut VerifyReport, name: &str| -> Option<(usize, usize)> {
        if !present(name) {
            return None;
        }
        if !report.checked.contains(&Check::V1Opens) {
            report.checked.push(Check::V1Opens);
        }
        match view.open_facet_native(name) {
            Ok(r) => Some((r.count(), r.dim())),
            Err(e) => {
                fail(report, Check::V1Opens, name, format!("does not open: {e}"));
                None
            }
        }
    };
    let base = open(&mut report, "base_vectors");
    let query = open(&mut report, "query_vectors");

    // V2: the queries are in the base's space.
    if let (Some((bn, bd)), Some((qn, qd))) = (base, query) {
        report.checked.push(Check::V2QueryDimension);
        if bn > 0 && qn > 0 && bd != qd {
            fail(&mut report, Check::V2QueryDimension, "query_vectors", format!("has dimension {qd}; the base has {bd}"));
        }
    }

    // V7: a declared base count is the base's: the profile's own, or,
    // for a profile that does not size the base, the dataset's (an
    // overlay's included), with its dimension.
    let attr_count = |key: &str| view.dataset_attribute(key).and_then(|v| v.as_u64());
    if let Some((bn, bd)) = base {
        let declared = view.base_count().map(|n| (n, "base_count declares")).or_else(|| {
            attr_count("base_count").map(|n| (n, "the dataset's base_count attribute states"))
        });
        if let Some((declared, by)) = declared {
            report.checked.push(Check::V7DeclaredCount);
            if bn as u64 != declared {
                fail(&mut report, Check::V7DeclaredCount, "base_vectors", format!("holds {bn} vectors; {by} {declared}"));
            }
        }
        if let Some(dim) = attr_count("dimension")
            && bn > 0
        {
            report.checked.push(Check::V7DeclaredCount);
            if bd as u64 != dim {
                fail(&mut report, Check::V7DeclaredCount, "base_vectors", format!("has dimension {bd}; the dataset's dimension attribute states {dim}"));
            }
        }
    }

    for kind in TruthKind::ALL {
        let (idx_key, dist_key) = (kind.indices_facet(), kind.distances_facet());
        if !present(idx_key) {
            continue;
        }
        // Any integer type reads as i64; a u64 index above i64::MAX is
        // refused by the conversion at its ordinal, and reported.
        if !report.checked.contains(&Check::V1Opens) {
            report.checked.push(Check::V1Opens);
        }
        let ids = match view.facet_as::<i64>(idx_key) {
            Ok(r) => r,
            Err(e) => {
                fail(&mut report, Check::V1Opens, idx_key, format!("does not open: {e}"));
                continue;
            }
        };
        let (rows, k) = (ids.count(), ids.dim());

        // V3: one row per query.
        if let Some((q, _)) = query {
            report.checked.push(Check::V3TruthRows);
            if rows != q {
                fail(&mut report, Check::V3TruthRows, idx_key, format!("holds {rows} rows for {q} queries"));
            }
        }
        // V7: a stated maxk is the truth's width.
        if idx_key == "neighbor_indices"
            && rows > 0
            && let Some(maxk) = attr_count("maxk")
        {
            report.checked.push(Check::V7DeclaredCount);
            if k as u64 != maxk {
                fail(&mut report, Check::V7DeclaredCount, idx_key, format!("has {k} neighbors per row; the dataset's maxk attribute states {maxk}"));
            }
        }
        // V4: rows with something in them.
        report.checked.push(Check::V4TruthWidth);
        if rows > 0 && (k == 0 || k == crate::io::DIM_UNDEFINED) {
            fail(&mut report, Check::V4TruthWidth, idx_key, "has rows of no neighbors".to_string());
        }
        // V6: distances to go with them. When they line up row for
        // row they are read beside the indices below, to hold the
        // padding of the two to each other.
        let mut distances = None;
        if let Some((drows, dk)) = open(&mut report, dist_key) {
            report.checked.push(Check::V6Distances);
            if drows != rows {
                fail(&mut report, Check::V6Distances, dist_key, format!("holds {drows} rows for the {rows} rows of {idx_key}"));
            } else if rows > 0 && dk != k {
                fail(&mut report, Check::V6Distances, dist_key, format!("holds {dk} distances per row for the {k} neighbors of {idx_key}"));
            } else {
                distances = view.facet_as::<f64>(dist_key).ok();
            }
        }
        // V5: every row meets the row definition.
        let Some((base_n, _)) = base else { continue };
        if rows == 0 || k == 0 || k == crate::io::DIM_UNDEFINED {
            continue;
        }
        report.checked.push(Check::V5TruthIndices);
        let label = format!("scanning {idx_key}");
        match scan_truth(&*ids, distances.as_deref(), base_n, &label, progress) {
            None => {}
            Some(TruthDefect::Indices(found)) => fail(&mut report, Check::V5TruthIndices, idx_key, found),
            Some(TruthDefect::Distances(found)) => fail(&mut report, Check::V6Distances, dist_key, found),
        }
    }

    // V10: the filtered truths against the rows their predicates admit.
    if let Some((base_n, _)) = base {
        let filtered: Vec<&str> = [TruthKind::Prefiltered, TruthKind::Postfiltered]
            .into_iter()
            .map(TruthKind::indices_facet)
            .chain([ADMITTED_FACET])
            .filter(|name| present(name))
            .collect();
        if !filtered.is_empty() {
            report.checked.push(Check::V10FilteredCoherence);
            let start = manifest
                .get("base_vectors")
                .and_then(|d| veks_apicore::view::facet_declared_window(d).ok())
                .and_then(|w| w.0.first().map(|i| i.min_incl))
                .unwrap_or(0);
            if start != 0 {
                // The facets are numbered consistently only from zero;
                // nothing further about them can be checked.
                for name in filtered {
                    fail(
                        &mut report,
                        Check::V10FilteredCoherence,
                        name,
                        format!(
                            "is declared on a profile whose base vectors start at {start} of their file;                              a filtered ground truth and its admitted rows are numbered consistently                              only for a base that starts at 0"
                        ),
                    );
                }
            } else if present(ADMITTED_FACET)
                && view.open_facet_storage(ADMITTED_FACET).is_ok_and(|s| s.is_complete())
            {
                for (facet, found) in check_filtered(view, options, &present, base_n as u64, query.map(|q| q.0), progress) {
                    fail(&mut report, Check::V10FilteredCoherence, facet, found);
                }
            }
        }
    }

    // V8: a declared normalization is what the base shows — checked
    // when the base is here, so verifying never fetches a sample.
    if present("base_vectors")
        && view.dataset_attribute("is_normalized").and_then(|v| v.as_bool()).is_some()
        && view.open_facet_storage("base_vectors").is_ok_and(|s| s.is_complete())
        && let Ok(n) = normalization(view)
    {
        report.checked.push(Check::V8Normalized);
        if n.contradicted {
            fail(
                &mut report,
                Check::V8Normalized,
                "base_vectors",
                format!(
                    "is declared is_normalized: {} ({}) but a sample of {} vectors has a norm {:.3e} from 1",
                    n.value, n.source, n.measured.sample, n.measured.worst_deviation
                ),
            );
        }
    }

    // V9: what is cached is what landed.
    if options.cached_chunks {
        let mut names: Vec<&String> = manifest.keys().collect();
        names.sort();
        for name in names {
            if !present(name) {
                continue;
            }
            let Ok(storage) = view.open_facet_storage(name) else { continue };
            let label = format!("checking cached {name}");
            let mut hear = |_: &str, done: u64, total: u64| progress.report(&label, done, total);
            match storage.verify_cached(&mut hear) {
                Ok(None) => {}
                Ok(Some(bad)) => {
                    report.checked.push(Check::V9CachedChunks);
                    if !bad.is_empty() {
                        let chunks: Vec<String> = bad.iter().map(u32::to_string).collect();
                        fail(&mut report, Check::V9CachedChunks, name, format!("has cached chunks that no longer hash to what they were when they landed: {}", chunks.join(", ")));
                    }
                }
                Err(e) => fail(&mut report, Check::V9CachedChunks, name, format!("cannot be read to check its cache: {e}")),
            }
        }
    }
    report
}

/// What a scan of a ground truth found wrong, and with which facet.
enum TruthDefect {
    /// A row of indices does not meet the row definition.
    Indices(String),
    /// A row of distances does not pad where its indices do.
    Distances(String),
}

/// Read every row of `ids` and return what is wrong with the first
/// that does not meet the row definition against `base` base vectors,
/// or the read that failed. With `distances`, read row for row beside
/// it, also the first slot whose distance is not `+∞` where the index
/// is padding, or is `+∞` where it is not.
fn scan_truth(
    ids: &dyn VectorReader<i64>,
    distances: Option<&dyn VectorReader<f64>>,
    base: usize,
    label: &str,
    progress: &mut dyn VerifyProgress,
) -> Option<TruthDefect> {
    let (rows, k) = (ids.count(), ids.dim());
    let per_block = (SCAN_BLOCK / k).max(1);
    let mut block = vec![0i64; per_block * k];
    let mut dist_block = vec![0f64; if distances.is_some() { per_block * k } else { 0 }];
    let mut done = 0usize;
    progress.report(label, 0, rows as u64);
    while done < rows {
        let got = match ids.read_into(done, &mut block) {
            Ok(0) => break,
            // A value the conversion to i64 refuses, or a short read, is
            // a failure of the facet, not an end of it.
            Err(e) => return Some(TruthDefect::Indices(format!("does not read: {e}"))),
            Ok(n) => n,
        };
        let dist_rows = match distances {
            Some(d) => match d.read_into(done, &mut dist_block[..got * k]) {
                Ok(n) if n == got => Some(&dist_block[..got * k]),
                Ok(n) => return Some(TruthDefect::Distances(format!("reads {n} rows at row {done} where the indices read {got}"))),
                Err(e) => return Some(TruthDefect::Distances(format!("does not read: {e}"))),
            },
            None => None,
        };
        for (i, row) in block[..got * k].chunks_exact(k).enumerate() {
            let at = done + i;
            let depth = match live_depth(row, base as u64) {
                Ok(depth) => depth,
                Err(d) => {
                    progress.report(label, at as u64, rows as u64);
                    return Some(TruthDefect::Indices(format!("row {at} position {} {}", d.position, d.defect)));
                }
            };
            if let Some(dists) = dist_rows {
                let drow = &dists[i * k..(i + 1) * k];
                if let Some(p) = (0..k).find(|&p| (p >= depth) != (drow[p] == f64::INFINITY)) {
                    progress.report(label, at as u64, rows as u64);
                    return Some(TruthDefect::Distances(if p >= depth {
                        format!("row {at} position {p} holds {} where the indices hold padding; a padded slot's distance is +infinity", drow[p])
                    } else {
                        format!("row {at} position {p} holds +infinity where the indices name a neighbor")
                    }));
                }
            }
        }
        done += got;
        progress.report(label, done as u64, rows as u64);
    }
    None
}

/// V10: hold the filtered truths to the rows their predicates admit.
/// Returns the first thing wrong with each facet, by facet.
///
/// Every query's prefiltered depth is checked against its admitted
/// count, which reads no admitted row. Membership — each prefiltered
/// neighbor admitted, the postfiltered row equal to the filtered
/// unfiltered row — is checked for a spread of queries, or for every
/// one under [`FilteredRows::Every`], which also reads each admitted
/// row whole to hold it to ascending order.
fn check_filtered<V: TestDataView + ?Sized>(
    view: &V,
    options: &VerifyOptions,
    present: &dyn Fn(&str) -> bool,
    base_count: u64,
    queries: Option<usize>,
    progress: &mut dyn VerifyProgress,
) -> Vec<(&'static str, String)> {
    let mut found: Vec<(&'static str, String)> = Vec::new();
    let admitted = match AdmittedRows::open_any_window(view) {
        Ok(a) => a,
        Err(e) => return vec![(ADMITTED_FACET, format!("does not open: {e}"))],
    };
    let rows = admitted.queries();
    if let Some(q) = queries
        && rows != q
    {
        return vec![(ADMITTED_FACET, format!("holds {rows} rows for {q} queries"))];
    }
    // A truth is held to the admitted rows when it has their row count;
    // one that does not is V3's to report.
    let truth = |kind: TruthKind| -> Option<std::sync::Arc<dyn VectorReader<i64>>> {
        let name = kind.indices_facet();
        if !present(name) {
            return None;
        }
        view.facet_as::<i64>(name).ok().filter(|r| r.count() == rows && r.dim() > 0 && r.dim() != crate::io::DIM_UNDEFINED)
    };
    let (unfiltered, prefiltered, postfiltered) =
        (truth(TruthKind::Unfiltered), truth(TruthKind::Prefiltered), truth(TruthKind::Postfiltered));
    let every = options.filtered_rows == FilteredRows::Every;
    let stride = if every { 1 } else { rows.div_ceil(FILTERED_ROW_SAMPLE).max(1) };
    let (pre, post) = (TruthKind::Prefiltered.indices_facet(), TruthKind::Postfiltered.indices_facet());
    let reported = |found: &[(&'static str, String)], facet: &str| found.iter().any(|(f, _)| *f == facet);
    // A row that fails the row definition is V5's to report; here it
    // is simply not compared.
    let live = |reader: &dyn VectorReader<i64>, query: usize| -> Option<Vec<i64>> {
        let row = reader.get(query).ok()?;
        let depth = live_depth(&row, base_count).ok()?;
        Some(row[..depth].to_vec())
    };

    let label = format!("checking filtered truths against {ADMITTED_FACET}");
    progress.report(&label, 0, rows as u64);
    for query in 0..rows {
        if reported(&found, ADMITTED_FACET) || (reported(&found, pre) && reported(&found, post)) {
            break;
        }
        let pre_live = prefiltered.as_deref().and_then(|r| live(r, query));
        // The depth: as many neighbors as the width and the predicate allow.
        if let (Some(reader), Some(row)) = (prefiltered.as_deref(), &pre_live)
            && !reported(&found, pre)
        {
            match admitted.count_at(query) {
                Ok(count) => {
                    let expected = reader.dim().min(count);
                    if row.len() != expected {
                        found.push((pre, format!(
                            "row {query} names {} neighbors; its predicate admits {count} rows, so a row {} wide names {expected}",
                            row.len(), reader.dim()
                        )));
                    }
                }
                Err(e) => found.push((ADMITTED_FACET, e.to_string())),
            }
        }
        if (query + 1).is_multiple_of(256) {
            progress.report(&label, (query + 1) as u64, rows as u64);
        }
        if query % stride != 0 {
            continue;
        }
        let set = match if every { admitted.get_checked(query, base_count) } else { admitted.get(query) } {
            Ok(set) => set,
            Err(e) => {
                found.push((ADMITTED_FACET, e.to_string()));
                break;
            }
        };
        if let Some(row) = &pre_live
            && !reported(&found, pre)
            && let Some(p) = row.iter().position(|&n| !set.contains(n as u64))
        {
            found.push((pre, format!(
                "row {query} position {p} names base vector {}, which the query's predicate does not admit",
                row[p]
            )));
        }
        if let (Some(e), Some(g)) = (postfiltered.as_deref(), unfiltered.as_deref())
            && !reported(&found, post)
            && let (Some(e_live), Some(g_live)) = (live(e, query), live(g, query))
        {
            let expected: Vec<i64> = g_live.iter().copied().filter(|&n| set.contains(n as u64)).take(e.dim()).collect();
            if e_live != expected {
                let p = (0..e_live.len().max(expected.len())).find(|&p| e_live.get(p) != expected.get(p)).unwrap_or(0);
                let show = |v: Option<&i64>| v.map(|n| n.to_string()).unwrap_or_else(|| "padding".to_string());
                found.push((post, format!(
                    "row {query} position {p} holds {} where the unfiltered row with what the predicate \
                     does not admit removed holds {}",
                    show(e_live.get(p)), show(expected.get(p))
                )));
            }
        }
    }
    progress.report(&label, rows as u64, rows as u64);
    found
}
