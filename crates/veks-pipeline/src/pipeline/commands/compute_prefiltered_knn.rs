// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Pipeline command: compute pre-filter exact K-nearest neighbors (F facet).
//!
//! A variant of `compute knn` that restricts each query's candidate set to
//! the base vectors matching a pre-computed predicate. The predicate answer
//! indices are stored in a slab file produced by `compute predicates`:
//! each slab record `i` is a packed `[i32 LE]*` array of base ordinals that
//! satisfy predicate `i`.
//!
//! For query `i`, only the base vectors whose ordinals appear in the
//! metadata-indices record `i` are considered. This is **ACORN's
//! pre-filtering**: filter candidates first, then top-K. The output is
//! ACORN's `G_K` — perfect-recall filtered ground truth. Result cardinality
//! equals K whenever the predicate matches at least K base vectors.
//!
//! See `docs/design/prefilter-postfilter-facets.md` for the relationship
//! to the post-filter facet (`compute postfiltered-knn`).
//!
//! ## Partitioned computation
//!
//! Uses the same base-vector partitioning strategy as `compute knn`:
//!
//! 1. The base vector space is split into contiguous partitions.
//! 2. Each partition is processed sequentially: for every query, the
//!    metadata-index ordinals that fall within the partition's range —
//!    the slice of its ascending results record between two
//!    partition-point searches, decoded once (TS-175) — are
//!    distance-computed against the mmap'd base vectors.
//! 3. A prefetch thread pages in upcoming partitions for sequential I/O.
//! 4. A background writer flushes completed partition results to cache
//!    while the next partition is being computed.
//! 5. Completed partition pages are released from the page cache.
//! 6. A cross-partition merge combines per-partition top-K results into
//!    the global top-K for each query.
//!
//! This gives the same sequential I/O, bounded memory, and resumability
//! characteristics as unfiltered KNN.

use crate::pipeline::element_type::{ElementTypeExt, WidenToF32};
use super::compute_knn::F32Queries;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::{BufReader, Read as _, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use byteorder::{LittleEndian, ReadBytesExt};
use half;
use veks_core::ui::{ProgressHandle, UiHandle};
use vectordata::VectorReader;
use vectordata::io::XvecReader;

use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options,
    ResourceDesc, Status, StreamContext, render_options_table,
};
use crate::pipeline::simd_distance::{self, Metric};
use super::source_window::resolve_source;

/// Pipeline command: compute predicate-filtered exact KNN.
pub struct ComputePrefilteredKnnOp;

/// Create a boxed `ComputePrefilteredKnnOp` command.
pub fn factory() -> Box<dyn CommandOp> {
    Box::new(ComputePrefilteredKnnOp)
}

// -- Top-K heap ---------------------------------------------------------------

/// A neighbor candidate with index and distance (max-heap by distance).
#[derive(Clone)]
struct Neighbor {
    index: u32,
    distance: f32,
}

impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl Eq for Neighbor {}

impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

/// Read a metadata-indices slab record as a Vec of i32 base ordinals.
/// Packed little-endian `i32` ordinals in strictly ascending order —
/// the wire form of a predicate results record (TS-175). Searches
/// work on the bytes; nothing is decoded that is not returned.
pub(crate) mod sorted_ordinals {
    /// The ordinal at position `i`.
    #[inline]
    pub fn at(bytes: &[u8], i: usize) -> i32 {
        i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("four bytes"))
    }

    /// How many ordinals the record holds.
    #[inline]
    pub fn len(bytes: &[u8]) -> usize {
        bytes.len() / 4
    }

    /// Position of the first ordinal that is not below `value`.
    pub fn lower_bound(bytes: &[u8], value: i64) -> usize {
        let (mut lo, mut hi) = (0usize, len(bytes));
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if (at(bytes, mid) as i64) < value {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Whether the record holds `ordinal`. Checks that the record is
    /// ascending around the probe and reports the offending position
    /// otherwise.
    pub fn contains(bytes: &[u8], ordinal: i32) -> Result<bool, usize> {
        let n = len(bytes);
        let i = lower_bound(bytes, ordinal as i64);
        for p in i.saturating_sub(1)..(i + 2).min(n) {
            if p > 0 && at(bytes, p) <= at(bytes, p - 1) {
                return Err(p);
            }
        }
        Ok(i < n && at(bytes, i) == ordinal)
    }

    /// The ordinals in `[start, end)`, checked ascending across the
    /// slice and at its edges; the offending position otherwise.
    pub fn in_range(bytes: &[u8], start: usize, end: usize) -> Result<Vec<i32>, usize> {
        let n = len(bytes);
        let lo = lower_bound(bytes, start as i64);
        let hi = lower_bound(bytes, end.max(start) as i64);
        let mut out = Vec::with_capacity(hi - lo);
        let check_from = lo.saturating_sub(1).max(1);
        let check_to = (hi + 1).min(n);
        for p in check_from..check_to {
            if at(bytes, p) <= at(bytes, p - 1) {
                return Err(p);
            }
        }
        for i in lo..hi {
            out.push(at(bytes, i));
        }
        Ok(out)
    }

    /// The first position where the order breaks, if any.
    pub fn first_disorder(bytes: &[u8]) -> Option<usize> {
        (1..len(bytes)).find(|&i| at(bytes, i) <= at(bytes, i - 1))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn packed(ords: &[i32]) -> Vec<u8> {
            ords.iter().flat_map(|o| o.to_le_bytes()).collect()
        }

        #[test]
        fn searches_answer_on_the_bytes_without_decoding() {
            let b = packed(&[3, 7, 8, 20, 21, 100]);
            assert_eq!(lower_bound(&b, 0), 0);
            assert_eq!(lower_bound(&b, 7), 1);
            assert_eq!(lower_bound(&b, 9), 3);
            assert_eq!(lower_bound(&b, 100), 5);
            assert_eq!(lower_bound(&b, 101), 6);
            for o in [3, 7, 8, 20, 21, 100] {
                assert_eq!(contains(&b, o), Ok(true), "{}", o);
            }
            for o in [-1, 0, 4, 9, 22, 99, 101, i32::MAX] {
                assert_eq!(contains(&b, o), Ok(false), "{}", o);
            }
            assert_eq!(in_range(&b, 0, 3), Ok(vec![]));
            assert_eq!(in_range(&b, 0, 4), Ok(vec![3]));
            assert_eq!(in_range(&b, 7, 21), Ok(vec![7, 8, 20]));
            assert_eq!(in_range(&b, 21, 1000), Ok(vec![21, 100]));
            assert_eq!(in_range(&b, 1000, 2000), Ok(vec![]));
            assert_eq!(in_range(&b, 20, 20), Ok(vec![]));
            let empty = packed(&[]);
            assert_eq!(contains(&empty, 5), Ok(false));
            assert_eq!(in_range(&empty, 0, 10), Ok(vec![]));
            assert_eq!(first_disorder(&b), None);
        }

        #[test]
        fn a_record_out_of_order_is_an_error_where_it_is_read() {
            let b = packed(&[1, 5, 4, 9, 12]);
            assert_eq!(first_disorder(&b), Some(2));
            assert_eq!(in_range(&b, 0, 100), Err(2));
            assert_eq!(in_range(&b, 4, 10), Err(2), "the slice edge sees the break");
            assert_eq!(contains(&b, 4), Err(2));
            assert_eq!(contains(&b, 5), Err(2));
            // Far from the break the probe does not see it, and the
            // write-time check is what holds the whole record.
            assert_eq!(contains(&b, 12), Ok(true));
            assert_eq!(in_range(&b, 12, 13), Ok(vec![12]));
            let dup = packed(&[1, 2, 2, 3]);
            assert_eq!(first_disorder(&dup), Some(2));
            assert_eq!(in_range(&dup, 0, 10), Err(2));
        }
    }
}

fn read_ordinals(data: &[u8]) -> Vec<i32> {
    let mut cursor = std::io::Cursor::new(data);
    let mut result = Vec::with_capacity(data.len() / 4);
    while let Ok(v) = cursor.read_i32::<LittleEndian>() {
        result.push(v);
    }
    result
}

/// Abstraction over predicate indices storage.
///
/// Reads per-predicate ordinal lists from either slab or ivec format.
pub(crate) enum PredicateIndices {
    /// Slab: each record is packed i32 LE ordinals.
    Slab(slabtastic::SlabReader),
    /// Ivec: variable-length records accessed via offset index.
    Ivec(vectordata::io::IndexedVvecReader::<i32>),
}

impl PredicateIndices {
    /// Open predicate indices from a file, auto-detecting format.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match ext {
            "slab" => {
                let reader = slabtastic::SlabReader::open(path)
                    .map_err(|e| format!("open slab {}: {}", path.display(), e))?;
                Ok(Self::Slab(reader))
            }
            "ivec" | "ivecs" | "ivvec" | "ivvecs" | "i32vvec" | "i32vvecs" => {
                let reader = vectordata::io::IndexedVvecReader::<i32>::open_path(path)
                    .map_err(|e| format!("open indexed ivec {}: {}", path.display(), e))?;
                Ok(Self::Ivec(reader))
            }
            _ => {
                // Try slab first, fallback to error
                match slabtastic::SlabReader::open(path) {
                    Ok(r) => Ok(Self::Slab(r)),
                    Err(e) => Err(format!("unsupported indices format '{}': {}", ext, e)),
                }
            }
        }
    }

    /// The record's packed little-endian ordinals: borrowed from the
    /// mapping when the reader has one, copied otherwise.
    fn record(&self, index: usize) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        match self {
            Self::Slab(reader) => reader
                .get_ref(index as i64)
                .map(std::borrow::Cow::Borrowed)
                .map_err(|e| format!("read slab record {}: {}", index, e)),
            Self::Ivec(reader) => match reader.get_raw(index) {
                Some(bytes) => Ok(std::borrow::Cow::Borrowed(bytes)),
                None => reader
                    .get_bytes(index)
                    .map(std::borrow::Cow::Owned)
                    .map_err(|e| format!("read ivec record {}: {}", index, e)),
            },
        }
    }

    /// Every ordinal of the record, decoded.
    pub fn get_ordinals(&self, index: usize) -> Result<Vec<i32>, String> {
        Ok(read_ordinals(&self.record(index)?))
    }

    /// Whether `ordinal` is in the record: a binary search over the
    /// packed bytes, which are ascending by construction (TS-175).
    /// The order is checked around the probe; a record out of order
    /// there is an error, not a wrong answer.
    pub fn contains(&self, index: usize, ordinal: i32) -> Result<bool, String> {
        let bytes = self.record(index)?;
        sorted_ordinals::contains(&bytes, ordinal)
            .map_err(|at| format!("results record {} is not in ascending order at position {}", index, at))
    }

    /// The record's ordinals in `[start, end)`: the slice between two
    /// partition-point searches, decoded and checked ascending
    /// (TS-175). Nothing outside the slice is decoded.
    pub fn ordinals_in_range(&self, index: usize, start: usize, end: usize) -> Result<Vec<i32>, String> {
        let bytes = self.record(index)?;
        sorted_ordinals::in_range(&bytes, start, end)
            .map_err(|at| format!("results record {} is not in ascending order at position {}", index, at))
    }

    /// Number of predicate records.
    pub fn count(&self) -> usize {
        match self {
            Self::Slab(reader) => reader.total_records() as usize,
            Self::Ivec(reader) => reader.count(),
        }
    }
}

// -- Partition infrastructure -------------------------------------------------

/// Metadata for a single partition of the base vector space.
struct PartitionMeta {
    start: usize,
    end: usize,
    neighbors_path: PathBuf,
    distances_path: PathBuf,
    cached: bool,
}

/// Cache-format version for prefilter-knn partition files (`pfknn-v1`).
///
/// Bump when the on-disk format changes in a way old files would be
/// misinterpreted under the new code. The tag is distinct from the
/// legacy `fknn-v1` used by the pre-rename `compute filtered-knn`; on the
/// first run after the rename, existing `fknn-v1.*` cache files in the
/// dataset's `.cache/` are ignored and partitions are recomputed under
/// the new tag. The cached partition bytes are identical (the algorithm
/// did not change), so the recompute is wasted work but only happens once
/// per dataset.
const FKNN_CACHE_VERSION: &str = "pfknn-v1";

/// Build a cache file path for a partition.
///
/// Includes `data_size` in the key so partitions are invalidated when the
/// base vector file changes (e.g., different fraction → different file size).
/// The leading `FKNN_CACHE_VERSION` token disambiguates on-disk formats so
/// pre-v1 files are silently ignored after a format bump.
fn build_cache_path(
    cache_dir: &Path,
    step_id: &str,
    start: usize,
    end: usize,
    k: usize,
    metric: Metric,
    data_size: u64,
    suffix: &str,
    ext: &str,
) -> PathBuf {
    let metric_str = metric_label(metric);
    cache_dir.join(format!(
        "{}.{}.range_{:06}_{:06}.k{}.{}.sz{}.fknn.{}.{}",
        step_id, FKNN_CACHE_VERSION, start, end, k, metric_str, data_size, suffix, ext,
    ))
}

/// Validate that a cache file exists and has the expected byte size.
fn validate_cache_file(path: &Path, query_count: usize, k: usize, elem_size: usize) -> bool {
    let expected = query_count as u64 * (4 + k as u64 * elem_size as u64);
    match std::fs::metadata(path) {
        Ok(meta) => meta.len() == expected,
        Err(_) => false,
    }
}

fn metric_label(metric: Metric) -> &'static str {
    match metric {
        Metric::L2 => "l2",
        Metric::Cosine => "cosine",
        Metric::DotProduct => "dot_product",
        Metric::L1 => "l1",
    }
}

// -- Write partition cache ----------------------------------------------------

/// Write neighbor indices as ivec (each row: k i32 indices).
fn write_indices(path: &Path, results: &[Vec<Neighbor>], k: usize, base_offset: usize) -> Result<(), String> {
    use crate::pipeline::atomic_write::AtomicWriter;
    let mut w = AtomicWriter::with_capacity(1 << 20, path)
        .map_err(|e| format!("create {}: {}", path.display(), e))?;
    let dim = k as i32;
    let offset32 = base_offset as u32;
    for row in results {
        w.write_all(&dim.to_le_bytes()).map_err(|e| e.to_string())?;
        for i in 0..k {
            let idx: i32 = if i < row.len() { (row[i].index - offset32) as i32 } else { -1 };
            w.write_all(&idx.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.finish().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write neighbor distances as fvec (each row: k f32 distances).
///
/// On-disk values use FAISS publication convention via
/// [`publication_distance`] so filtered-knn fvecs match the same sign
/// convention as `compute knn*` output and `knn_segment` segment caches.
fn write_distances(path: &Path, results: &[Vec<Neighbor>], k: usize, metric: Metric) -> Result<(), String> {
    use crate::pipeline::atomic_write::AtomicWriter;
    let mut w = AtomicWriter::with_capacity(1 << 20, path)
        .map_err(|e| format!("create {}: {}", path.display(), e))?;
    let dim = k as i32;
    for row in results {
        w.write_all(&dim.to_le_bytes()).map_err(|e| e.to_string())?;
        for i in 0..k {
            let dist: f32 = if i < row.len() {
                publication_distance(row[i].distance, metric)
            } else { f32::INFINITY };
            w.write_all(&dist.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.finish().map_err(|e| e.to_string())?;
    Ok(())
}

/// Map this command's [`Metric`] (which adds `L1`) to the
/// `knn_segment::Metric` that knows the sign convention, then convert.
/// `L1` passes through (positive in both spaces).
#[inline]
pub(super) fn publication_distance(d_kernel: f32, metric: Metric) -> f32 {
    match metric {
        Metric::L1 => d_kernel,
        Metric::L2 => super::knn_segment::kernel_to_published(d_kernel, super::knn_segment::Metric::L2),
        Metric::DotProduct => super::knn_segment::kernel_to_published(d_kernel, super::knn_segment::Metric::DotProduct),
        Metric::Cosine => super::knn_segment::kernel_to_published(d_kernel, super::knn_segment::Metric::Cosine),
    }
}

/// Inverse of [`publication_distance`]. Used when reading partition
/// caches back into the merge heap so the ascending-distance sort
/// behaves uniformly as "smaller = better."
#[inline]
fn kernel_distance(d_published: f32, metric: Metric) -> f32 {
    match metric {
        Metric::L1 => d_published,
        Metric::L2 => super::knn_segment::published_to_kernel(d_published, super::knn_segment::Metric::L2),
        Metric::DotProduct => super::knn_segment::published_to_kernel(d_published, super::knn_segment::Metric::DotProduct),
        Metric::Cosine => super::knn_segment::published_to_kernel(d_published, super::knn_segment::Metric::Cosine),
    }
}

/// Write both ivec and fvec for a partition, then validate.
/// When `compress_cache` is true, compresses each file with gzip and removes
/// the uncompressed original.
fn write_partition_cache(
    meta: &PartitionMeta,
    results: &[Vec<Neighbor>],
    k: usize,
    query_count: usize,
    compress_cache: bool,
    metric: Metric,
) -> Result<(), String> {
    write_indices(&meta.neighbors_path, results, k, 0)?;
    write_distances(&meta.distances_path, results, k, metric)?;

    if !validate_cache_file(&meta.neighbors_path, query_count, k, 4)
        || !validate_cache_file(&meta.distances_path, query_count, k, 4)
    {
        return Err(format!(
            "partition [{}, {}) cache files failed size validation after write",
            meta.start, meta.end,
        ));
    }

    if compress_cache {
        for path in [&meta.neighbors_path, &meta.distances_path] {
            let data = std::fs::read(path)
                .map_err(|e| format!("read for compress: {}", e))?;
            crate::pipeline::gz_cache::save_gz(path, &data)?;
            let _ = std::fs::remove_file(path);
        }
    }
    Ok(())
}

// -- Cross-partition merge ----------------------------------------------------

/// Merge all partition cache files into final output.
///
/// For each query, reads its row from every partition's cached ivec and fvec,
/// collects all (index, distance) candidates, sorts by distance, takes top-K.
fn merge_partitions(
    partitions: &[PartitionMeta],
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    query_count: usize,
    base_offset: usize,
    compress_cache: bool,
    metric: Metric,
    ui: &UiHandle,
) -> Result<(), String> {
    use std::io::Cursor;
    let mut ivec_readers: Vec<Box<dyn std::io::Read>> = Vec::with_capacity(partitions.len());
    let mut fvec_readers: Vec<Box<dyn std::io::Read>> = Vec::with_capacity(partitions.len());

    for part in partitions {
        if compress_cache || crate::pipeline::gz_cache::gz_exists(&part.neighbors_path) {
            let ivec_data = crate::pipeline::gz_cache::load_gz(&part.neighbors_path)?;
            ivec_readers.push(Box::new(Cursor::new(ivec_data)));
            let fvec_data = crate::pipeline::gz_cache::load_gz(&part.distances_path)?;
            fvec_readers.push(Box::new(Cursor::new(fvec_data)));
        } else {
            let f = std::fs::File::open(&part.neighbors_path)
                .map_err(|e| format!("open {}: {}", part.neighbors_path.display(), e))?;
            ivec_readers.push(Box::new(BufReader::with_capacity(1 << 16, f)));
            let f = std::fs::File::open(&part.distances_path)
                .map_err(|e| format!("open {}: {}", part.distances_path.display(), e))?;
            fvec_readers.push(Box::new(BufReader::with_capacity(1 << 16, f)));
        }
    }

    use crate::pipeline::atomic_write::AtomicWriter;
    let mut idx_writer = AtomicWriter::with_capacity(1 << 20, indices_path)
        .map_err(|e| format!("create {}: {}", indices_path.display(), e))?;

    let mut dist_writer: Option<AtomicWriter> = match distances_path {
        Some(p) => Some(AtomicWriter::with_capacity(1 << 20, p)
            .map_err(|e| format!("create {}: {}", p.display(), e))?),
        None => None,
    };

    let row_bytes = 4 + k * 4;
    let mut ivec_row = vec![0u8; row_bytes];
    let mut fvec_row = vec![0u8; row_bytes];

    let pb = make_query_progress_bar(query_count as u64, ui);

    for _qi in 0..query_count {
        let mut candidates: Vec<Neighbor> = Vec::with_capacity(partitions.len() * k);

        for pi in 0..partitions.len() {
            ivec_readers[pi]
                .read_exact(&mut ivec_row)
                .map_err(|e| format!("read ivec partition: {}", e))?;
            fvec_readers[pi]
                .read_exact(&mut fvec_row)
                .map_err(|e| format!("read fvec partition: {}", e))?;

            for j in 0..k {
                let off = 4 + j * 4;
                let idx = i32::from_le_bytes([
                    ivec_row[off], ivec_row[off + 1], ivec_row[off + 2], ivec_row[off + 3],
                ]);
                let dist = f32::from_le_bytes([
                    fvec_row[off], fvec_row[off + 1], fvec_row[off + 2], fvec_row[off + 3],
                ]);
                if idx >= 0 && dist.is_finite() {
                    // Partition cache fvecs are in FAISS publication
                    // convention; convert to kernel-internal so the
                    // ascending sort below sees uniform "smaller = better."
                    candidates.push(Neighbor {
                        index: idx as u32,
                        distance: kernel_distance(dist, metric),
                    });
                }
            }
        }

        candidates.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        candidates.truncate(k);

        let dim = k as i32;
        let offset32 = base_offset as u32;
        idx_writer.write_all(&dim.to_le_bytes()).map_err(|e| e.to_string())?;
        for j in 0..k {
            let idx: i32 = if j < candidates.len() { (candidates[j].index - offset32) as i32 } else { -1 };
            idx_writer.write_all(&idx.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut dw) = dist_writer {
            dw.write_all(&dim.to_le_bytes()).map_err(|e| e.to_string())?;
            for j in 0..k {
                // Final output is publication convention; convert back.
                let dist: f32 = if j < candidates.len() {
                    publication_distance(candidates[j].distance, metric)
                } else { f32::INFINITY };
                dw.write_all(&dist.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }

        pb.inc(1);
    }
    pb.finish();

    idx_writer.finish().map_err(|e| e.to_string())?;
    if let Some(dw) = dist_writer {
        dw.finish().map_err(|e| e.to_string())?;
    }

    Ok(())
}

// -- Filtered top-K -----------------------------------------------------------

/// Find top-K neighbors from a filtered set of base vector ordinals (f32).
fn find_top_k_filtered_f32(
    query: &[f32],
    base_reader: &XvecReader<f32>,
    ordinals: &[i32],
    k: usize,
    dist_fn: fn(&[f32], &[f32]) -> f32,
) -> Vec<Neighbor> {
    let mut heap: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(k + 1);
    let mut threshold = f32::INFINITY;
    let base_count = <XvecReader<f32> as VectorReader<f32>>::count(base_reader);

    for &ord in ordinals {
        let idx = ord as usize;
        if idx >= base_count { continue; }
        let dist = dist_fn(query, base_reader.get_slice(idx));
        if dist < threshold {
            heap.push(Neighbor { index: ord as u32, distance: dist });
            if heap.len() > k { heap.pop(); }
            if heap.len() == k { threshold = heap.peek().unwrap().distance; }
        }
    }

    let mut result: Vec<Neighbor> = heap.into_vec();
    result.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    result
}

/// Find top-K neighbors from a filtered set of base vector ordinals (f16).
fn find_top_k_filtered_f16(
    query: &[half::f16],
    base_reader: &XvecReader<half::f16>,
    ordinals: &[i32],
    k: usize,
    dist_fn: fn(&[half::f16], &[half::f16]) -> f32,
) -> Vec<Neighbor> {
    let mut heap: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(k + 1);
    let mut threshold = f32::INFINITY;
    let base_count = <XvecReader<half::f16> as VectorReader<half::f16>>::count(base_reader);

    for &ord in ordinals {
        let idx = ord as usize;
        if idx >= base_count { continue; }
        let dist = dist_fn(query, base_reader.get_slice(idx));
        if dist < threshold {
            heap.push(Neighbor { index: ord as u32, distance: dist });
            if heap.len() > k { heap.pop(); }
            if heap.len() == k { threshold = heap.peek().unwrap().distance; }
        }
    }

    let mut result: Vec<Neighbor> = heap.into_vec();
    result.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    result
}

/// Find top-K neighbors from a filtered set of base vector ordinals (f64).
fn find_top_k_filtered_f64(
    query: &[f64],
    base_reader: &XvecReader<f64>,
    ordinals: &[i32],
    k: usize,
    dist_fn: fn(&[f64], &[f64]) -> f32,
) -> Vec<Neighbor> {
    let mut heap: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(k + 1);
    let mut threshold = f32::INFINITY;
    let base_count = VectorReader::<f64>::count(base_reader);

    for &ord in ordinals {
        let idx = ord as usize;
        if idx >= base_count { continue; }
        let dist = dist_fn(query, base_reader.get_slice(idx));
        if dist < threshold {
            heap.push(Neighbor { index: ord as u32, distance: dist });
            if heap.len() > k { heap.pop(); }
            if heap.len() == k { threshold = heap.peek().unwrap().distance; }
        }
    }

    let mut result: Vec<Neighbor> = heap.into_vec();
    result.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    result
}

/// Compute filtered KNN for a single base-vector partition `[start, end)` (f64).
fn compute_partition_filtered_f64(
    query_reader: &XvecReader<f64>,
    query_count: usize,
    base_reader: &Arc<XvecReader<f64>>,
    keys_reader: &PredicateIndices,
    start: usize,
    end: usize,
    k: usize,
    dist_fn: fn(&[f64], &[f64]) -> f32,
    threads: usize,
    pb: &ProgressHandle,
) -> Vec<Vec<Neighbor>> {
    let mut results: Vec<Vec<Neighbor>> = (0..query_count).map(|_| Vec::new()).collect();

    if threads > 1 && query_count > 1 {
        let effective_threads = std::cmp::min(threads, query_count);
        let chunk_size = query_count.div_ceil(effective_threads);
        let result_chunks: Vec<&mut [Vec<Neighbor>]> = results.chunks_mut(chunk_size).collect();

        std::thread::scope(|scope| {
            for (ci, chunk) in result_chunks.into_iter().enumerate() {
                let chunk_start = ci * chunk_size;
                let chunk_len = chunk.len();
                let base_ref = Arc::clone(base_reader);

                scope.spawn(move || {
                    for qi in 0..chunk_len {
                        let global_qi = chunk_start + qi;
                        let filtered: Vec<i32> = keys_reader
                            .ordinals_in_range(global_qi as usize, start, end)
                            .unwrap_or_default();
                        chunk[qi] = find_top_k_filtered_f64(
                            query_reader.get_slice(global_qi),
                            &base_ref, &filtered, k, dist_fn,
                        );
                        pb.inc(1);
                    }
                });
            }
        });
    } else {
        for qi in 0..query_count {
            let filtered: Vec<i32> = keys_reader
                .ordinals_in_range(qi, start, end)
                .unwrap_or_default();
            results[qi] = find_top_k_filtered_f64(
                query_reader.get_slice(qi),
                base_reader, &filtered, k, dist_fn,
            );
            pb.inc(1);
        }
    }

    results
}

// -- Partition compute --------------------------------------------------------

/// Compute filtered KNN for a single base-vector partition `[start, end)` (f32).
///
/// For each query, reads metadata-index ordinals, filters to those within the
/// partition range, and computes distances only to matching base vectors.
fn compute_partition_filtered_f32(
    query_reader: &XvecReader<f32>,
    query_count: usize,
    base_reader: &Arc<XvecReader<f32>>,
    keys_reader: &PredicateIndices,
    start: usize,
    end: usize,
    k: usize,
    dist_fn: fn(&[f32], &[f32]) -> f32,
    threads: usize,
    pb: &ProgressHandle,
) -> Vec<Vec<Neighbor>> {
    let mut results: Vec<Vec<Neighbor>> = (0..query_count).map(|_| Vec::new()).collect();

    if threads > 1 && query_count > 1 {
        let effective_threads = std::cmp::min(threads, query_count);
        let chunk_size = query_count.div_ceil(effective_threads);

        let result_chunks: Vec<&mut [Vec<Neighbor>]> =
            results.chunks_mut(chunk_size).collect();

        std::thread::scope(|scope| {
            for (ci, chunk) in result_chunks.into_iter().enumerate() {
                let chunk_start = ci * chunk_size;
                let chunk_len = chunk.len();
                let base_ref = Arc::clone(base_reader);

                scope.spawn(move || {
                    for qi in 0..chunk_len {
                        let global_qi = chunk_start + qi;
                        let filtered: Vec<i32> = keys_reader
                            .ordinals_in_range(global_qi as usize, start, end)
                            .unwrap_or_default();
                        chunk[qi] = find_top_k_filtered_f32(
                            query_reader.get_slice(global_qi),
                            &base_ref,
                            &filtered,
                            k,
                            dist_fn,
                        );
                        pb.inc(1);
                    }
                });
            }
        });
    } else {
        for qi in 0..query_count {
            let filtered: Vec<i32> = keys_reader
                .ordinals_in_range(qi, start, end)
                .unwrap_or_default();
            results[qi] = find_top_k_filtered_f32(
                query_reader.get_slice(qi),
                base_reader,
                &filtered,
                k,
                dist_fn,
            );
            pb.inc(1);
        }
    }

    results
}

/// Compute filtered KNN for a single base-vector partition `[start, end)` (f16).
fn compute_partition_filtered_f16(
    query_reader: &XvecReader<half::f16>,
    query_count: usize,
    base_reader: &Arc<XvecReader<half::f16>>,
    keys_reader: &PredicateIndices,
    start: usize,
    end: usize,
    k: usize,
    dist_fn: fn(&[half::f16], &[half::f16]) -> f32,
    threads: usize,
    pb: &ProgressHandle,
) -> Vec<Vec<Neighbor>> {
    let mut results: Vec<Vec<Neighbor>> = (0..query_count).map(|_| Vec::new()).collect();

    if threads > 1 && query_count > 1 {
        let effective_threads = std::cmp::min(threads, query_count);
        let chunk_size = query_count.div_ceil(effective_threads);

        let result_chunks: Vec<&mut [Vec<Neighbor>]> =
            results.chunks_mut(chunk_size).collect();

        std::thread::scope(|scope| {
            for (ci, chunk) in result_chunks.into_iter().enumerate() {
                let chunk_start = ci * chunk_size;
                let chunk_len = chunk.len();
                let base_ref = Arc::clone(base_reader);

                scope.spawn(move || {
                    for qi in 0..chunk_len {
                        let global_qi = chunk_start + qi;
                        let filtered: Vec<i32> = keys_reader
                            .ordinals_in_range(global_qi as usize, start, end)
                            .unwrap_or_default();
                        chunk[qi] = find_top_k_filtered_f16(
                            query_reader.get_slice(global_qi),
                            &base_ref,
                            &filtered,
                            k,
                            dist_fn,
                        );
                        pb.inc(1);
                    }
                });
            }
        });
    } else {
        for qi in 0..query_count {
            let filtered: Vec<i32> = keys_reader
                .ordinals_in_range(qi, start, end)
                .unwrap_or_default();
            results[qi] = find_top_k_filtered_f16(
                query_reader.get_slice(qi),
                base_reader,
                &filtered,
                k,
                dist_fn,
            );
            pb.inc(1);
        }
    }

    results
}

/// Find top-K neighbors from a filtered set of base vector ordinals,
/// over a base of `T` that widens to f32: each candidate is widened
/// into `scratch` and scored by the f32 `dist_fn`.
fn find_top_k_filtered_widened<T: WidenToF32>(
    query: &[f32],
    base_reader: &XvecReader<T>,
    ordinals: &[i32],
    k: usize,
    dist_fn: fn(&[f32], &[f32]) -> f32,
    scratch: &mut [f32],
) -> Vec<Neighbor> {
    let mut heap: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(k + 1);
    let mut threshold = f32::INFINITY;
    let base_count = <XvecReader<T> as VectorReader<T>>::count(base_reader);

    for &ord in ordinals {
        let idx = ord as usize;
        if idx >= base_count { continue; }
        T::widen_into(base_reader.get_slice(idx), scratch);
        let dist = dist_fn(query, scratch);
        if dist < threshold {
            heap.push(Neighbor { index: ord as u32, distance: dist });
            if heap.len() > k { heap.pop(); }
            if heap.len() == k { threshold = heap.peek().unwrap().distance; }
        }
    }

    let mut result: Vec<Neighbor> = heap.into_vec();
    result.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    result
}

/// Compute filtered KNN for a single base-vector partition `[start, end)`
/// of a base of `T` that widens to f32, with queries read as f32.
#[allow(clippy::too_many_arguments)]
fn compute_partition_filtered_widened<T: WidenToF32>(
    query_reader: &F32Queries,
    query_count: usize,
    base_reader: &Arc<XvecReader<T>>,
    keys_reader: &PredicateIndices,
    start: usize,
    end: usize,
    k: usize,
    dist_fn: fn(&[f32], &[f32]) -> f32,
    threads: usize,
    pb: &ProgressHandle,
) -> Vec<Vec<Neighbor>> {
    let mut results: Vec<Vec<Neighbor>> = (0..query_count).map(|_| Vec::new()).collect();
    let dim = query_reader.dim;
    let chunk_size = query_count.div_ceil(threads.clamp(1, query_count.max(1))).max(1);
    std::thread::scope(|scope| {
        for (ci, chunk) in results.chunks_mut(chunk_size).enumerate() {
            let base_ref = Arc::clone(base_reader);
            scope.spawn(move || {
                let mut scratch = vec![0.0f32; dim];
                for (qi, slot) in chunk.iter_mut().enumerate() {
                    let global_qi = ci * chunk_size + qi;
                    let filtered: Vec<i32> = keys_reader.ordinals_in_range(global_qi, start, end).unwrap_or_default();
                    *slot = find_top_k_filtered_widened(
                        query_reader.row(global_qi), &base_ref, &filtered, k, dist_fn, &mut scratch,
                    );
                    pb.inc(1);
                }
            });
        }
    });
    results
}

// -- Element type detection ---------------------------------------------------

use crate::pipeline::element_type::ElementType;

// -- CommandOp ----------------------------------------------------------------

impl CommandOp for ComputePrefilteredKnnOp {
    fn command_path(&self) -> &str {
        "compute prefiltered-knn"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_COMPUTE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Brute-force pre-filter KNN ground truth (F facet) — ACORN G_K".into(),
            body: format!(r#"# compute prefiltered-knn

Brute-force pre-filter exact KNN — produces the **F facet** (ACORN's
`G_K`, the perfect-recall filtered ground truth; the legacy filtered-
knn shape).

## Description

A variant of `compute knn` that restricts each query's candidate set to
the base vectors matching a pre-computed predicate. This is **ACORN's
pre-filtering** (§3.2): filter the candidate set first, then take the
top-K by distance. Result cardinality equals K whenever the predicate
matches at least K base vectors.

For the post-filter counterpart (G ∩ R, sparse), see
`compute postfiltered-knn`.

### How Filtering Works

Each query has an associated predicate (e.g., "category = shoes AND
price < 100"). Before distance computation begins, the command loads a
**metadata-indices** slab file — produced by the `compute predicates`
command — that maps each query to the set of base-vector ordinals matching
its predicate. During the distance scan, only those matching ordinals are
evaluated; all other base vectors are skipped entirely.

Queries whose predicate matches zero base vectors produce sentinel values
(-1 for indices, infinity for distances) so that downstream evaluation can
distinguish "no eligible neighbors" from "neighbors not found."

### Partitioned Computation and Caching

For large base vector sets, the base space is split into partitions. Each
partition is processed sequentially with a prefetch thread paging in
upcoming partitions. Per-partition top-K results are cached in `.cache/`,
making runs resumable. A cross-partition merge combines per-partition top-K
into the global top-K for each query — identical to the strategy used by
`compute knn`.

### Output Files

The command produces two files:

- **prefiltered_neighbor_indices.ivec** — for each query, the ordinal
  indices of its K nearest neighbors among the base vectors that match the
  query's predicate.
- **prefiltered_neighbor_distances.fvec** — the corresponding distances.

### Role in the Pipeline

These output files serve as the **pre-filter ground truth (F)**, suitable
for evaluating any filtered ANN engine that aspires to perfect recall
(pre-filter scan engines, ACORN-style predicate-subgraph engines, oracle
partitions). For evaluating post-filter ANN engines without rescue scope,
use the E facet produced by `compute postfiltered-knn`.

## Options

{}

## Notes

- Requires a metadata-indices slab file from the `compute predicates` command.
- Queries with empty metadata-index sets produce sentinel values (-1 indices, infinity distances).
- Thread count of 0 uses the system default (all available cores).
- Partition caching allows incremental and resumable computation.
- The legacy command name `compute filtered-knn` is retained as an alias
  for this command. Existing pipelines keep working unchanged; new
  pipelines should use `compute prefiltered-knn`.
"#, render_options_table(&options)),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "mem".into(), description: "Partition results and top-K heaps".into(), adjustable: true },
            ResourceDesc { name: "threads".into(), description: "Parallel query processing".into(), adjustable: true },
            ResourceDesc { name: "readahead".into(), description: "Sequential prefetch for mmap'd base vectors".into(), adjustable: false },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let base_str = match options.require("base") {
            Ok(s) => s, Err(e) => return error_result(e, start),
        };
        let query_str = match options.require("query") {
            Ok(s) => s, Err(e) => return error_result(e, start),
        };
        let keys_str = match options.require("metadata-indices") {
            Ok(s) => s, Err(e) => return error_result(e, start),
        };
        let indices_str = match options.require("indices") {
            Ok(s) => s, Err(e) => return error_result(e, start),
        };

        let k: usize = match options.require("neighbors") {
            Ok(s) => match s.parse() {
                Ok(n) if n > 0 => n,
                _ => return error_result(format!("invalid neighbors: '{}'", s), start),
            },
            Err(e) => return error_result(e, start),
        };

        let metric_str = options.get("metric").unwrap_or("L2");
        let metric = match Metric::parse(metric_str) {
            Some(m) => m,
            None => return error_result(
                format!("unknown metric: '{}'. Use L2, COSINE, DOT_PRODUCT, or L1", metric_str),
                start,
            ),
        };

        // Resolve thread count, treating 0 as "auto" at every layer
        // (CLI default, missing option, and governor-returns-zero are all
        // valid auto-detect signals). Without the governor guard a
        // 128-core box silently runs single-threaded.
        let auto_threads = || {
            let from_governor = ctx.governor.current("threads").unwrap_or(0) as usize;
            if from_governor > 0 { from_governor } else { ctx.threads.max(1) }
        };
        let threads: usize = match options.parse_opt::<usize>("threads") {
            Ok(Some(0)) | Ok(None) => auto_threads(),
            Ok(Some(v)) => v,
            Err(e) => return error_result(e, start),
        };

        let partition_size: usize = match options.parse_opt::<usize>("partition_size") {
            Ok(Some(v)) => v,
            Ok(None) => ctx.governor.current("segmentsize")
                .map(|v| v as usize)
                .unwrap_or(1_000_000),
            Err(e) => return error_result(e, start),
        };

        let step_id = if ctx.step_id.is_empty() {
            "compute-filtered-knn".to_string()
        } else {
            ctx.step_id.clone()
        };

        let base_source = match resolve_source(base_str, &ctx.workspace) {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let base_path = base_source.path.clone();
        let base_window = base_source.window;
        // The results index numbers rows of the metadata facet from its
        // first record, and this command numbers its neighbors from the
        // first vector of the base window. The two are one numbering
        // only when the window starts at zero; past it, the truth
        // written here and the post-filter truth derived beside it
        // would each name rows the other does not mean.
        if let Some((window_start, _)) = base_window
            && window_start > 0
        {
            return error_result(
                format!(
                    "the base window starts at {window_start}; a filtered ground truth is defined for a base \
                     that starts at 0, where its neighbors and the rows its predicates admit share one \
                     numbering. Give the base as a prefix (`[0..N)`) of a file that holds the profile's \
                     vectors from its first record"
                ),
                start,
            );
        }
        let query_path = resolve_path(query_str, &ctx.workspace);
        let keys_path = resolve_path(keys_str, &ctx.workspace);
        let indices_path = resolve_path(indices_str, &ctx.workspace);
        let distances_path = options
            .get("distances")
            .map(|s| resolve_path(s, &ctx.workspace));

        // Create output directories
        for path in std::iter::once(&indices_path).chain(distances_path.iter()) {
            if let Some(parent) = path.parent()
                && !parent.exists()
                    && let Err(e) = std::fs::create_dir_all(parent) {
                        return error_result(format!("failed to create directory: {}", e), start);
                    }
        }

        // Load metadata-indices (slab or ivec)
        let keys_reader = match PredicateIndices::open(&keys_path) {
            Ok(r) => r,
            Err(e) => return error_result(format!("failed to open metadata-indices {}: {}", keys_path.display(), e), start),
        };

        // Governor checkpoint
        if ctx.governor.checkpoint() {
            ctx.ui.log("  governor: throttle active");
        }

        let compress_cache = options.get("compress_cache").map(|s| s == "true").unwrap_or(false);

        let etype = match ElementType::from_path(&base_path) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };
        match etype {
            // A type the table widens to f32, with no kernel of its own:
            // scanned at its width, scored by the f32 kernel.
            ElementType::BF16 | ElementType::U8 | ElementType::I8 | ElementType::U16 | ElementType::I16 => {
                let dist_fn = simd_distance::select_distance_fn(metric);
                macro_rules! widened {
                    ($t:ty) => {
                        execute_widened::<$t>(
                            &base_path, &query_path, &keys_reader, &indices_path,
                            distances_path.as_deref(), k, metric, dist_fn, threads,
                            partition_size, &step_id, base_window, compress_cache, ctx, start,
                        )
                    };
                }
                match etype {
                    ElementType::BF16 => widened!(half::bf16),
                    ElementType::U8 => widened!(u8),
                    ElementType::I8 => widened!(i8),
                    ElementType::U16 => widened!(u16),
                    _ => widened!(i16),
                }
            }
            ElementType::F16 => {
                let dist_fn = simd_distance::select_distance_fn_f16(metric);
                execute_f16(
                    &base_path, &query_path, &keys_reader, &indices_path,
                    distances_path.as_deref(), k, metric, dist_fn, threads,
                    partition_size, &step_id, base_window, compress_cache, ctx, start,
                )
            }
            ElementType::F64 => {
                let dist_fn = simd_distance::select_distance_fn_f64(metric);
                execute_f64(
                    &base_path, &query_path, &keys_reader, &indices_path,
                    distances_path.as_deref(), k, metric, dist_fn, threads,
                    partition_size, &step_id, base_window, compress_cache, ctx, start,
                )
            }
            ElementType::F32 => {
                let dist_fn = simd_distance::select_distance_fn(metric);
                execute_f32(
                    &base_path, &query_path, &keys_reader, &indices_path,
                    distances_path.as_deref(), k, metric, dist_fn, threads,
                    partition_size, &step_id, base_window, compress_cache, ctx, start,
                )
            }
            // A type no f32 kernel takes losslessly (the 32- and 64-bit
            // integers): refused, naming the type, rather than rounded.
            other => error_result(
                format!(
                    "a base of {other} elements is not exact as f32; compute prefiltered-knn scores f32, f16 and f64 \
                     natively and widens bf16 and the 8- and 16-bit integers"
                ),
                start,
            ),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            opt("base", "Path", true, None, "Base vectors file: f32, f16, f64, or bf16 / 8- and 16-bit integers (widened to f32)", OptionRole::Input),
            opt("query", "Path", true, None, "Query vectors file: the base's type, or any type that reads as f32 for a widened base", OptionRole::Input),
            opt("metadata-indices", "Path", true, None, "Metadata-indices slab from compute predicates", OptionRole::Input),
            opt("indices", "Path", true, None, "Output neighbor indices (ivec)", OptionRole::Output),
            opt("distances", "Path", false, None, "Output neighbor distances (fvec)", OptionRole::Output),
            opt("neighbors", "int", true, None, "Number of nearest neighbors (k)", OptionRole::Config),
            opt("metric", "enum", false, Some("L2"), "Distance metric: L2, COSINE, DOT_PRODUCT, L1", OptionRole::Config),
            opt("threads", "int", false, Some("0"), "Thread count (0 = auto)", OptionRole::Config),
            opt("partition_size", "int", false, Some("1000000"), "Base vectors per partition for cache-backed computation", OptionRole::Config),
            opt("compress_cache", "bool", false, Some("false"), "Gzip-compress partition cache files", OptionRole::Config),
        ]
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        crate::pipeline::command::manifest_from_keys(
            step_id, self.command_path(), options,
            &["base", "query", "metadata-indices"],
            &["indices", "distances"],
        )
    }
}

// -- Execute (f32) ------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn execute_f32(
    base_path: &Path,
    query_path: &Path,
    keys_reader: &PredicateIndices,
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    metric: Metric,
    dist_fn: fn(&[f32], &[f32]) -> f32,
    threads: usize,
    partition_size: usize,
    step_id: &str,
    base_window: Option<(usize, usize)>,
    compress_cache: bool,
    ctx: &mut StreamContext,
    start: Instant,
) -> CommandResult {
    ctx.ui.log(&format!("  opening base vectors: {}", base_path.display()));
    let base_reader = match XvecReader::<f32>::open_path(base_path) {
        Ok(r) => Arc::new(r),
        Err(e) => return error_result(format!("open base: {}", e), start),
    };
    ctx.ui.log(&format!("  opening query vectors: {}", query_path.display()));
    let query_reader = match XvecReader::<f32>::open_path(query_path) {
        Ok(r) => r,
        Err(e) => return error_result(format!("open query: {}", e), start),
    };

    let file_count = <XvecReader<f32> as VectorReader<f32>>::count(&*base_reader);
    let query_count = <XvecReader<f32> as VectorReader<f32>>::count(&query_reader);
    let keys_count = keys_reader.count();
    let actual_count = query_count.min(keys_count);

    // Apply window to base vectors
    let (base_offset, base_count) = match base_window {
        Some((ws, we)) => {
            let ws = ws.min(file_count);
            let we = we.min(file_count);
            (ws, we.saturating_sub(ws))
        }
        None => (0, file_count),
    };

    let base_bytes = base_count as u64 * base_reader.entry_size() as u64;
    ctx.ui.log(&format!(
        "filtered KNN: {} queries x {} base vectors (f32), k={}, metric={:?}, threads={}",
        format_count(actual_count), format_count(base_count), k, metric, threads,
    ));
    ctx.ui.log(&format!(
        "  base: {} ({})  keys: {} records",
        base_path.file_name().unwrap_or_default().to_string_lossy(),
        format_bytes(base_bytes),
        format_count(keys_count),
    ));

    execute_with_partitions(
        &query_reader, &base_reader, keys_reader, base_offset, base_count, actual_count,
        indices_path, distances_path, k, metric, dist_fn, threads, partition_size,
        step_id, compress_cache, ctx, start, compute_partition_filtered_f32,
    )
}

// -- Execute (f16) ------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn execute_f16(
    base_path: &Path,
    query_path: &Path,
    keys_reader: &PredicateIndices,
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    metric: Metric,
    dist_fn: fn(&[half::f16], &[half::f16]) -> f32,
    threads: usize,
    partition_size: usize,
    step_id: &str,
    base_window: Option<(usize, usize)>,
    compress_cache: bool,
    ctx: &mut StreamContext,
    start: Instant,
) -> CommandResult {
    ctx.ui.log(&format!("  opening base vectors: {}", base_path.display()));
    let base_reader = match XvecReader::<half::f16>::open_path(base_path) {
        Ok(r) => Arc::new(r),
        Err(e) => return error_result(format!("open base: {}", e), start),
    };
    ctx.ui.log(&format!("  opening query vectors: {}", query_path.display()));
    let query_reader = match XvecReader::<half::f16>::open_path(query_path) {
        Ok(r) => r,
        Err(e) => return error_result(format!("open query: {}", e), start),
    };

    let file_count = <XvecReader<half::f16> as VectorReader<half::f16>>::count(&*base_reader);
    let query_count = <XvecReader<half::f16> as VectorReader<half::f16>>::count(&query_reader);
    let keys_count = keys_reader.count();
    let actual_count = query_count.min(keys_count);

    // Apply window to base vectors
    let (base_offset, base_count) = match base_window {
        Some((ws, we)) => {
            let ws = ws.min(file_count);
            let we = we.min(file_count);
            (ws, we.saturating_sub(ws))
        }
        None => (0, file_count),
    };

    let base_bytes = base_count as u64 * base_reader.entry_size() as u64;
    ctx.ui.log(&format!(
        "filtered KNN: {} queries x {} base vectors (f16), k={}, metric={:?}, threads={}",
        format_count(actual_count), format_count(base_count), k, metric, threads,
    ));
    ctx.ui.log(&format!(
        "  base: {} ({})  keys: {} records",
        base_path.file_name().unwrap_or_default().to_string_lossy(),
        format_bytes(base_bytes),
        format_count(keys_count),
    ));

    execute_with_partitions(
        &query_reader, &base_reader, keys_reader, base_offset, base_count, actual_count,
        indices_path, distances_path, k, metric, dist_fn, threads, partition_size,
        step_id, compress_cache, ctx, start, compute_partition_filtered_f16,
    )
}

// -- Execute (widened) --------------------------------------------------------

/// Execute filtered KNN over a base of `T` that widens to f32 without a
/// kernel of its own (bf16, the 8- and 16-bit integers): scanned at its
/// own width, scored by the f32 kernels, with the queries read as f32.
#[allow(clippy::too_many_arguments)]
fn execute_widened<T: WidenToF32>(
    base_path: &Path,
    query_path: &Path,
    keys_reader: &PredicateIndices,
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    metric: Metric,
    dist_fn: fn(&[f32], &[f32]) -> f32,
    threads: usize,
    partition_size: usize,
    step_id: &str,
    base_window: Option<(usize, usize)>,
    compress_cache: bool,
    ctx: &mut StreamContext,
    start: Instant,
) -> CommandResult {
    ctx.ui.log(&format!("  opening base vectors: {}", base_path.display()));
    let base_reader = match XvecReader::<T>::open_path(base_path) {
        Ok(r) => Arc::new(r),
        Err(e) => return error_result(format!("open base: {}", e), start),
    };
    ctx.ui.log(&format!("  opening query vectors: {}", query_path.display()));
    let query_reader = match F32Queries::read(query_path) {
        Ok(r) => r,
        Err(e) => return error_result(format!("open query: {}", e), start),
    };

    let file_count = <XvecReader<T> as VectorReader<T>>::count(&*base_reader);
    let query_count = query_reader.count;
    let keys_count = keys_reader.count();
    let actual_count = query_count.min(keys_count);

    // Apply window to base vectors
    let (base_offset, base_count) = match base_window {
        Some((ws, we)) => {
            let ws = ws.min(file_count);
            let we = we.min(file_count);
            (ws, we.saturating_sub(ws))
        }
        None => (0, file_count),
    };

    let base_bytes = base_count as u64 * base_reader.entry_size() as u64;
    ctx.ui.log(&format!(
        "filtered KNN: {} queries x {} base vectors ({}), k={}, metric={:?}, threads={}",
        format_count(actual_count), format_count(base_count), T::TYPE.name(), k, metric, threads,
    ));
    ctx.ui.log(&format!(
        "  base: {} ({})  keys: {} records",
        base_path.file_name().unwrap_or_default().to_string_lossy(),
        format_bytes(base_bytes),
        format_count(keys_count),
    ));

    execute_with_partitions(
        &query_reader, &base_reader, keys_reader, base_offset, base_count, actual_count,
        indices_path, distances_path, k, metric, dist_fn, threads, partition_size,
        step_id, compress_cache, ctx, start, compute_partition_filtered_widened::<T>,
    )
}

/// Execute filtered KNN using f64 vectors.
#[allow(clippy::too_many_arguments)]
fn execute_f64(
    base_path: &Path,
    query_path: &Path,
    keys_reader: &PredicateIndices,
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    metric: Metric,
    dist_fn: fn(&[f64], &[f64]) -> f32,
    threads: usize,
    partition_size: usize,
    step_id: &str,
    base_window: Option<(usize, usize)>,
    compress_cache: bool,
    ctx: &mut StreamContext,
    start: Instant,
) -> CommandResult {
    ctx.ui.log(&format!("  opening base vectors: {}", base_path.display()));
    let base_reader = match XvecReader::<f64>::open_path(base_path) {
        Ok(r) => Arc::new(r),
        Err(e) => return error_result(format!("open base: {}", e), start),
    };
    ctx.ui.log(&format!("  opening query vectors: {}", query_path.display()));
    let query_reader = match XvecReader::<f64>::open_path(query_path) {
        Ok(r) => r,
        Err(e) => return error_result(format!("open query: {}", e), start),
    };

    let file_count = VectorReader::<f64>::count(&*base_reader);
    let query_count = VectorReader::<f64>::count(&query_reader);
    let keys_count = keys_reader.count();
    let actual_count = query_count.min(keys_count);

    let (base_offset, base_count) = match base_window {
        Some((ws, we)) => {
            let ws = ws.min(file_count);
            let we = we.min(file_count);
            (ws, we.saturating_sub(ws))
        }
        None => (0, file_count),
    };

    let base_bytes = base_count as u64 * base_reader.entry_size() as u64;
    ctx.ui.log(&format!(
        "filtered KNN: {} queries x {} base vectors (f64), k={}, metric={:?}, threads={}",
        format_count(actual_count), format_count(base_count), k, metric, threads,
    ));
    ctx.ui.log(&format!(
        "  base: {} ({})  keys: {} records",
        base_path.file_name().unwrap_or_default().to_string_lossy(),
        format_bytes(base_bytes),
        format_count(keys_count),
    ));

    execute_with_partitions(
        &query_reader, &base_reader, keys_reader, base_offset, base_count, actual_count,
        indices_path, distances_path, k, metric, dist_fn, threads, partition_size,
        step_id, compress_cache, ctx, start, compute_partition_filtered_f64,
    )
}

// -- Partitioned execution (generic) ------------------------------------------

/// Shared partition/merge logic for both f32 and f16.
///
/// Base vectors are partitioned into contiguous ranges. Each partition is
/// processed sequentially: a prefetch thread warms the page cache, compute
/// threads process all queries against matching ordinals in the partition,
/// and a background writer flushes results to cache.
/// Per-element-type prefiltered-KNN kernel invoked once per base
/// partition: `(query_reader, query_count, base_reader, keys_reader,
/// base_offset, base_count, k, dist_fn, threads, progress) ->
/// per-query neighbors`.
///
/// `Q` holds the queries (the base's own reader, or the queries read
/// as f32 for a widened base) and `D` is the distance function, over
/// `T` or over f32.
type PartitionComputeFn<T, Q, D> = fn(
    &Q, usize, &Arc<XvecReader<T>>, &PredicateIndices,
    usize, usize, usize, D, usize, &ProgressHandle,
) -> Vec<Vec<Neighbor>>;

#[allow(clippy::too_many_arguments)]
fn execute_with_partitions<T: Send + Sync + 'static, Q: Sync, D: Copy>(
    query_reader: &Q,
    base_reader: &Arc<XvecReader<T>>,
    keys_reader: &PredicateIndices,
    base_offset: usize,
    base_count: usize,
    query_count: usize,
    indices_path: &Path,
    distances_path: Option<&Path>,
    k: usize,
    metric: Metric,
    dist_fn: D,
    threads: usize,
    partition_size: usize,
    step_id: &str,
    compress_cache: bool,
    ctx: &mut StreamContext,
    start: Instant,
    compute_fn: PartitionComputeFn<T, Q, D>,
) -> CommandResult {
    // Single-partition fast path
    if base_count <= partition_size {
        let pb = make_query_progress_bar(query_count as u64, &ctx.ui);
        let results = compute_fn(
            query_reader, query_count, base_reader, keys_reader,
            base_offset, base_offset + base_count, k, dist_fn, threads, &pb,
        );
        pb.finish();

        ctx.ui.log("  writing results...");
        if let Err(e) = write_indices(indices_path, &results, k, base_offset) {
            return error_result(e, start);
        }
        let mut produced = vec![indices_path.to_path_buf()];
        if let Some(dist_path) = distances_path {
            if let Err(e) = write_distances(dist_path, &results, k, metric) {
                return error_result(e, start);
            }
            produced.push(dist_path.to_path_buf());
        }

        // Write verified counts for the bound checker
        for xvec_path in &produced {
            let var_name = format!("verified_count:{}",
                xvec_path.file_name().and_then(|n| n.to_str()).unwrap_or("output"));
            let _ = crate::pipeline::variables::set_and_save(
                &ctx.workspace, &var_name, &query_count.to_string());
            ctx.defaults.insert(var_name, query_count.to_string());
        }

        return CommandResult {
            status: Status::Ok,
            message: format!(
                "filtered KNN: {} queries, k={}, metric={:?}, {} base vectors",
                query_count, k, metric, base_count,
            ),
            produced,
            elapsed: start.elapsed(),
        };
    }

    // -- Multi-partition path -------------------------------------------------

    // Memory-aware partition sizing (REQ-RM-09)
    let partition_size = if let Some(mem_ceiling) = ctx.governor.mem_ceiling() {
        let snapshot = super::super::resource::SystemSnapshot::sample();
        let target = (mem_ceiling as f64 * 0.85) as u64;
        let available = if snapshot.rss_bytes < target {
            target - snapshot.rss_bytes
        } else {
            (mem_ceiling as f64 * 0.10) as u64
        };
        let result_bytes = query_count as u64 * k as u64 * 8;
        let heap_bytes = threads as u64 * k as u64 * 8;
        let fixed_overhead = result_bytes + heap_bytes;

        if fixed_overhead > available {
            ctx.ui.log(&format!(
                "  WARNING: result set alone ({}) exceeds available memory ({})",
                format_bytes(fixed_overhead), format_bytes(available),
            ));
        }

        let remaining = available.saturating_sub(fixed_overhead);
        let entry_size = base_reader.entry_size() as u64;
        if entry_size > 0 {
            let max_partition = (remaining / entry_size) as usize;
            if max_partition < partition_size && max_partition >= 1000 {
                ctx.ui.log(&format!(
                    "  memory-aware partition sizing: {} → {} (available: {}, RSS: {}, ceiling: {})",
                    format_count(partition_size), format_count(max_partition),
                    format_bytes(available), format_bytes(snapshot.rss_bytes),
                    format_bytes(mem_ceiling),
                ));
                max_partition
            } else {
                partition_size
            }
        } else {
            partition_size
        }
    } else {
        partition_size
    };

    // Create cache directory
    if !ctx.cache.exists()
        && let Err(e) = std::fs::create_dir_all(&ctx.cache) {
            return error_result(format!("create cache dir: {}", e), start);
        }

    // Phase 1: Plan partitions and validate cache
    // Use base_count in the cache key so partitions are invalidated when
    // the base vector file changes (e.g., different fraction).
    let base_file_size = base_count as u64;
    let estimated_partitions = base_count.div_ceil(partition_size);
    ctx.ui.log(&format!(
        "  planning ~{} partitions (partition_size={})...",
        estimated_partitions, format_count(partition_size),
    ));

    let plan_pb = ctx.ui.bar(estimated_partitions as u64, "validating cache");

    let base_end = base_offset + base_count;
    let mut partitions: Vec<PartitionMeta> = Vec::new();
    let mut part_start = base_offset;

    // Scan for super-partitions from smaller profiles
    let find_largest_cached = |start: usize, max_end: usize| -> Option<usize> {
        let mut try_end = max_end;
        while try_end > start + partition_size {
            let n = build_cache_path(&ctx.cache, step_id, start, try_end, k, metric, base_file_size, "neighbors", "ivec");
            let d = build_cache_path(&ctx.cache, step_id, start, try_end, k, metric, base_file_size, "distances", "fvec");
            let exists = if compress_cache {
                crate::pipeline::gz_cache::gz_exists(&n) && crate::pipeline::gz_cache::gz_exists(&d)
            } else {
                validate_cache_file(&n, query_count, k, 4) && validate_cache_file(&d, query_count, k, 4)
            };
            if exists { return Some(try_end); }
            try_end = ((try_end - start - 1) / partition_size) * partition_size + start;
            if try_end <= start { break; }
        }
        None
    };

    while part_start < base_end {
        let (part_end, neighbors_path, dist_cache_path, cached) =
            if let Some(super_end) = find_largest_cached(part_start, base_end) {
                ctx.ui.log(&format!("  reusing cached super-partition [{}, {})",
                    format_count(part_start), format_count(super_end)));
                let n = build_cache_path(&ctx.cache, step_id, part_start, super_end, k, metric, base_file_size, "neighbors", "ivec");
                let d = build_cache_path(&ctx.cache, step_id, part_start, super_end, k, metric, base_file_size, "distances", "fvec");
                (super_end, n, d, true)
            } else {
                let pe = std::cmp::min(part_start + partition_size, base_end);
                let n = build_cache_path(&ctx.cache, step_id, part_start, pe, k, metric, base_file_size, "neighbors", "ivec");
                let d = build_cache_path(&ctx.cache, step_id, part_start, pe, k, metric, base_file_size, "distances", "fvec");
                let c = if compress_cache {
                    crate::pipeline::gz_cache::gz_exists(&n) && crate::pipeline::gz_cache::gz_exists(&d)
                } else {
                    validate_cache_file(&n, query_count, k, 4) && validate_cache_file(&d, query_count, k, 4)
                };
                (pe, n, d, c)
            };

        partitions.push(PartitionMeta {
            start: part_start,
            end: part_end,
            neighbors_path,
            distances_path: dist_cache_path,
            cached,
        });
        plan_pb.inc(1);
        part_start = part_end;
    }
    plan_pb.finish();

    let num_partitions = partitions.len();
    let cached_count = partitions.iter().filter(|p| p.cached).count();
    let to_compute = num_partitions - cached_count;

    ctx.ui.log(&format!(
        "  {} partitions of {} base vectors ({} cached, {} to compute)",
        num_partitions, format_count(partition_size), cached_count, to_compute,
    ));

    // Phase 2: Compute missing partitions with background writer
    //
    // Unlike unfiltered KNN which sequentially scans every base vector in a
    // partition, filtered KNN only accesses the sparse set of matching
    // ordinals. Prefetching entire partitions would page in data that is
    // never touched, bloating RSS. Instead we rely on demand-paging: the
    // kernel faults in only the pages containing matching ordinals.
    // release_range still frees completed partition pages afterward.

    let part_pb = ctx.ui.bar(num_partitions as u64, "computing partitions");

    let mut prev_writer: Option<std::thread::JoinHandle<Result<(), String>>> = None;

    for (pi, part) in partitions.iter().enumerate() {
        if part.cached {
            part_pb.inc(1);
            continue;
        }

        // Governor checkpoint at partition boundary
        if ctx.governor.checkpoint() {
            log::info!(
                "partition {}/{} — governor throttle active",
                pi + 1, num_partitions,
            );
        }

        // One tick per query whose candidates in this partition were
        // searched; the total is the query count, so the bar reads as
        // the partition's progress and not as an open count.
        let query_pb = ctx.ui.bar_with_unit(
            query_count as u64,
            format!("queries in partition {}/{}", pi + 1, num_partitions),
            "queries",
        );
        let results = compute_fn(
            query_reader, query_count, base_reader, keys_reader,
            part.start, part.end, k, dist_fn, threads,
            &query_pb,
        );
        query_pb.finish();

        // Wait for previous background writer
        if let Some(handle) = prev_writer.take() {
            match join_writer_with_spinner(handle, "previous", &ctx.ui) {
                Ok(()) => {}
                Err(msg) => return error_result(msg, start),
            }
        }

        // Spawn background writer
        let neighbors_path = part.neighbors_path.clone();
        let distances_path_clone = part.distances_path.clone();
        let part_start_idx = part.start;
        let part_end_idx = part.end;
        let part_query_count = query_count;
        let cc = compress_cache;
        let part_metric = metric;
        prev_writer = Some(std::thread::spawn(move || {
            let meta = PartitionMeta {
                start: part_start_idx,
                end: part_end_idx,
                neighbors_path,
                distances_path: distances_path_clone,
                cached: false,
            };
            write_partition_cache(&meta, &results, k, part_query_count, cc, part_metric)
        }));

        // Release completed partition's pages from page cache
        base_reader.release_range(part.start, part.end);

        part_pb.inc(1);
    }

    // Wait for final background writer
    if let Some(handle) = prev_writer.take() {
        match join_writer_with_spinner(handle, "final", &ctx.ui) {
            Ok(()) => {}
            Err(msg) => return error_result(msg, start),
        }
    }
    part_pb.finish();

    // Phase 3: Cross-partition merge
    ctx.ui.log(&format!(
        "  merging {} partitions ({} queries)...",
        num_partitions, format_count(query_count),
    ));

    if let Err(e) = merge_partitions(
        &partitions, indices_path, distances_path, k, query_count, base_offset, compress_cache, metric, &ctx.ui,
    ) {
        return error_result(format!("merge failed: {}", e), start);
    }

    // Save merged result as cache partition for reuse by larger profiles
    if num_partitions > 1 {
        let full_neighbors = build_cache_path(
            &ctx.cache, step_id, base_offset, base_end, k, metric, base_file_size, "neighbors", "ivec",
        );
        let full_distances = build_cache_path(
            &ctx.cache, step_id, base_offset, base_end, k, metric, base_file_size, "distances", "fvec",
        );
        if !full_neighbors.exists() {
            let _ = std::fs::copy(indices_path, &full_neighbors);
        }
        if let Some(dp) = distances_path
            && !full_distances.exists() {
                let _ = std::fs::copy(dp, &full_distances);
            }
        ctx.ui.log(&format!(
            "  cached merged result as partition [{}, {}) for reuse by larger profiles",
            format_count(base_offset), format_count(base_end),
        ));
    }

    let mut produced = vec![indices_path.to_path_buf()];
    if let Some(dp) = distances_path {
        produced.push(dp.to_path_buf());
    }

    // Write verified counts for the bound checker
    for xvec_path in &produced {
        let var_name = format!("verified_count:{}",
            xvec_path.file_name().and_then(|n| n.to_str()).unwrap_or("output"));
        let _ = crate::pipeline::variables::set_and_save(
            &ctx.workspace, &var_name, &query_count.to_string());
        ctx.defaults.insert(var_name, query_count.to_string());
    }

    CommandResult {
        status: Status::Ok,
        message: format!(
            "filtered KNN: {} queries, k={}, metric={:?}, {} base vectors ({} partitions)",
            query_count, k, metric, base_count, num_partitions,
        ),
        produced,
        elapsed: start.elapsed(),
    }
}

// -- Helpers ------------------------------------------------------------------

fn make_query_progress_bar(total: u64, ui: &UiHandle) -> ProgressHandle {
    ui.bar(total, "queries")
}

fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut result = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 { result.push(','); }
        result.push(ch);
    }
    result.chars().rev().collect()
}

fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    const TIB: u64 = 1024 * 1024 * 1024 * 1024;
    if bytes >= TIB { format!("{:.1} TiB", bytes as f64 / TIB as f64) }
    else if bytes >= GIB { format!("{:.1} GiB", bytes as f64 / GIB as f64) }
    else if bytes >= MIB { format!("{:.1} MiB", bytes as f64 / MIB as f64) }
    else if bytes >= KIB { format!("{:.1} KiB", bytes as f64 / KIB as f64) }
    else { format!("{} B", bytes) }
}

fn resolve_path(path_str: &str, workspace: &Path) -> PathBuf {
    let p = PathBuf::from(path_str);
    if p.is_absolute() { p } else { workspace.join(p) }
}

fn join_writer_with_spinner(
    handle: std::thread::JoinHandle<Result<(), String>>,
    label: &str,
    ui: &UiHandle,
) -> Result<(), String> {
    if !handle.is_finished() {
        let sp = ui.spinner(format!("flushing {} cache write...", label));
        let result = handle.join();
        sp.finish();
        match result {
            Ok(inner) => inner,
            Err(_) => Err("partition cache writer thread panicked".to_string()),
        }
    } else {
        match handle.join() {
            Ok(inner) => inner,
            Err(_) => Err("partition cache writer thread panicked".to_string()),
        }
    }
}

fn error_result(message: String, start: Instant) -> CommandResult {
    CommandResult {
        status: Status::Error,
        message,
        produced: vec![],
        elapsed: start.elapsed(),
    }
}

fn opt(name: &str, type_name: &str, required: bool, default: Option<&str>, desc: &str, role: OptionRole) -> OptionDesc {
    OptionDesc {
        name: name.to_string(),
        type_name: type_name.to_string(),
        required,
        default: default.map(|s| s.to_string()),
        description: desc.to_string(), extended_description: None,
        role,
}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::command::StreamContext;
    use crate::pipeline::progress::ProgressLog;
    use indexmap::IndexMap;
    use slabtastic::{SlabWriter, WriterConfig};

    fn test_ctx(dir: &std::path::Path) -> StreamContext {
        StreamContext {
            attributes: Vec::new(),
            dataset_name: String::new(),
            profile: String::new(),
            profile_names: vec![],
            workspace: dir.to_path_buf(),
            cache: dir.join(".cache"),
            defaults: IndexMap::new(),
            dry_run: false,
            progress: ProgressLog::new(),
            threads: 1,
            step_id: String::new(),
            governor: crate::pipeline::resource::ResourceGovernor::default_governor(),
            ui: veks_core::ui::UiHandle::new(std::sync::Arc::new(veks_core::ui::TestSink::new())),
            status_interval: std::time::Duration::from_secs(1),
            estimated_total_steps: 0,
            provenance_selector: crate::pipeline::provenance::ProvenanceFlags::STRICT,
        }
    }

    /// Create a small fvec file with `count` vectors of `dim` dimensions.
    fn create_fvec(dir: &std::path::Path, name: &str, dim: usize, count: usize) -> std::path::PathBuf {
        use byteorder::WriteBytesExt;
        let path = dir.join(name);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for i in 0..count {
            f.write_i32::<LittleEndian>(dim as i32).unwrap();
            for d in 0..dim {
                f.write_f32::<LittleEndian>((i * dim + d) as f32).unwrap();
            }
        }
        f.flush().unwrap();
        path
    }

    /// Create a metadata-indices slab where each record contains the given ordinals.
    fn create_keys_slab(dir: &std::path::Path, name: &str, keys: &[Vec<i32>]) -> std::path::PathBuf {
        use byteorder::WriteBytesExt;
        let path = dir.join(name);
        let config = WriterConfig::new(512, 4096, u32::MAX, false).unwrap();
        let mut writer = SlabWriter::new(&path, config).unwrap();
        for ordinals in keys {
            let mut buf = Vec::with_capacity(ordinals.len() * 4);
            for &ord in ordinals {
                buf.write_i32::<LittleEndian>(ord).unwrap();
            }
            writer.add_record(&buf).unwrap();
        }
        writer.finish().unwrap();
        path
    }

    /// Write `vectors` as an xvec of `T` (values chosen exact in every
    /// widened type), under the canonical extension of `T`.
    fn write_typed<T: crate::pipeline::element_type::Element>(dir: &std::path::Path, name: &str, vectors: &[Vec<f32>]) -> std::path::PathBuf {
        use veks_datatypes::{Container, Value};
        let path = dir.join(format!("{name}.{}", T::TYPE.extension(Container::Vec)));
        let mut bytes = Vec::new();
        let mut elem = vec![0u8; T::SIZE];
        for v in vectors {
            bytes.extend_from_slice(&(v.len() as i32).to_le_bytes());
            for &x in v {
                let value = if T::TYPE.is_integer() { Value::Int(x as i128) } else { Value::Float(x as f64) };
                T::from_value(value).expect("exact in every widened type").write_le_bytes(&mut elem);
                bytes.extend_from_slice(&elem);
            }
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Run prefiltered KNN and return its indices rows.
    fn prefiltered_rows(ws: &std::path::Path, base: &std::path::Path, query: &std::path::Path, keys: &std::path::Path, partition: usize, tag: &str) -> Vec<Vec<i32>> {
        let mut ctx = test_ctx(ws);
        let indices_path = ws.join(format!("indices_{tag}.ivecs"));
        let mut opts = Options::new();
        opts.set("base", base.to_string_lossy().to_string());
        opts.set("query", query.to_string_lossy().to_string());
        opts.set("metadata-indices", keys.to_string_lossy().to_string());
        opts.set("indices", indices_path.to_string_lossy().to_string());
        opts.set("neighbors", "3".to_string());
        opts.set("metric", "L2".to_string());
        opts.set("partition_size", partition.to_string());
        let result = ComputePrefilteredKnnOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{tag}: {}", result.message);
        let r = XvecReader::<i32>::open_path(&indices_path).unwrap();
        (0..<XvecReader<i32> as VectorReader<i32>>::count(&r)).map(|i| r.get_slice(i).to_vec()).collect()
    }

    /// **A bf16 and a u8 base answer as the f32 base does** (SRD element
    /// access §10): the same vectors, written at each type, filtered by
    /// the same predicate results, give the same neighbors — in one
    /// partition and across several — with the queries read as f32.
    #[test]
    fn a_bf16_and_a_u8_base_filter_to_the_f32_answer() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let dim = 4;
        let vectors: Vec<Vec<f32>> = (0..24).map(|i| (0..dim).map(|d| ((i * 7 + d * 3) % 32) as f32).collect()).collect();
        let queries: Vec<Vec<f32>> = (0..4).map(|q| (0..dim).map(|d| ((q * 5 + d) % 32) as f32).collect()).collect();
        let query = write_typed::<f32>(ws, "query", &queries);
        let keys = create_keys_slab(ws, "keys.slab", &[
            (0..24).step_by(2).collect(), (1..24).step_by(3).collect(), (0..24).collect(), vec![5, 17],
        ]);
        let base_f32 = write_typed::<f32>(ws, "base", &vectors);
        for partition in [1_000_000, 7] {
            let want = prefiltered_rows(ws, &base_f32, &query, &keys, partition, &format!("f32_{partition}"));
            for (ty, base) in [
                ("bf16", write_typed::<half::bf16>(ws, "base", &vectors)),
                ("u8", write_typed::<u8>(ws, "base", &vectors)),
            ] {
                let got = prefiltered_rows(ws, &base, &query, &keys, partition, &format!("{ty}_{partition}"));
                assert_eq!(got, want, "{ty} base, partition {partition}");
            }
        }
    }

    /// **A base no f32 kernel takes exactly is refused by name**, not
    /// rounded: an i32 base names its type.
    #[test]
    fn an_i32_base_is_refused_by_name() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let base = write_typed::<i32>(ws, "base", &[vec![1.0, 2.0]]);
        let query = write_typed::<f32>(ws, "query", &[vec![1.0, 2.0]]);
        let keys = create_keys_slab(ws, "keys.slab", &[vec![0]]);
        let mut ctx = test_ctx(ws);
        let mut opts = Options::new();
        opts.set("base", base.to_string_lossy().to_string());
        opts.set("query", query.to_string_lossy().to_string());
        opts.set("metadata-indices", keys.to_string_lossy().to_string());
        opts.set("indices", ws.join("i.ivecs").to_string_lossy().to_string());
        opts.set("neighbors", "1".to_string());
        let result = ComputePrefilteredKnnOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("i32"), "{}", result.message);
    }

    #[test]
    fn test_filtered_knn_basic() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let dim = 4;
        let base_path = create_fvec(ws, "base.fvec", dim, 10);
        let query_path = create_fvec(ws, "query.fvec", dim, 3);

        let keys = vec![
            vec![0, 2, 4, 6, 8],
            vec![1, 3, 5, 7, 9],
            (0..10).collect(),
        ];
        let keys_path = create_keys_slab(ws, "keys.slab", &keys);
        let indices_path = ws.join("indices.ivec");

        let mut opts = Options::new();
        opts.set("base", base_path.to_string_lossy().to_string());
        opts.set("query", query_path.to_string_lossy().to_string());
        opts.set("metadata-indices", keys_path.to_string_lossy().to_string());
        opts.set("indices", indices_path.to_string_lossy().to_string());
        opts.set("neighbors", "3".to_string());
        opts.set("metric", "L2".to_string());

        let mut op = ComputePrefilteredKnnOp;
        let result = op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "failed: {}", result.message);

        // 3 queries × (4 + 3*4) = 48 bytes
        let meta = std::fs::metadata(&indices_path).unwrap();
        assert_eq!(meta.len(), 48);
    }

    #[test]
    fn test_filtered_knn_empty_filter() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let dim = 4;
        let base_path = create_fvec(ws, "base.fvec", dim, 10);
        let query_path = create_fvec(ws, "query.fvec", dim, 1);

        let keys = vec![vec![]];
        let keys_path = create_keys_slab(ws, "keys.slab", &keys);
        let indices_path = ws.join("indices.ivec");

        let mut opts = Options::new();
        opts.set("base", base_path.to_string_lossy().to_string());
        opts.set("query", query_path.to_string_lossy().to_string());
        opts.set("metadata-indices", keys_path.to_string_lossy().to_string());
        opts.set("indices", indices_path.to_string_lossy().to_string());
        opts.set("neighbors", "5".to_string());
        opts.set("metric", "L2".to_string());

        let mut op = ComputePrefilteredKnnOp;
        let result = op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "failed: {}", result.message);

        let data = std::fs::read(&indices_path).unwrap();
        let mut cursor = std::io::Cursor::new(&data);
        let dim_val = cursor.read_i32::<LittleEndian>().unwrap();
        assert_eq!(dim_val, 5);
        for _ in 0..5 {
            assert_eq!(cursor.read_i32::<LittleEndian>().unwrap(), -1);
        }
    }

    #[test]
    fn test_filtered_knn_multi_partition() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);
        // Use cache dir so partition files are written
        std::fs::create_dir_all(ws.join(".cache")).unwrap();
        ctx.step_id = "test-fknn".to_string();

        let dim = 4;
        // 10 base vectors, 2 queries
        let base_path = create_fvec(ws, "base.fvec", dim, 10);
        let query_path = create_fvec(ws, "query.fvec", dim, 2);

        // Query 0 matches ordinals [0, 5, 9]
        // Query 1 matches ordinals [3, 7]
        let keys = vec![
            vec![0, 5, 9],
            vec![3, 7],
        ];
        let keys_path = create_keys_slab(ws, "keys.slab", &keys);
        let indices_path = ws.join("indices.ivec");
        let distances_path = ws.join("distances.fvec");

        let mut opts = Options::new();
        opts.set("base", base_path.to_string_lossy().to_string());
        opts.set("query", query_path.to_string_lossy().to_string());
        opts.set("metadata-indices", keys_path.to_string_lossy().to_string());
        opts.set("indices", indices_path.to_string_lossy().to_string());
        opts.set("distances", distances_path.to_string_lossy().to_string());
        opts.set("neighbors", "2".to_string());
        opts.set("metric", "L2".to_string());
        // Force multiple partitions: 3 base vectors per partition → 4 partitions
        opts.set("partition_size", "3".to_string());

        let mut op = ComputePrefilteredKnnOp;
        let result = op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "failed: {}", result.message);

        // 2 queries × (4 + 2*4) = 24 bytes each file
        assert_eq!(std::fs::metadata(&indices_path).unwrap().len(), 24);
        assert_eq!(std::fs::metadata(&distances_path).unwrap().len(), 24);

        // Verify cache files were created (4 partitions × 2 files each)
        let cache_files: Vec<_> = std::fs::read_dir(ws.join(".cache"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("fknn"))
            .collect();
        assert_eq!(cache_files.len(), 10, "expected 10 cache files (4 partitions × 2 + 1 super-partition × 2)");

        // Read indices and verify query 0's top-2 neighbors are from [0, 5, 9]
        let data = std::fs::read(&indices_path).unwrap();
        let mut cursor = std::io::Cursor::new(&data);
        // Query 0
        let dim_val = cursor.read_i32::<LittleEndian>().unwrap();
        assert_eq!(dim_val, 2);
        let idx0 = cursor.read_i32::<LittleEndian>().unwrap();
        let idx1 = cursor.read_i32::<LittleEndian>().unwrap();
        assert!(
            [0, 5, 9].contains(&idx0) && [0, 5, 9].contains(&idx1),
            "query 0 results ({}, {}) should be from [0, 5, 9]",
            idx0, idx1,
        );
    }
}
