// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. An inverted file over a codebook, and the recall it
//! gives: what a codebook is worth to a vector search.
//!
//! An inverted file puts every row in the list of its nearest centroid.
//! A query is answered by scanning only the lists of the few centroids
//! nearest it — the *probes* — so the codebook decides both how much is
//! scanned and whether the true neighbours are in what is scanned.
//! [`recall_at_probes`] measures both, against exact ground truth.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;
use veks_simd::{DistFnF32, Kernels, Metric};

use crate::assign::nearest;

/// Rows filed between two progress reports of a build.
pub const ROWS_PER_REPORT: usize = 65_536;

/// Queries answered between two progress reports.
const QUERIES_PER_REPORT: usize = 64;

/// Rows filed under the centroid nearest them.
#[derive(Debug, Clone, PartialEq)]
pub struct InvertedFile {
    dim: usize,
    centroids: Vec<f32>,
    lists: Vec<Vec<u32>>,
    objective: f64,
}

/// One neighbour a search found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// The row's ordinal.
    pub row: u32,
    /// Its squared L2 distance from the query.
    pub distance: f32,
}

/// What searching with one probe count measured, over all queries.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeRecall {
    /// Lists scanned per query.
    pub probes: usize,
    /// The mean, over queries, of the fraction of the true `k` nearest
    /// rows the search returned.
    pub recall: f64,
    /// The mean, over queries, of the fraction of all rows scanned.
    pub scanned: f64,
}

impl InvertedFile {
    /// File each row of `rows` under its nearest centroid, by squared
    /// L2. Rows and centroids are row-major with `dim` elements a row.
    ///
    /// # Panics
    ///
    /// As [`assign`](crate::assign()), and when there are more rows
    /// than a `u32` ordinal holds.
    ///
    /// ```
    /// use veks_cluster::InvertedFile;
    ///
    /// let rows = [0.0f32, 1.0, 9.0, 10.0, 2.0];
    /// let index = InvertedFile::build(&rows, 1, &[1.0, 9.5]);
    /// assert_eq!(index.lists(), [vec![0, 1, 4], vec![2, 3]]);
    /// // one probe scans the nearer list only and still finds the two nearest rows of 8.0
    /// let hits = index.search(&rows, &[8.0], 2, 1);
    /// assert_eq!(hits.iter().map(|h| h.row).collect::<Vec<_>>(), [2, 3]);
    /// ```
    pub fn build(rows: &[f32], dim: usize, centroids: &[f32]) -> Self {
        match Self::build_reporting(rows, dim, centroids, &mut |_| true) {
            Some(index) => index,
            None => unreachable!("a build nothing stops finishes"),
        }
    }

    /// [`build`](Self::build), calling `progress` with the number of
    /// rows filed so far, at least once per [`ROWS_PER_REPORT`] rows.
    /// `progress` stops the build by returning `false`, which is `None`.
    ///
    /// # Panics
    ///
    /// As [`build`](Self::build).
    pub fn build_reporting(
        rows: &[f32],
        dim: usize,
        centroids: &[f32],
        progress: &mut dyn FnMut(usize) -> bool,
    ) -> Option<Self> {
        assert!(dim > 0 && rows.len().is_multiple_of(dim) && centroids.len().is_multiple_of(dim), "whole rows of {dim} elements");
        assert!(!centroids.is_empty(), "at least one centroid");
        let count = rows.len() / dim;
        assert!(count <= u32::MAX as usize, "row ordinals fit a u32");
        let mut lists = vec![Vec::new(); centroids.len() / dim];
        let mut objective = 0.0f64;
        let numbered: Vec<usize> = (0..count).collect();
        let mut filed = 0usize;
        for span in numbered.chunks(ROWS_PER_REPORT) {
            for (&row, (label, distance)) in span.iter().zip(nearest(rows, dim, span, centroids)) {
                lists[label as usize].push(row as u32);
                objective += distance as f64;
            }
            filed += span.len();
            if !progress(filed) {
                return None;
            }
        }
        Some(Self { dim, centroids: centroids.to_vec(), lists, objective })
    }

    /// The rows filed under each centroid, in row order.
    pub fn lists(&self) -> &[Vec<u32>] {
        &self.lists
    }

    /// The sum of squared distances from each row to its centroid: the
    /// codebook's k-means objective on the rows filed.
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// `k · Σ size² / rows²` over the lists: 1 when they are equal. It
    /// is also the mean list scanned per probe as a multiple of the
    /// even share, for a query drawn like the rows.
    pub fn imbalance(&self) -> f64 {
        let rows: usize = self.lists.iter().map(Vec::len).sum();
        let sizes: Vec<u64> = self.lists.iter().map(|l| l.len() as u64).collect();
        crate::imbalance(&sizes, rows)
    }

    /// The `k` rows nearest `query` among the lists of the `probes`
    /// centroids nearest it, nearest first; ties go to the lower row.
    /// `rows` are the rows the file was built on.
    pub fn search(&self, rows: &[f32], query: &[f32], k: usize, probes: usize) -> Vec<Hit> {
        let l2 = Kernels::detected().distance_f32(Metric::L2);
        let mut nearest = Nearest::new(k);
        for &list in self.probe_order(query, l2).iter().take(probes) {
            self.scan(rows, query, list, l2, &mut nearest);
        }
        nearest.into_sorted()
    }

    /// Every centroid, nearest `query` first; ties to the lower index.
    fn probe_order(&self, query: &[f32], l2: DistFnF32) -> Vec<usize> {
        let mut order: Vec<(f32, usize)> =
            self.centroids.chunks_exact(self.dim).enumerate().map(|(j, c)| (l2(query, c), j)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        order.into_iter().map(|(_, j)| j).collect()
    }

    /// Offer every row of one list to `nearest`.
    fn scan(&self, rows: &[f32], query: &[f32], list: usize, l2: DistFnF32, nearest: &mut Nearest) {
        for &row in &self.lists[list] {
            let at = row as usize * self.dim;
            nearest.offer(Hit { row, distance: l2(query, &rows[at..at + self.dim]) });
        }
    }
}

/// The recall of `index` at each of `probes` probe counts, against
/// exact ground truth.
///
/// `queries` are row-major like `rows`. `truth` holds, for each query in
/// order, the ordinals of its true nearest rows, nearest first, `width`
/// to a query; the first `k` of each are what a search is scored
/// against. A probe count above the number of lists scans them all.
/// Results come back in ascending probe order, each count once.
///
/// One query is answered for all probe counts in a single pass, each
/// count extending the scan of the one before. `progress` is called with
/// the number of queries answered, and stops the measurement by
/// returning `false`, which is `None`.
///
/// # Panics
///
/// When `queries` is not whole rows, `truth` is not `width` ordinals a
/// query, or `k` is 0 or above `width`.
///
/// ```
/// use veks_cluster::{InvertedFile, recall_at_probes};
///
/// let rows = [0.0f32, 1.0, 9.0, 10.0, 2.0];
/// let index = InvertedFile::build(&rows, 1, &[1.0, 9.5]);
/// // the two nearest rows of 5.4 are 2.0 (row 4) and 9.0 (row 2), one in each list;
/// // the nearer centroid is 9.5, so one probe scans 2 of the 5 rows and finds one of them
/// let measured = recall_at_probes(&index, &rows, &[5.4], &[4, 2], 2, 2, &[1, 2], &mut |_| true).unwrap();
/// assert_eq!((measured[0].probes, measured[0].recall, measured[0].scanned), (1, 0.5, 0.4));
/// assert_eq!((measured[1].probes, measured[1].recall, measured[1].scanned), (2, 1.0, 1.0));
/// ```
#[allow(clippy::too_many_arguments, reason = "the index, its rows, the queries, their truth and what to measure")]
pub fn recall_at_probes(
    index: &InvertedFile,
    rows: &[f32],
    queries: &[f32],
    truth: &[u32],
    width: usize,
    k: usize,
    probes: &[usize],
    progress: &mut dyn FnMut(usize) -> bool,
) -> Option<Vec<ProbeRecall>> {
    let dim = index.dim;
    assert!(queries.len().is_multiple_of(dim), "whole query rows of {dim} elements");
    let query_count = queries.len() / dim;
    assert!(k > 0 && k <= width, "1 to {width} neighbours are scored, not {k}");
    assert_eq!(truth.len(), query_count * width, "{width} true neighbours for each of {query_count} queries");

    let mut counts: Vec<usize> = probes.iter().map(|&p| p.clamp(1, index.lists.len())).collect();
    counts.sort_unstable();
    counts.dedup();
    let total_rows: usize = index.lists.iter().map(Vec::len).sum();
    let l2 = Kernels::detected().distance_f32(Metric::L2);

    // Per probe count: hits against the truth, and rows scanned.
    let mut hits = vec![0u64; counts.len()];
    let mut scanned = vec![0u64; counts.len()];
    let mut answered = 0usize;
    let numbered: Vec<usize> = (0..query_count).collect();
    for batch in numbered.chunks(QUERIES_PER_REPORT) {
        let measured: Vec<(Vec<u64>, Vec<u64>)> = batch
            .par_iter()
            .map(|&q| {
                let query = &queries[q * dim..(q + 1) * dim];
                let wanted = &truth[q * width..q * width + k];
                let order = index.probe_order(query, l2);
                let mut nearest = Nearest::new(k);
                let (mut probed, mut seen) = (0usize, 0u64);
                let (mut hit, mut scan) = (Vec::with_capacity(counts.len()), Vec::with_capacity(counts.len()));
                for &count in &counts {
                    for &list in &order[probed..count] {
                        index.scan(rows, query, list, l2, &mut nearest);
                        seen += index.lists[list].len() as u64;
                    }
                    probed = count;
                    hit.push(nearest.rows().filter(|row| wanted.contains(row)).count() as u64);
                    scan.push(seen);
                }
                (hit, scan)
            })
            .collect();
        for (hit, scan) in &measured {
            for i in 0..counts.len() {
                hits[i] += hit[i];
                scanned[i] += scan[i];
            }
        }
        answered += batch.len();
        if !progress(answered) {
            return None;
        }
    }

    let queries_f = query_count.max(1) as f64;
    Some(
        counts
            .iter()
            .enumerate()
            .map(|(i, &probes)| ProbeRecall {
                probes,
                recall: hits[i] as f64 / (queries_f * k as f64),
                scanned: scanned[i] as f64 / (queries_f * total_rows.max(1) as f64),
            })
            .collect(),
    )
}

/// The `k` nearest hits offered so far: a max-heap on distance, then
/// row, so the worst kept hit is on top and ties keep the lower row.
struct Nearest {
    k: usize,
    heap: BinaryHeap<Ranked>,
}

/// A hit ordered by distance, then row.
struct Ranked(Hit);

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.distance.total_cmp(&other.0.distance).then(self.0.row.cmp(&other.0.row))
    }
}

impl Nearest {
    fn new(k: usize) -> Self {
        Self { k, heap: BinaryHeap::with_capacity(k + 1) }
    }

    fn offer(&mut self, hit: Hit) {
        if self.heap.len() < self.k {
            self.heap.push(Ranked(hit));
        } else if let Some(worst) = self.heap.peek()
            && Ranked(hit) < *worst
        {
            self.heap.pop();
            self.heap.push(Ranked(hit));
        }
    }

    fn rows(&self) -> impl Iterator<Item = u32> + '_ {
        self.heap.iter().map(|r| r.0.row)
    }

    fn into_sorted(self) -> Vec<Hit> {
        self.heap.into_sorted_vec().into_iter().map(|r| r.0).collect()
    }
}
