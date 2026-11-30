// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. K-means codebook trainers: e-means and a Lloyd baseline.
//!
//! A codebook — `k` centroids standing for `n` vectors — is what a
//! vector-search index is built on: the coarse quantizer of an inverted
//! file, the sub-quantizers of product quantization. This crate trains
//! one two ways, from the same initial centroids, and reports the same
//! measurements for both, so one can be judged against the other:
//!
//! - [`emeans`]: mini-batch k-means with an exponential moving average
//!   of each cluster's mass and position, a cosine-annealed step, and a
//!   batch size and initial step chosen by fitted power laws
//!   ([`Recipe`]). Algorithm 1 of "E-Means: Scaling Laws for Mini-Batch
//!   K-Means" (<https://arxiv.org/abs/2611.09501>), with the constants
//!   of the reference implementation in Faiss `contrib/e_means`.
//! - [`lloyd`]: full-batch Lloyd's algorithm, the baseline.
//!
//! What a codebook is worth to a search is then measured directly:
//! [`InvertedFile`] files every row under its nearest centroid, and
//! [`recall_at_probes`] reports, per number of lists scanned, how many
//! of each query's true neighbours a search finds and how much of the
//! data it reads to find them.
//!
//! Rows are `f32`, row-major in one slice, and distance is squared L2 on
//! the [`veks_simd`] kernel. Every run is a function of its seed.
//!
//! ```
//! use veks_cluster::{EmeansConfig, LloydConfig, emeans, lloyd, objective};
//!
//! // 200 points around each of four corners
//! let rows: Vec<f32> = (0..800)
//!     .flat_map(|i| {
//!         let (cx, cy) = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)][i % 4];
//!         [cx + (i % 7) as f32 * 0.01, cy + (i % 5) as f32 * 0.01]
//!     })
//!     .collect();
//!
//! let fast = emeans(&rows, 2, &EmeansConfig::new(4), &mut |_| true).unwrap();
//! let base = lloyd(&rows, 2, &LloydConfig::new(4), &mut |_| true).unwrap();
//! // the same codebook quality, measured the same way
//! let (e, l) = (objective(&rows, 2, &fast.centroids), objective(&rows, 2, &base.centroids));
//! assert!(e <= l * 1.05 + 1e-6, "e-means {e} vs lloyd {l}");
//! assert_eq!(fast.counts.iter().sum::<u64>(), 800);
//! ```

#![warn(missing_docs)]

mod assign;
mod emeans;
mod ivf;
mod lloyd;
mod recipe;

pub use assign::{Assignment, assign, objective};
pub use emeans::emeans;
pub use ivf::{Hit, InvertedFile, ProbeRecall, ROWS_PER_REPORT, recall_at_probes};
pub use lloyd::{LloydConfig, lloyd};
pub use recipe::{BatchLaw, EmeansConfig, Recipe};

use std::fmt;

/// The label of a row the last pass did not visit: an e-means run of
/// less than one epoch assigns only the rows it read.
pub const UNASSIGNED: u32 = u32::MAX;

/// A trained codebook and how the run that trained it went.
#[derive(Debug, Clone, PartialEq)]
pub struct Clustering {
    /// Elements per row and per centroid.
    pub dim: usize,
    /// The number of centroids.
    pub k: usize,
    /// The centroids, row-major: `k * dim` values.
    pub centroids: Vec<f32>,
    /// Each row's centroid in the last pass, or [`UNASSIGNED`]. The
    /// centroids are the means of these assignments, so a label is the
    /// cluster the row was counted in, which is not always the centroid
    /// nearest it afterwards; [`assign`] gives that.
    pub labels: Vec<u32>,
    /// Rows counted in each centroid in the last pass.
    pub counts: Vec<u64>,
    /// One entry per pass over the data, in order.
    pub passes: Vec<PassStat>,
}

/// What one pass over the data measured.
#[derive(Debug, Clone, PartialEq)]
pub struct PassStat {
    /// Rows read in this pass.
    pub rows: usize,
    /// The sum of squared distances from each row to the centroid it was
    /// assigned to, against the centroids as they stood when the row was
    /// read. For e-means the centroids move within the pass, so this is
    /// a moving figure; [`objective`] measures finished centroids.
    pub objective: f64,
    /// Seconds from the start of the run to the end of this pass.
    pub seconds: f64,
    /// `k * Σ count² / rows²`: 1 for clusters of equal size, `k` when
    /// one cluster holds everything.
    pub imbalance: f64,
    /// Clusters revived by a split during this pass.
    pub splits: usize,
}

/// Where a run is, handed to the progress callback after every update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// Updates applied so far.
    pub step: usize,
    /// Updates the whole run applies.
    pub total_steps: usize,
    /// The pass the last update belonged to, from 0.
    pub pass: usize,
    /// Passes the whole run makes.
    pub passes: usize,
}

/// Why a run produced no codebook.
#[derive(Debug, Clone, PartialEq)]
pub enum ClusterError {
    /// The rows, the dimension and the configuration do not fit together.
    Invalid(String),
    /// The progress callback returned `false`.
    Cancelled,
}

impl fmt::Display for ClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(why) => f.write_str(why),
            Self::Cancelled => f.write_str("clustering was cancelled"),
        }
    }
}

impl std::error::Error for ClusterError {}

/// The row count of `data`, once it is known to hold whole rows of
/// `dim` elements and at least `k` of them.
fn checked_rows(data: &[f32], dim: usize, k: usize) -> Result<usize, ClusterError> {
    if dim == 0 {
        return Err(ClusterError::Invalid("rows of 0 elements cannot be clustered".into()));
    }
    if !data.len().is_multiple_of(dim) {
        return Err(ClusterError::Invalid(format!(
            "{} values are not whole rows of {dim} elements",
            data.len()
        )));
    }
    let n = data.len() / dim;
    if k == 0 {
        return Err(ClusterError::Invalid("0 clusters hold nothing".into()));
    }
    if k > u32::MAX as usize - 1 {
        return Err(ClusterError::Invalid(format!("{k} clusters do not fit a u32 label")));
    }
    if n < k {
        return Err(ClusterError::Invalid(format!("{n} rows cannot seed {k} clusters")));
    }
    Ok(n)
}

/// The run's initial centroids: every row when there are exactly `k`,
/// else `k` distinct rows drawn by `seed`.
fn initial_centroids(data: &[f32], dim: usize, k: usize, seed: u64) -> Vec<f32> {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;

    let n = data.len() / dim;
    if n == k {
        return data.to_vec();
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
    let (chosen, _) = order.partial_shuffle(&mut rng, k);
    let mut centroids = Vec::with_capacity(k * dim);
    for &row in chosen.iter() {
        centroids.extend_from_slice(&data[row * dim..(row + 1) * dim]);
    }
    centroids
}

/// `k * Σ count² / rows²` for one pass's counts.
fn imbalance(counts: &[u64], rows: usize) -> f64 {
    let squares: f64 = counts.iter().map(|&c| (c as f64) * (c as f64)).sum();
    counts.len() as f64 * squares / (rows as f64 * rows as f64)
}
