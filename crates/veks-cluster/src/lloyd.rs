// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. Lloyd's algorithm: the full-batch baseline e-means is
//! measured against.

use std::time::Instant;

use crate::assign::nearest;
use crate::{ClusterError, Clustering, PassStat, Progress, checked_rows, imbalance, initial_centroids};

/// What a Lloyd run is asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LloydConfig {
    /// The number of centroids.
    pub k: usize,
    /// Full passes: each assigns every row, then moves every centroid
    /// to the mean of its rows.
    pub iterations: usize,
    /// The seed of the initial centroids: the same rows an e-means run
    /// of this seed starts from.
    pub seed: u64,
}

impl LloydConfig {
    /// 25 iterations for `k` centroids, seed 1234: the baseline the
    /// e-means paper compares against.
    pub fn new(k: usize) -> Self {
        Self { k, iterations: 25, seed: 1234 }
    }
}

/// Train `config.k` centroids on `data` — rows of `dim` `f32` elements,
/// row-major — with Lloyd's algorithm.
///
/// `progress` is called after every iteration and stops the run by
/// returning `false`. A centroid an iteration assigns nothing keeps its
/// position. As with [`emeans`](crate::emeans), the centroids returned
/// are the means of the last pass's assignments, which `labels` and
/// `counts` report.
///
/// ```
/// use veks_cluster::{LloydConfig, lloyd};
///
/// let rows = [0.0f32, 0.1, 0.2, 9.0, 9.1, 9.2];
/// let found = lloyd(&rows, 1, &LloydConfig { k: 2, iterations: 3, seed: 5 }, &mut |_| true).unwrap();
/// let mut centroids = found.centroids.clone();
/// centroids.sort_by(f32::total_cmp);
/// assert!((centroids[0] - 0.1).abs() < 1e-6 && (centroids[1] - 9.1).abs() < 1e-6);
/// assert_eq!(found.passes.len(), 3);
/// ```
pub fn lloyd(
    data: &[f32],
    dim: usize,
    config: &LloydConfig,
    progress: &mut dyn FnMut(Progress) -> bool,
) -> Result<Clustering, ClusterError> {
    let k = config.k;
    let n = checked_rows(data, dim, k)?;
    if config.iterations == 0 {
        return Err(ClusterError::Invalid("0 iterations train nothing".into()));
    }
    let started = Instant::now();
    let mut centroids = initial_centroids(data, dim, k, config.seed);
    let index: Vec<usize> = (0..n).collect();
    let mut labels = vec![0u32; n];
    let mut counts = vec![0u64; k];
    let mut sums = vec![0.0f64; k * dim];
    let mut passes = Vec::with_capacity(config.iterations);

    for pass in 0..config.iterations {
        let assigned = nearest(data, dim, &index, &centroids);
        counts.fill(0);
        sums.fill(0.0);
        let mut pass_objective = 0.0f64;
        for (row, &(label, distance)) in assigned.iter().enumerate() {
            let j = label as usize;
            labels[row] = label;
            counts[j] += 1;
            pass_objective += distance as f64;
            for (s, &x) in sums[j * dim..(j + 1) * dim].iter_mut().zip(&data[row * dim..(row + 1) * dim]) {
                *s += x as f64;
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                let count = counts[j] as f64;
                for (c, &s) in centroids[j * dim..(j + 1) * dim].iter_mut().zip(&sums[j * dim..(j + 1) * dim]) {
                    *c = (s / count) as f32;
                }
            }
        }
        passes.push(PassStat {
            rows: n,
            objective: pass_objective,
            seconds: started.elapsed().as_secs_f64(),
            imbalance: imbalance(&counts, n),
            splits: 0,
        });
        if !progress(Progress { step: pass + 1, total_steps: config.iterations, pass, passes: config.iterations }) {
            return Err(ClusterError::Cancelled);
        }
    }
    Ok(Clustering { dim, k, centroids, labels, counts, passes })
}
