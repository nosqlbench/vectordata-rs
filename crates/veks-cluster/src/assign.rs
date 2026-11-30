// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. Nearest-centroid assignment by squared L2.

use rayon::prelude::*;
use veks_simd::{DistFnF32, Kernels, Metric};

/// Rows scored per parallel task: enough work to be worth a task, few
/// enough that every core gets several.
const ROWS_PER_TASK: usize = 256;

/// The nearest centroid of every row.
#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    /// Each row's nearest centroid; the lowest index on a tie.
    pub labels: Vec<u32>,
    /// Each row's squared L2 distance to that centroid.
    pub distances: Vec<f32>,
}

/// The nearest centroid of each row of `rows`, by squared L2, across
/// cores. `rows` and `centroids` are row-major with `dim` elements per
/// row.
///
/// # Panics
///
/// When `dim` is 0, when either slice is not whole rows of `dim`, or
/// when there are no centroids.
///
/// ```
/// use veks_cluster::assign;
///
/// let centroids = [0.0f32, 0.0, 4.0, 0.0];
/// let found = assign(&[1.0, 0.0, 3.5, 0.0, 2.0, 0.0], 2, &centroids);
/// assert_eq!(found.labels, [0, 1, 0]); // the tie at x = 2 goes to the lower index
/// assert_eq!(found.distances, [1.0, 0.25, 4.0]);
/// ```
pub fn assign(rows: &[f32], dim: usize, centroids: &[f32]) -> Assignment {
    assert!(dim > 0 && rows.len().is_multiple_of(dim) && centroids.len().is_multiple_of(dim), "whole rows of {dim} elements");
    assert!(!centroids.is_empty(), "at least one centroid");
    let index: Vec<usize> = (0..rows.len() / dim).collect();
    let (labels, distances) = nearest(rows, dim, &index, centroids).into_iter().unzip();
    Assignment { labels, distances }
}

/// The sum over rows of the squared L2 distance to the nearest
/// centroid: the k-means objective of a finished codebook.
///
/// # Panics
///
/// As [`assign`].
pub fn objective(rows: &[f32], dim: usize, centroids: &[f32]) -> f64 {
    assign(rows, dim, centroids).distances.iter().map(|&d| d as f64).sum()
}

/// The nearest centroid and its squared distance for each of the rows
/// `index` names in `data`, in `index` order.
pub(crate) fn nearest(data: &[f32], dim: usize, index: &[usize], centroids: &[f32]) -> Vec<(u32, f32)> {
    let l2 = Kernels::detected().distance_f32(Metric::L2);
    index
        .par_chunks(ROWS_PER_TASK)
        .flat_map_iter(|task| {
            task.iter().map(move |&row| nearest_one(&data[row * dim..(row + 1) * dim], dim, centroids, l2))
        })
        .collect()
}

/// The centroid nearest `row`; the lowest index on a tie.
#[inline]
fn nearest_one(row: &[f32], dim: usize, centroids: &[f32], l2: DistFnF32) -> (u32, f32) {
    let mut best = (0u32, f32::INFINITY);
    for (j, centroid) in centroids.chunks_exact(dim).enumerate() {
        let d = l2(row, centroid);
        if d < best.1 {
            best = (j as u32, d);
        }
    }
    best
}
