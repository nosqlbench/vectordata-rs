// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. The e-means trainer.
//!
//! Each cluster keeps a mass `N_j` and a position `c_j`. A batch is
//! assigned against one fixed snapshot of the positions, giving each
//! cluster a count `n_j` and a mean `m_j`; the update is then the
//! exponential moving average of Algorithm 1, line 8, in its
//! mass-and-position form:
//!
//! ```text
//! N_j ← (1 − α) N_j + α n_j
//! c_j ← c_j + (α n_j / N_j) (m_j − c_j)
//! ```
//!
//! Positions and masses are `f32`, as in the reference implementation;
//! batch sums and objectives are accumulated in `f64`.

use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::assign::nearest;
use crate::recipe::{EmeansConfig, Recipe};
use crate::{ClusterError, Clustering, PassStat, Progress, UNASSIGNED, checked_rows, imbalance, initial_centroids};

/// Updates between revival checks (Algorithm 1, line 9).
const CHECK_UNUSED_EVERY: usize = 5;

/// A cluster's mass before it has been assigned anything. The reference
/// implementation's value; the paper initializes it to 1e-10.
const INIT_USAGE: f32 = 1.0 / 65536.0;

/// How far a split moves donor and child apart, per coordinate, as a
/// fraction of the coordinate (Appendix J, Equation 8).
const SPLIT_EPSILON: f32 = 1e-4;

/// Train `config.k` centroids on `data` — rows of `dim` `f32` elements,
/// row-major — with e-means.
///
/// `progress` is called after every update and stops the run by
/// returning `false`, which is [`ClusterError::Cancelled`]. A run is a
/// function of `config.seed`: the same rows and configuration give the
/// same codebook.
///
/// The centroids returned are the exact means of the rows the closing
/// pass assigned to them; a centroid that pass assigned nothing keeps
/// the position the moving average left it at.
///
/// ```
/// use veks_cluster::{EmeansConfig, Recipe, emeans};
///
/// // 300 points around each of two well-separated centres, in 3-d
/// let rows: Vec<f32> = (0..600)
///     .flat_map(|i| [(i % 2) as f32 * 50.0, (i % 7) as f32 * 0.01, (i % 5) as f32 * 0.01])
///     .collect();
/// let config = EmeansConfig::new(2);
/// let mut steps = 0;
/// let found = emeans(&rows, 3, &config, &mut |p| {
///     steps = p.step;
///     true // keep going
/// })
/// .unwrap();
/// assert_eq!(found.counts, [300, 300]);
/// assert_eq!(found.passes.len(), 5); // the default budget
/// assert_eq!(steps, Recipe::resolve(600, 3, &config).unwrap().total_steps);
/// ```
pub fn emeans(
    data: &[f32],
    dim: usize,
    config: &EmeansConfig,
    progress: &mut dyn FnMut(Progress) -> bool,
) -> Result<Clustering, ClusterError> {
    let k = config.k;
    let n = checked_rows(data, dim, k)?;
    let recipe = Recipe::resolve(n, dim, config)?;
    let started = Instant::now();

    let mut centroids = initial_centroids(data, dim, k, config.seed);
    let mut usage = vec![INIT_USAGE; k];
    // Donor draws come from their own stream, so a change in how rows
    // are ordered does not move them.
    let mut split_rng = Xoshiro256PlusPlus::seed_from_u64(config.seed ^ 0x5eed_5911_7d0a_0e55);

    let mut labels = vec![UNASSIGNED; n];
    let mut order: Vec<usize> = (0..n).collect();
    let mut batch_sums = vec![0.0f64; k * dim];
    let mut batch_counts = vec![0u64; k];
    let mut touched: Vec<usize> = Vec::with_capacity(k);
    let mut closing_sums = vec![0.0f64; k * dim];
    let mut pass_counts = vec![0u64; k];
    let mut passes = Vec::with_capacity(recipe.pass_rows.len());
    let mut step = 0usize;

    for (pass, &rows) in recipe.pass_rows.iter().enumerate() {
        let closing = pass + 1 == recipe.pass_rows.len();
        // Every pass reads its own seeded order, from the identity: the
        // order of pass 3 does not depend on having run passes 0 to 2.
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        order.shuffle(&mut Xoshiro256PlusPlus::seed_from_u64(pass_seed(config.seed, pass)));
        pass_counts.fill(0);
        let mut pass_objective = 0.0f64;
        let mut splits = 0usize;

        for batch in order[..rows].chunks(recipe.batch_size) {
            // Assign the whole batch against one snapshot of the centroids.
            let assigned = nearest(data, dim, batch, &centroids);
            for (&row, &(label, distance)) in batch.iter().zip(&assigned) {
                let j = label as usize;
                if batch_counts[j] == 0 {
                    touched.push(j);
                }
                batch_counts[j] += 1;
                let sums = &mut batch_sums[j * dim..(j + 1) * dim];
                for (s, &x) in sums.iter_mut().zip(&data[row * dim..(row + 1) * dim]) {
                    *s += x as f64;
                }
                pass_objective += distance as f64;
                if closing {
                    labels[row] = label;
                }
            }
            for &j in &touched {
                pass_counts[j] += batch_counts[j];
                if closing {
                    let (from, into) = (&batch_sums[j * dim..(j + 1) * dim], &mut closing_sums[j * dim..(j + 1) * dim]);
                    for (c, &s) in into.iter_mut().zip(from) {
                        *c += s;
                    }
                }
            }

            apply_ema(&mut centroids, &mut usage, dim, &batch_sums, &batch_counts, &touched, recipe.alpha(step));
            if recipe.unused_threshold > 0.0 && (step + 1).is_multiple_of(CHECK_UNUSED_EVERY) {
                splits += revive(&mut centroids, &mut usage, dim, recipe.unused_threshold, &mut split_rng);
            }

            for &j in &touched {
                batch_counts[j] = 0;
                batch_sums[j * dim..(j + 1) * dim].fill(0.0);
            }
            touched.clear();
            step += 1;
            if !progress(Progress { step, total_steps: recipe.total_steps, pass, passes: recipe.pass_rows.len() }) {
                return Err(ClusterError::Cancelled);
            }
        }

        passes.push(PassStat {
            rows,
            objective: pass_objective,
            seconds: started.elapsed().as_secs_f64(),
            imbalance: imbalance(&pass_counts, rows),
            splits,
        });
    }

    // Close on the exact means of the last pass's assignments (line 12).
    for j in 0..k {
        if pass_counts[j] > 0 {
            let count = pass_counts[j] as f64;
            for (c, &s) in centroids[j * dim..(j + 1) * dim].iter_mut().zip(&closing_sums[j * dim..(j + 1) * dim]) {
                *c = (s / count) as f32;
            }
        }
    }
    Ok(Clustering { dim, k, centroids, labels, counts: pass_counts, passes })
}

/// The seed of one pass's row order.
fn pass_seed(seed: u64, pass: usize) -> u64 {
    seed.wrapping_mul(1_000_003).wrapping_add(pass as u64)
}

/// Apply one batch's sums and counts to the masses and positions with
/// step `alpha`. `touched` names the clusters the batch assigned to.
/// Every mass decays; a touched cluster then takes its share of the
/// batch. A step of 1 replaces a touched cluster outright and leaves
/// the others' masses alone.
fn apply_ema(
    centroids: &mut [f32],
    usage: &mut [f32],
    dim: usize,
    sums: &[f64],
    counts: &[u64],
    touched: &[usize],
    alpha: f64,
) {
    let replace = alpha == 1.0;
    if !replace {
        let decay = (1.0 - alpha) as f32;
        for u in usage.iter_mut() {
            *u *= decay;
        }
    }
    for &j in touched {
        let count = counts[j] as f64;
        let retained = if replace { 0.0 } else { usage[j] as f64 };
        let mass = retained + alpha * count;
        let weight = alpha * count / mass;
        let position = &mut centroids[j * dim..(j + 1) * dim];
        for (c, &s) in position.iter_mut().zip(&sums[j * dim..(j + 1) * dim]) {
            let mean = s / count;
            *c = if weight == 1.0 { mean as f32 } else { (*c as f64 + weight * (mean - *c as f64)) as f32 };
        }
        usage[j] = mass as f32;
    }
}

/// Revive every cluster whose mass is below `threshold` times the mean
/// mass, as far as there are donors: each takes half the mass of a
/// donor drawn without replacement in proportion to mass, and the two
/// are placed a hair apart around the donor's position. Returns the
/// number of clusters revived.
fn revive(centroids: &mut [f32], usage: &mut [f32], dim: usize, threshold: f32, rng: &mut Xoshiro256PlusPlus) -> usize {
    let k = usage.len();
    let floor = usage.iter().sum::<f32>() * threshold / k as f32;
    let unused: Vec<usize> = (0..k).filter(|&j| usage[j] < floor).collect();
    // One uniform per cluster, donor or not, so a draw's position in the
    // stream does not depend on which clusters happen to be donors.
    let mut donors: Vec<(f64, usize)> = Vec::new();
    for j in 0..k {
        let uniform = rng.random::<f64>().max(f64::MIN_POSITIVE);
        if usage[j] >= floor && usage[j] > 0.0 {
            // Gumbel top-k: the largest keys are a sample without
            // replacement in proportion to mass.
            donors.push(((usage[j] as f64).ln() - (-uniform.ln()).ln(), j));
        }
    }
    let splits = unused.len().min(donors.len());
    if splits == 0 {
        return 0;
    }
    donors.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (&(_, donor), &child) in donors.iter().zip(&unused).take(splits) {
        let position: Vec<f32> = centroids[donor * dim..(donor + 1) * dim].to_vec();
        let mut collapsed = true;
        for d in 0..dim {
            let offset = if d % 2 == 0 { SPLIT_EPSILON } else { -SPLIT_EPSILON };
            let (toward, away) = (position[d] * (1.0 - offset), position[d] * (1.0 + offset));
            collapsed &= toward == away;
            centroids[donor * dim + d] = toward;
            centroids[child * dim + d] = away;
        }
        if collapsed {
            // A donor at the origin splits to itself; step the child one
            // float along the first coordinate so the two can part.
            let first = &mut centroids[child * dim];
            let up = first.next_up();
            *first = if up.is_finite() { up } else { first.next_down() };
        }
        let half = usage[donor] / 2.0;
        usage[donor] = half;
        usage[child] = half;
    }
    splits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_update_is_the_moving_average_of_mass_and_position() {
        // two clusters in 1-d; the batch gives cluster 0 four rows of mean 2
        let mut centroids = vec![1.0f32, 10.0];
        let mut usage = vec![8.0f32, 6.0];
        apply_ema(&mut centroids, &mut usage, 1, &[8.0, 0.0], &[4, 0], &[0], 0.25);
        // N0 = 0.75*8 + 0.25*4 = 7; c0 = 1 + (0.25*4/7)(2 − 1)
        assert_eq!(usage, [7.0, 4.5], "every mass decays; the untouched one only decays");
        assert!((centroids[0] - (1.0 + 1.0 / 7.0)).abs() < 1e-6);
        assert_eq!(centroids[1], 10.0, "an empty cluster keeps its position");
    }

    #[test]
    fn a_step_of_one_replaces_touched_clusters_and_spares_the_rest() {
        let mut centroids = vec![1.0f32, 10.0];
        let mut usage = vec![8.0f32, 6.0];
        apply_ema(&mut centroids, &mut usage, 1, &[8.0, 0.0], &[4, 0], &[0], 1.0);
        assert_eq!((centroids[0], usage[0]), (2.0, 4.0), "position is the batch mean, mass the batch count");
        assert_eq!((centroids[1], usage[1]), (10.0, 6.0));
    }

    #[test]
    fn revival_splits_donors_and_halves_their_mass() {
        // clusters 1 and 3 are far under a tenth of the mean mass
        let mut centroids = vec![1.0f32, 2.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0];
        let mut usage = vec![40.0f32, 0.001, 60.0, 0.002];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        assert_eq!(revive(&mut centroids, &mut usage, 2, 0.1, &mut rng), 2);
        assert_eq!(usage.iter().sum::<f32>(), 100.0, "mass moves, none is made: the two starved masses are dropped");
        let mut masses = usage.clone();
        masses.sort_by(f32::total_cmp);
        assert_eq!(masses, [20.0, 20.0, 30.0, 30.0]);
        // each donor and its child straddle the donor's old position
        for (donor, was) in [(0usize, [1.0f32, 2.0]), (2, [5.0, 6.0])] {
            let child = (0..4).find(|&j| j % 2 == 1 && usage[j] == usage[donor]).unwrap();
            for d in 0..2 {
                let (a, b) = (centroids[donor * 2 + d], centroids[child * 2 + d]);
                assert!(a != b && ((a + b) / 2.0 - was[d]).abs() < 1e-5, "{a} {b} around {}", was[d]);
            }
        }
        assert_eq!(revive(&mut centroids, &mut usage, 2, 0.1, &mut rng), 0, "nothing is starved now");
    }

    #[test]
    fn a_donor_at_the_origin_still_parts_from_its_child() {
        let mut centroids = vec![0.0f32, 0.0, 9.0, 9.0];
        let mut usage = vec![50.0f32, 0.0];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        assert_eq!(revive(&mut centroids, &mut usage, 2, 0.1, &mut rng), 1);
        assert_eq!(&centroids[..2], [0.0, 0.0]);
        assert!(centroids[2] > 0.0 && centroids[2] < 1e-30 && centroids[3] == 0.0, "{:?}", &centroids[2..]);
    }

    #[test]
    fn revival_needs_a_donor() {
        let mut centroids = vec![1.0f32, 2.0];
        let mut usage = vec![0.0f32, 0.0];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        assert_eq!(revive(&mut centroids, &mut usage, 1, 0.1, &mut rng), 0);
        assert_eq!(centroids, [1.0, 2.0]);
    }
}
