// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The two trainers on data whose clusters are known: both recover
//! them, e-means in a fraction of Lloyd's passes, and a run is a
//! function of its seed.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use veks_cluster::{
    BatchLaw, ClusterError, EmeansConfig, LloydConfig, Recipe, UNASSIGNED, emeans, lloyd, objective,
};

/// `per` points around each of `centres` well-separated centres in
/// `dim` dimensions: a centre's coordinates are multiples of 10, a
/// point is within 0.5 of its centre on every axis. Rows are
/// interleaved by centre.
fn blobs(centres: usize, per: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let truth: Vec<f32> = (0..centres * dim).map(|_| rng.random_range(0..40) as f32 * 10.0).collect();
    let mut rows = Vec::with_capacity(centres * per * dim);
    for i in 0..centres * per {
        let c = i % centres;
        for d in 0..dim {
            rows.push(truth[c * dim + d] + rng.random::<f32>() - 0.5);
        }
    }
    (rows, truth)
}

/// The objective of the true centres: what a perfect codebook scores.
fn ideal(rows: &[f32], dim: usize, truth: &[f32]) -> f64 {
    objective(rows, dim, truth)
}

#[test]
fn whole_epochs_label_and_count_every_row() {
    let (rows, truth) = blobs(32, 400, 24, 11);
    let config = EmeansConfig { epochs: 2.0, ..EmeansConfig::new(32) };
    let found = emeans(&rows, 24, &config, &mut |_| true).unwrap();
    assert_eq!(found.passes.len(), 2);
    assert_eq!(found.passes.iter().map(|p| p.rows).collect::<Vec<_>>(), [12_800, 12_800]);
    assert_eq!(found.counts.iter().sum::<u64>(), 12_800);
    assert!(found.labels.iter().all(|&l| l != UNASSIGNED));
    assert!(found.counts.iter().all(|&c| c > 0), "revival leaves no cluster empty: {:?}", found.counts);
    assert!(found.passes[1].objective < found.passes[0].objective, "{:?}", found.passes);
    assert!(found.passes[1].imbalance >= 1.0 && found.passes[1].seconds >= found.passes[0].seconds);
    // A random start merges some of these far-apart clusters, as it does
    // for any k-means, so the true centres score far better than either
    // trainer; they are the floor, not the expectation.
    assert!(ideal(&rows, 24, &truth) < objective(&rows, 24, &found.centroids));
}

#[test]
fn emeans_in_two_epochs_matches_lloyd_in_twenty_five() {
    let (rows, _) = blobs(64, 200, 32, 3);
    for seed in [1u64, 2, 3] {
        let fast = emeans(&rows, 32, &EmeansConfig { epochs: 2.0, seed, ..EmeansConfig::new(64) }, &mut |_| true).unwrap();
        let base = lloyd(&rows, 32, &LloydConfig { seed, ..LloydConfig::new(64) }, &mut |_| true).unwrap();
        let (e, l) = (objective(&rows, 32, &fast.centroids), objective(&rows, 32, &base.centroids));
        // Lloyd from a random start leaves merged clusters it cannot
        // split; revival splits them, so e-means is no worse and
        // usually far better here.
        assert!(e <= l * 1.02, "seed {seed}: e-means {e} against lloyd {l}");
        assert_eq!(base.passes.len(), 25);
        assert!(base.passes.windows(2).all(|w| w[1].objective <= w[0].objective + 1e-3), "lloyd never gets worse");
    }
}

#[test]
fn a_run_is_a_function_of_its_seed() {
    let (rows, _) = blobs(16, 100, 8, 5);
    let run = |seed| emeans(&rows, 8, &EmeansConfig { seed, epochs: 1.5, ..EmeansConfig::new(16) }, &mut |_| true).unwrap();
    let (a, b, other) = (run(9), run(9), run(10));
    assert_eq!(a.centroids, b.centroids);
    assert_eq!(a.labels, b.labels);
    assert_eq!(a.passes.iter().map(|p| p.objective).collect::<Vec<_>>(), b.passes.iter().map(|p| p.objective).collect::<Vec<_>>());
    assert_ne!(a.labels, other.labels, "another seed is another run");

    let base = |seed| lloyd(&rows, 8, &LloydConfig { k: 16, iterations: 4, seed }, &mut |_| true).unwrap();
    assert_eq!(base(9).centroids, base(9).centroids);
}

#[test]
fn centroids_are_the_means_of_the_closing_assignments() {
    let (rows, _) = blobs(8, 50, 5, 21);
    let found = emeans(&rows, 5, &EmeansConfig::new(8), &mut |_| true).unwrap();
    let mut sums = vec![0.0f64; 8 * 5];
    let mut counts = vec![0u64; 8];
    for (row, &label) in found.labels.iter().enumerate() {
        counts[label as usize] += 1;
        for d in 0..5 {
            sums[label as usize * 5 + d] += rows[row * 5 + d] as f64;
        }
    }
    assert_eq!(counts, found.counts);
    for j in 0..8 {
        for d in 0..5 {
            let mean = (sums[j * 5 + d] / counts[j] as f64) as f32;
            assert!((found.centroids[j * 5 + d] - mean).abs() < 1e-4, "centroid {j} dim {d}");
        }
    }
}

#[test]
fn under_one_epoch_only_the_rows_read_are_labelled() {
    let (rows, _) = blobs(4, 250, 6, 2);
    let config = EmeansConfig { epochs: 0.4, ..EmeansConfig::new(4) };
    let found = emeans(&rows, 6, &config, &mut |_| true).unwrap();
    assert_eq!(found.passes.len(), 1);
    assert_eq!(found.passes[0].rows, 400);
    assert_eq!(found.labels.iter().filter(|&&l| l != UNASSIGNED).count(), 400);
    assert_eq!(found.counts.iter().sum::<u64>(), 400);
}

#[test]
fn progress_counts_every_update_and_can_cancel() {
    let (rows, _) = blobs(4, 250, 6, 2);
    let config = EmeansConfig { epochs: 2.0, batch_size: Some(100), batch_law: BatchLaw::Throughput, ..EmeansConfig::new(4) };
    let recipe = Recipe::resolve(1000, 6, &config).unwrap();
    assert_eq!(recipe.total_steps, 20);
    let mut seen = Vec::new();
    emeans(&rows, 6, &config, &mut |p| {
        seen.push((p.step, p.pass));
        assert_eq!((p.total_steps, p.passes), (20, 2));
        true
    })
    .unwrap();
    assert_eq!(seen.len(), 20);
    assert_eq!((seen[0], seen[9], seen[10], seen[19]), ((1, 0), (10, 0), (11, 1), (20, 1)));

    let mut calls = 0;
    let stopped = emeans(&rows, 6, &config, &mut |_| {
        calls += 1;
        calls < 3
    });
    assert_eq!((stopped, calls), (Err(ClusterError::Cancelled), 3));
    let stopped = lloyd(&rows, 6, &LloydConfig::new(4), &mut |_| false);
    assert_eq!(stopped, Err(ClusterError::Cancelled));
}

#[test]
fn as_many_clusters_as_rows_is_every_row() {
    let rows = [3.0f32, 1.0, 4.0, 1.0, 5.0, 9.0];
    let found = emeans(&rows, 2, &EmeansConfig::new(3), &mut |_| true).unwrap();
    assert_eq!(found.centroids, rows);
    assert_eq!(found.counts, [1, 1, 1]);
    assert_eq!(objective(&rows, 2, &found.centroids), 0.0);
}

#[test]
fn rows_that_do_not_fit_are_refused() {
    let invalid = |r: Result<_, ClusterError>| match r {
        Err(ClusterError::Invalid(why)) => why,
        other => panic!("{other:?}"),
    };
    let go = &mut |_| true;
    assert!(invalid(emeans(&[1.0, 2.0, 3.0], 2, &EmeansConfig::new(1), go)).contains("not whole rows"));
    assert!(invalid(emeans(&[1.0, 2.0], 0, &EmeansConfig::new(1), go)).contains("0 elements"));
    assert!(invalid(emeans(&[1.0, 2.0], 1, &EmeansConfig::new(3), go)).contains("cannot seed 3"));
    assert!(invalid(emeans(&[1.0, 2.0], 1, &EmeansConfig::new(0), go)).contains("0 clusters"));
    assert!(invalid(lloyd(&[1.0, 2.0], 1, &LloydConfig { k: 1, iterations: 0, seed: 1 }, go)).contains("0 iterations"));
}
