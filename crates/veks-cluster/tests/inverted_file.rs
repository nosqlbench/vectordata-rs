// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The inverted file against brute force: scanning every list is the
//! exact answer, scanning fewer is a subset of the work and never a
//! better recall than scanning more.

#![allow(clippy::chunks_exact_to_as_chunks, reason = "rows are read as slices of a dimension, as the library takes them")]

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use veks_cluster::{EmeansConfig, InvertedFile, emeans, recall_at_probes};

const DIM: usize = 12;

/// `n` rows of `DIM` elements around 20 loose centres.
fn rows(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let centres: Vec<f32> = (0..20 * DIM).map(|_| rng.random::<f32>() * 10.0).collect();
    (0..n * DIM).map(|i| centres[(i / DIM % 20) * DIM + i % DIM] + rng.random::<f32>() * 3.0).collect()
}

/// The `k` rows nearest each query by brute force, nearest first, ties
/// to the lower row: the ground truth a dataset would carry.
fn brute_force(base: &[f32], queries: &[f32], k: usize) -> Vec<u32> {
    let mut truth = Vec::new();
    for query in queries.chunks_exact(DIM) {
        let mut all: Vec<(f32, u32)> = base
            .chunks_exact(DIM)
            .enumerate()
            .map(|(row, v)| (query.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum(), row as u32))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        truth.extend(all[..k].iter().map(|&(_, row)| row));
    }
    truth
}

fn index(base: &[f32], clusters: usize) -> InvertedFile {
    let found = emeans(base, DIM, &EmeansConfig { epochs: 2.0, ..EmeansConfig::new(clusters) }, &mut |_| true).unwrap();
    InvertedFile::build(base, DIM, &found.centroids)
}

#[test]
fn the_lists_hold_every_row_once_under_its_nearest_centroid() {
    let base = rows(2000, 1);
    let index = index(&base, 32);
    assert_eq!(index.lists().len(), 32);
    let mut filed: Vec<u32> = index.lists().iter().flatten().copied().collect();
    filed.sort_unstable();
    assert_eq!(filed, (0..2000).collect::<Vec<u32>>());
    assert!(index.lists().iter().all(|list| list.windows(2).all(|w| w[0] < w[1])), "a list is in row order");
    assert!(index.objective() > 0.0 && index.imbalance() >= 1.0);

    // a reporting build is the same file, and can be stopped
    let centroids: Vec<f32> = base[..32 * DIM].to_vec();
    let mut reports = Vec::new();
    let reported = InvertedFile::build_reporting(&base, DIM, &centroids, &mut |filed| {
        reports.push(filed);
        true
    });
    assert_eq!(reported, Some(InvertedFile::build(&base, DIM, &centroids)));
    assert_eq!(reports, [2000]);
    assert_eq!(InvertedFile::build_reporting(&base, DIM, &centroids, &mut |_| false), None);
}

#[test]
fn scanning_every_list_is_the_exact_answer() {
    let (base, queries) = (rows(2000, 1), rows(50, 2));
    let index = index(&base, 32);
    let truth = brute_force(&base, &queries, 10);
    for (q, query) in queries.chunks_exact(DIM).enumerate() {
        let hits = index.search(&base, query, 10, 32);
        assert_eq!(hits.iter().map(|h| h.row).collect::<Vec<_>>(), &truth[q * 10..(q + 1) * 10], "query {q}");
        assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance), "nearest first");
    }
    let measured = recall_at_probes(&index, &base, &queries, &truth, 10, 10, &[32], &mut |_| true).unwrap();
    assert_eq!((measured[0].probes, measured[0].recall, measured[0].scanned), (32, 1.0, 1.0));
}

#[test]
fn more_probes_scan_more_and_never_recall_less() {
    let (base, queries) = (rows(4000, 3), rows(200, 4));
    let index = index(&base, 64);
    let truth = brute_force(&base, &queries, 20);
    // unordered, repeated and out-of-range counts come back ascending, once, capped
    let measured = recall_at_probes(&index, &base, &queries, &truth, 20, 10, &[16, 1, 4, 4, 1000, 0], &mut |_| true).unwrap();
    assert_eq!(measured.iter().map(|m| m.probes).collect::<Vec<_>>(), [1, 4, 16, 64]);
    for pair in measured.windows(2) {
        assert!(pair[1].recall >= pair[0].recall && pair[1].scanned > pair[0].scanned, "{pair:?}");
    }
    assert!(measured[0].recall > 0.2 && measured[0].recall < 1.0, "one probe is a partial answer: {measured:?}");
    assert!(measured[0].scanned < 0.1, "one list of 64 is a small part of the data: {}", measured[0].scanned);
    assert_eq!((measured[3].recall, measured[3].scanned), (1.0, 1.0));

    // a probe count is one search: the cumulative pass agrees with searching afresh
    for (i, &probes) in [1usize, 4, 16].iter().enumerate() {
        let mut hits = 0usize;
        for (q, query) in queries.chunks_exact(DIM).enumerate() {
            let found = index.search(&base, query, 10, probes);
            hits += found.iter().filter(|h| truth[q * 20..q * 20 + 10].contains(&h.row)).count();
        }
        assert_eq!(measured[i].recall, hits as f64 / 2000.0, "{probes} probes");
    }
}

#[test]
fn progress_counts_queries_and_can_stop_the_measurement() {
    let (base, queries) = (rows(1000, 5), rows(150, 6));
    let index = index(&base, 16);
    let truth = brute_force(&base, &queries, 5);
    let mut seen = Vec::new();
    recall_at_probes(&index, &base, &queries, &truth, 5, 5, &[2], &mut |done| {
        seen.push(done);
        true
    })
    .unwrap();
    assert_eq!(seen, [64, 128, 150]);
    assert_eq!(recall_at_probes(&index, &base, &queries, &truth, 5, 5, &[2], &mut |_| false), None);
}
