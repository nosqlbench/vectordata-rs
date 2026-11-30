// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `TestDataViewExt::verify`: a profile's facets belong together
//! (`docs/design/srd-loose-files-overlays-integrity.md` §5.1, V1–V7).

use std::io::Write;
use std::path::Path;

use vectordata::verify::{Check, NoProgress, VerifyOptions};
use vectordata::{Error, TestDataGroup};

fn rows<T: Copy>(path: &Path, dim: i32, rows: &[Vec<T>], bytes: fn(T) -> Vec<u8>) {
    let mut f = std::fs::File::create(path).unwrap();
    for r in rows {
        let d = if dim < 0 { r.len() as i32 } else { dim };
        f.write_all(&d.to_le_bytes()).unwrap();
        for &v in r {
            f.write_all(&bytes(v)).unwrap();
        }
    }
}
fn f32s(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn i32s(v: i32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn u64s(v: u64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

/// A dataset of a 10-vector dim-4 base and 3 queries, with
/// `extra` lines under its default profile.
fn dataset(dir: &Path, extra: &str) -> TestDataGroup {
    let base: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32; 4]).collect();
    rows(&dir.join("base.fvecs"), 4, &base, f32s);
    rows(&dir.join("query.fvecs"), 4, &base[..3], f32s);
    std::fs::write(
        dir.join("dataset.yaml"),
        format!("name: v\nprofiles:\n  default:\n    base_vectors: base.fvecs\n    query_vectors: query.fvecs\n{extra}"),
    )
    .unwrap();
    TestDataGroup::load(dir.to_str().unwrap()).unwrap()
}

fn failures(group: &TestDataGroup) -> Vec<(Check, String)> {
    let view = group.profile("default").unwrap();
    match view.verify(&mut NoProgress) {
        Ok(_) => Vec::new(),
        Err(Error::Verification { failures }) => failures.into_iter().map(|f| (f.check, f.to_string())).collect(),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn a_consistent_profile_passes_every_check() {
    let dir = tempfile::tempdir().unwrap();
    rows(&dir.path().join("gt.ivecs"), 2, &[vec![0, 1], vec![1, 2], vec![2, 9]], i32s);
    rows(&dir.path().join("d.fvecs"), 2, &[vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]], f32s);
    let group = dataset(dir.path(), "    neighbor_indices: gt.ivecs\n    neighbor_distances: d.fvecs\n    base_count: 10\n");
    let report = group.profile("default").unwrap().verify(&mut NoProgress).unwrap();
    for check in [Check::V1Opens, Check::V2QueryDimension, Check::V3TruthRows, Check::V4TruthWidth, Check::V5TruthIndices, Check::V6Distances] {
        assert!(report.checked.contains(&check), "{check:?} ran: {:?}", report.checked);
    }
}

/// **V5: an index past the base is reported at its row and position** —
/// the one check that shows the truth was not computed against this
/// base.
#[test]
fn an_index_past_the_base_is_reported_at_its_row_and_position() {
    let dir = tempfile::tempdir().unwrap();
    rows(&dir.path().join("gt.ivecs"), 2, &[vec![0, 1], vec![1, 10], vec![2, 3]], i32s);
    let group = dataset(dir.path(), "    neighbor_indices: gt.ivecs\n");
    let found = failures(&group);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, Check::V5TruthIndices);
    assert!(
        found[0].1.contains("row 1 position 1 holds 10, which names no base vector of 10"),
        "{found:?}"
    );
}

/// **V5 holds every truth to one row definition.** `-1` pads the tail
/// of a short row in the unfiltered truth as in the filtered ones — a
/// base smaller than the depth asked for has rows that short — and in
/// none of them may a neighbor follow the padding, the sentinel be
/// anything but `-1`, or a neighbor be named twice.
#[test]
fn every_truth_is_held_to_one_row_definition() {
    for facet in ["neighbor_indices", "prefiltered_neighbor_indices", "postfiltered_neighbor_indices"] {
        let dir = tempfile::tempdir().unwrap();
        rows(&dir.path().join("gt.ivecs"), 3, &[vec![0, 4, -1], vec![1, 2, 3], vec![-1, -1, -1]], i32s);
        let group = dataset(dir.path(), &format!("    {facet}: gt.ivecs\n"));
        assert!(failures(&group).is_empty(), "{facet}: a padded tail is well formed: {:?}", failures(&group));

        for (bad, says) in [
            (vec![0, -1, 4], "row 1 position 2 holds 4 after the sentinel at position 1"),
            (vec![0, -2, -1], "row 1 position 1 holds -2; the only sentinel is -1"),
            (vec![3, 5, 3], "row 1 position 2 names base vector 3, which position 0 already names"),
            (vec![3, 10, -1], "row 1 position 1 holds 10, which names no base vector of 10"),
        ] {
            rows(&dir.path().join("gt.ivecs"), 3, &[vec![0, 4, -1], bad, vec![2, 3, 1]], i32s);
            let found = failures(&dataset(dir.path(), &format!("    {facet}: gt.ivecs\n")));
            assert_eq!(found.len(), 1, "{facet}: {found:?}");
            assert_eq!(found[0].0, Check::V5TruthIndices);
            assert!(found[0].1.contains(says), "{facet}: {found:?}");
        }
    }
}

/// **V6: distances pad where their indices do.** A padded slot's
/// distance is `+∞`, and a neighbor's is not.
#[test]
fn distances_pad_exactly_where_indices_do() {
    let dir = tempfile::tempdir().unwrap();
    let inf = f32::INFINITY;
    rows(&dir.path().join("gt.ivecs"), 3, &[vec![0, 4, -1], vec![1, 2, 3], vec![-1, -1, -1]], i32s);
    let truth = "    prefiltered_neighbor_indices: gt.ivecs\n    prefiltered_neighbor_distances: d.fvecs\n";

    rows(&dir.path().join("d.fvecs"), 3, &[vec![0.5, 0.9, inf], vec![0.1, 0.2, 0.3], vec![inf, inf, inf]], f32s);
    assert!(failures(&dataset(dir.path(), truth)).is_empty());

    rows(&dir.path().join("d.fvecs"), 3, &[vec![0.5, 0.9, 1.5], vec![0.1, 0.2, 0.3], vec![inf, inf, inf]], f32s);
    let found = failures(&dataset(dir.path(), truth));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, Check::V6Distances);
    assert!(found[0].1.contains("prefiltered_neighbor_distances") && found[0].1.contains("row 0 position 2 holds 1.5 where the indices hold padding"), "{found:?}");

    rows(&dir.path().join("d.fvecs"), 3, &[vec![0.5, 0.9, inf], vec![0.1, inf, 0.3], vec![inf, inf, inf]], f32s);
    let found = failures(&dataset(dir.path(), truth));
    assert!(found[0].1.contains("row 1 position 1 holds +infinity where the indices name a neighbor"), "{found:?}");
}

/// **V3 and V6: rows that do not match**, equal and not merely enough.
#[test]
fn truth_rows_must_equal_the_queries_and_distances_the_truth() {
    let dir = tempfile::tempdir().unwrap();
    rows(&dir.path().join("gt.ivecs"), 2, &[vec![0, 1], vec![1, 2], vec![2, 3], vec![3, 4]], i32s);
    rows(&dir.path().join("d.fvecs"), 2, &[vec![0.0, 1.0], vec![0.0, 1.0]], f32s);
    let group = dataset(dir.path(), "    neighbor_indices: gt.ivecs\n    neighbor_distances: d.fvecs\n");
    let found = failures(&group);
    assert!(found.iter().any(|(c, m)| *c == Check::V3TruthRows && m.contains("holds 4 rows for 3 queries")), "{found:?}");
    assert!(found.iter().any(|(c, m)| *c == Check::V6Distances && m.contains("holds 2 rows for the 4 rows of neighbor_indices")), "{found:?}");

    rows(&dir.path().join("gt.ivecs"), 2, &[vec![0, 1], vec![1, 2], vec![2, 3]], i32s);
    rows(&dir.path().join("d.fvecs"), 3, &[vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]], f32s);
    let found = failures(&dataset(dir.path(), "    neighbor_indices: gt.ivecs\n    neighbor_distances: d.fvecs\n"));
    assert!(found.iter().any(|(c, m)| *c == Check::V6Distances && m.contains("3 distances per row for the 2 neighbors")), "{found:?}");
}

/// **V2: queries of another dimension** are not of this base.
#[test]
fn queries_of_another_dimension_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let group = dataset(dir.path(), "");
    rows(&dir.path().join("query.fvecs"), 3, &[vec![0.0; 3]], f32s);
    let found = failures(&group);
    assert!(found.iter().any(|(c, m)| *c == Check::V2QueryDimension && m.contains("has dimension 3; the base has 4")), "{found:?}");
}

/// **V7: a declared base count that is not the base's.**
#[test]
fn a_declared_base_count_must_be_the_bases() {
    let dir = tempfile::tempdir().unwrap();
    let found = failures(&dataset(dir.path(), "    base_count: 12\n"));
    assert!(found.iter().any(|(c, m)| *c == Check::V7DeclaredCount && m.contains("holds 10 vectors; base_count declares 12")), "{found:?}");
}

/// **V1: a facet that does not open**, and a u64 index that does not
/// fit i64, each named.
#[test]
fn a_facet_that_does_not_open_or_read_is_named() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("gt.ivecs"), [1u8, 0, 0, 0, 7]).unwrap();
    let found = failures(&dataset(dir.path(), "    neighbor_indices: gt.ivecs\n"));
    assert!(found.iter().any(|(c, m)| *c == Check::V1Opens && m.contains("neighbor_indices") && m.contains("does not open")), "{found:?}");

    rows(&dir.path().join("gt.u64vecs"), 1, &[vec![0u64], vec![u64::MAX], vec![1]], u64s);
    let found = failures(&dataset(dir.path(), "    neighbor_indices: gt.u64vecs\n"));
    assert!(found.iter().any(|(c, m)| *c == Check::V5TruthIndices && m.contains("does not fit in i64")), "{found:?}");
}

/// **A dataset still being built skips facets not yet written**, when
/// asked; by default an absent facet fails V1.
#[test]
fn an_absent_facet_is_skipped_only_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let group = dataset(dir.path(), "    neighbor_indices: not_yet.ivecs\n");
    assert!(failures(&group).iter().any(|(c, _)| *c == Check::V1Opens));
    let view = group.profile("default").unwrap();
    let report = view.verify_report(&VerifyOptions { skip_absent: true, ..Default::default() }, &mut NoProgress);
    assert!(report.passed(), "{:?}", report.failures);
}

/// **The index scan reports its progress**, from 0 to every row.
#[test]
fn the_index_scan_reports_progress() {
    let dir = tempfile::tempdir().unwrap();
    rows(&dir.path().join("gt.ivecs"), 2, &[vec![0, 1], vec![1, 2], vec![2, 3]], i32s);
    let group = dataset(dir.path(), "    neighbor_indices: gt.ivecs\n");
    let mut seen = Vec::new();
    let mut sink = |label: &str, done: u64, total: u64| seen.push(format!("{label}: {done}/{total}"));
    group.profile("default").unwrap().verify(&mut sink).unwrap();
    assert_eq!(seen.first().map(String::as_str), Some("scanning neighbor_indices: 0/3"), "{seen:?}");
    assert_eq!(seen.last().map(String::as_str), Some("scanning neighbor_indices: 3/3"), "{seen:?}");
}

/// **A selection verifies every profile it selected**, each failure
/// named by its profile.
#[test]
fn a_selection_verifies_each_selected_profile() {
    let dir = tempfile::tempdir().unwrap();
    rows(&dir.path().join("gt.ivecs"), 1, &[vec![0], vec![1], vec![99]], i32s);
    dataset(dir.path(), "    neighbor_indices: gt.ivecs\n");
    let catalog = vectordata::catalog::Catalog::of(&vectordata::catalog::CatalogSources::new());
    let selection = catalog.open_spec(&format!("{}:default", dir.path().display())).unwrap();
    match selection.verify(&mut NoProgress) {
        Err(Error::Verification { failures }) => assert_eq!(failures[0].facet, "default:neighbor_indices"),
        other => panic!("{other:?}"),
    }
}

// ── V10: the filtered truths against the admitted rows ─────────────

/// A consistent predicated profile: 3 queries over 10 base vectors,
/// depth 3. Query 0's predicate admits five rows, query 1's two, query
/// 2's none.
const G: [[i32; 3]; 3] = [[7, 1, 4], [2, 6, 9], [0, 3, 5]];
const R: [&[i32]; 3] = [&[1, 3, 4, 7, 8], &[6, 9], &[]];
const F: [[i32; 3]; 3] = [[7, 1, 4], [6, 9, -1], [-1, -1, -1]];
const E: [[i32; 3]; 3] = [[7, 1, 4], [6, 9, -1], [-1, -1, -1]];

const FILTERED: &str = "    neighbor_indices: g.ivecs\n    prefiltered_neighbor_indices: f.ivecs\n    \
    postfiltered_neighbor_indices: e.ivecs\n    metadata_results: r.ivvecs\n";

fn write_filtered(dir: &Path, g: &[[i32; 3]], r: &[&[i32]], f: &[[i32; 3]], e: &[[i32; 3]]) {
    let fixed = |m: &[[i32; 3]]| m.iter().map(|row| row.to_vec()).collect::<Vec<_>>();
    rows(&dir.join("g.ivecs"), 3, &fixed(g), i32s);
    rows(&dir.join("f.ivecs"), 3, &fixed(f), i32s);
    rows(&dir.join("e.ivecs"), 3, &fixed(e), i32s);
    rows(&dir.join("r.ivvecs"), -1, &r.iter().map(|row| row.to_vec()).collect::<Vec<_>>(), i32s);
}

fn v10(found: &[(Check, String)]) -> Vec<&str> {
    found.iter().filter(|(c, _)| *c == Check::V10FilteredCoherence).map(|(_, m)| m.as_str()).collect()
}

/// **V10: a consistent predicated profile passes**, and the check ran.
#[test]
fn consistent_filtered_truths_pass() {
    let dir = tempfile::tempdir().unwrap();
    write_filtered(dir.path(), &G, &R, &F, &E);
    let group = dataset(dir.path(), FILTERED);
    let report = group.profile("default").unwrap().verify(&mut NoProgress).unwrap();
    assert!(report.checked.contains(&Check::V10FilteredCoherence), "{:?}", report.checked);
}

/// **V10: each way a filtered truth can disagree with its predicate
/// is named**, with the facet, the row and the position.
#[test]
fn each_filtered_inconsistency_is_named() {
    type Rows = [[i32; 3]; 3];
    let cases: [(&str, Rows, [&[i32]; 3], Rows, Rows, &str); 6] = [
        // A prefiltered row shorter than its predicate allows.
        ("f short", G, R, [[7, 1, -1], F[1], F[2]], E, "prefiltered_neighbor_indices"),
        // A prefiltered row longer than its predicate allows.
        ("f long", G, R, [F[0], [6, 9, 2], F[2]], E, "prefiltered_neighbor_indices"),
        // A prefiltered neighbor the predicate does not admit.
        ("f outside", G, R, [[7, 1, 5], F[1], F[2]], E, "prefiltered_neighbor_indices"),
        // A postfiltered row that kept a neighbor it should have dropped.
        ("e kept", G, R, F, [E[0], [6, 9, 2], E[2]], "postfiltered_neighbor_indices"),
        // A postfiltered row out of the unfiltered row's order.
        ("e order", G, R, F, [[1, 7, 4], E[1], E[2]], "postfiltered_neighbor_indices"),
        // A postfiltered row that dropped a neighbor it should have kept.
        ("e dropped", G, R, F, [[7, 1, -1], E[1], E[2]], "postfiltered_neighbor_indices"),
    ];
    for (name, g, r, f, e, facet) in cases {
        let dir = tempfile::tempdir().unwrap();
        write_filtered(dir.path(), &g, &r, &f, &e);
        let found = failures(&dataset(dir.path(), FILTERED));
        let hits = v10(&found);
        assert_eq!(hits.len(), 1, "{name}: {found:?}");
        assert!(hits[0].contains(facet), "{name}: {hits:?}");
    }

    let message = |f: [[i32; 3]; 3], e: [[i32; 3]; 3]| {
        let dir = tempfile::tempdir().unwrap();
        write_filtered(dir.path(), &G, &R, &f, &e);
        v10(&failures(&dataset(dir.path(), FILTERED))).join(" | ")
    };
    let m = message([[7, 1, -1], F[1], F[2]], E);
    assert!(m.contains("row 0 names 2 neighbors; its predicate admits 5 rows, so a row 3 wide names 3"), "{m}");
    let m = message([[7, 1, 5], F[1], F[2]], E);
    assert!(m.contains("row 0 position 2 names base vector 5, which the query's predicate does not admit"), "{m}");
    let m = message(F, [[7, 1, -1], E[1], E[2]]);
    assert!(m.contains("row 0 position 2 holds padding where the unfiltered row with what the predicate does not admit removed holds 4"), "{m}");
}

/// **V10: one admitted row per query.**
#[test]
fn the_admitted_rows_must_be_one_per_query() {
    let dir = tempfile::tempdir().unwrap();
    write_filtered(dir.path(), &G, &R[..2], &F, &E);
    let found = failures(&dataset(dir.path(), FILTERED));
    let hits = v10(&found);
    assert!(hits.iter().any(|m| m.contains("metadata_results") && m.contains("holds 2 rows for 3 queries")), "{found:?}");
}

/// **V10: a filtered facet over a base that does not start at zero is
/// a failure of the profile**, since its truths and its admitted rows
/// are numbered consistently only from zero. The unfiltered truth is
/// still checked.
#[test]
fn a_filtered_facet_over_a_base_window_past_zero_fails() {
    let dir = tempfile::tempdir().unwrap();
    write_filtered(dir.path(), &[[1, 0, 2]; 3], &[&[1], &[1], &[1]], &[[1, -1, -1]; 3], &[[1, -1, -1]; 3]);
    let base: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32; 4]).collect();
    rows(&dir.path().join("base.fvecs"), 4, &base, f32s);
    rows(&dir.path().join("query.fvecs"), 4, &base[..3], f32s);
    std::fs::write(
        dir.path().join("dataset.yaml"),
        format!("name: v\nprofiles:\n  default:\n    base_vectors: 'base.fvecs[4..8)'\n    query_vectors: query.fvecs\n{FILTERED}"),
    )
    .unwrap();
    let found = failures(&TestDataGroup::load(dir.path().to_str().unwrap()).unwrap());
    let hits = v10(&found);
    assert_eq!(hits.len(), 3, "each filtered facet: {found:?}");
    assert!(hits.iter().all(|m| m.contains("base vectors start at 4 of their file")), "{hits:?}");
}

/// **V10 by default checks a spread of queries for membership and
/// every query for depth; asked, it checks every query and reads every
/// admitted row.** A neighbor that is not admitted, in a row the spread
/// does not land on, and an admitted row out of order, are what the
/// exhaustive check exists for.
#[test]
fn the_exhaustive_check_reads_what_the_spread_does_not() {
    use vectordata::verify::{FILTERED_ROW_SAMPLE, FilteredRows};
    let queries = FILTERED_ROW_SAMPLE * 4;
    let dir = tempfile::tempdir().unwrap();
    let base: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32; 4]).collect();
    rows(&dir.path().join("base.fvecs"), 4, &base, f32s);
    rows(&dir.path().join("query.fvecs"), 4, &vec![vec![0.0f32; 4]; queries], f32s);
    let yaml = "name: v\nprofiles:\n  default:\n    base_vectors: base.fvecs\n    query_vectors: query.fvecs\n    \
                prefiltered_neighbor_indices: f.ivecs\n    metadata_results: r.ivvecs\n";
    std::fs::write(dir.path().join("dataset.yaml"), yaml).unwrap();
    let check = |f: &[Vec<i32>], r: &[Vec<i32>], rows_checked: FilteredRows| -> Vec<String> {
        rows(&dir.path().join("f.ivecs"), 2, f, i32s);
        rows(&dir.path().join("r.ivvecs"), -1, r, i32s);
        let group = TestDataGroup::load(dir.path().to_str().unwrap()).unwrap();
        let options = VerifyOptions { filtered_rows: rows_checked, ..Default::default() };
        group.profile("default").unwrap().verify_report(&options, &mut NoProgress)
            .failures.into_iter().filter(|f| f.check == Check::V10FilteredCoherence).map(|f| f.to_string()).collect()
    };
    let good_f = vec![vec![2, 5]; queries];
    let good_r = vec![vec![2, 5, 8]; queries];
    assert!(check(&good_f, &good_r, FilteredRows::Spread).is_empty());
    assert!(check(&good_f, &good_r, FilteredRows::Every).is_empty());

    // Row 1 is not one the spread lands on (it takes every fourth).
    let mut f = good_f.clone();
    f[1] = vec![2, 6];
    assert!(check(&f, &good_r, FilteredRows::Spread).is_empty(), "the spread does not read row 1");
    let found = check(&f, &good_r, FilteredRows::Every);
    assert!(found.iter().any(|m| m.contains("row 1 position 1 names base vector 6")), "{found:?}");
    // A row the spread does land on is caught either way.
    let mut f = good_f.clone();
    f[4] = vec![2, 6];
    assert!(check(&f, &good_r, FilteredRows::Spread).iter().any(|m| m.contains("row 4 position 1")));

    // The depth is checked for every query, whichever is asked.
    let mut f = good_f.clone();
    f[1] = vec![2, -1];
    let found = check(&f, &good_r, FilteredRows::Spread);
    assert!(found.iter().any(|m| m.contains("row 1 names 1 neighbors")), "{found:?}");

    // An admitted row out of order is read only by the exhaustive check.
    let mut r = good_r.clone();
    r[1] = vec![5, 2, 8];
    let found = check(&good_f, &r, FilteredRows::Every);
    assert!(found.iter().any(|m| m.contains("metadata_results") && m.contains("row 1") && m.contains("strictly ascending")), "{found:?}");
}

/// **V10 reports progress** over the queries it reads.
#[test]
fn the_filtered_check_reports_progress() {
    let dir = tempfile::tempdir().unwrap();
    write_filtered(dir.path(), &G, &R, &F, &E);
    let group = dataset(dir.path(), FILTERED);
    let mut heard: Vec<(String, u64, u64)> = Vec::new();
    let mut sink = |label: &str, done: u64, total: u64| heard.push((label.to_string(), done, total));
    group.profile("default").unwrap().verify(&mut sink).unwrap();
    let ours: Vec<&(String, u64, u64)> = heard.iter().filter(|h| h.0.contains("checking filtered truths against metadata_results")).collect();
    assert_eq!((ours.first().map(|h| h.1), ours.last().map(|h| (h.1, h.2))), (Some(0), Some((3, 3))), "{heard:?}");
}
