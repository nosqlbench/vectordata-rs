// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Ground truth read as what it means: live neighbors, live depth,
//! coverage, and the rows a predicate admits.
//!
//! `docs/design/srd-ground-truth-rows.md`.

use std::path::Path;

use vectordata::ground_truth::{AdmittedRows, GroundTruth, OrdinalSet, TruthKind, live_depth, live_prefix};
use vectordata::{Error, NoProgress, TestDataView};

/// Fixed-width rows of `T` under a dimension header each.
fn write_rows<T: Copy>(path: &Path, rows: &[Vec<T>], le: impl Fn(T) -> Vec<u8>) {
    let mut bytes = Vec::new();
    for row in rows {
        bytes.extend_from_slice(&(row.len() as i32).to_le_bytes());
        for e in row {
            bytes.extend_from_slice(&le(*e));
        }
    }
    std::fs::write(path, bytes).unwrap();
}

fn write_i32(path: &Path, rows: &[Vec<i32>]) {
    write_rows(path, rows, |e: i32| e.to_le_bytes().to_vec());
}

/// A slab whose every record is one query's packed 32-bit positions:
/// the form the dataset pipeline writes `metadata_results` in.
fn write_results_slab(path: &Path, rows: &[Vec<i32>]) {
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
    for row in rows {
        let packed: Vec<u8> = row.iter().flat_map(|e| e.to_le_bytes()).collect();
        w.add_record(&packed).unwrap();
    }
    w.finish().unwrap();
}

/// A dataset whose `default` profile is the given YAML lines.
fn profile(dir: &Path, lines: &[&str]) -> std::sync::Arc<dyn TestDataView> {
    let mut yaml = String::from("name: g\nprofiles:\n  default:\n");
    for line in lines {
        yaml.push_str(&format!("    {line}\n"));
    }
    std::fs::write(dir.join("dataset.yaml"), yaml).unwrap();
    vectordata::TestDataGroup::load(dir.to_str().unwrap()).unwrap().profile("default").unwrap()
}

/// Ten two-dimensional base vectors, so a base count can be read from
/// the base itself.
fn write_base(dir: &Path, count: usize) {
    write_rows(&dir.join("b.fvec"), &vec![vec![0.0f32, 1.0]; count], |e: f32| e.to_le_bytes().to_vec());
}

// ── the row definition ─────────────────────────────────────────────

/// **The definition of a ground-truth row**, case by case: what is a
/// neighbor, what is padding, and what is neither.
#[test]
fn the_row_definition() {
    // Well formed: full, short, and empty.
    assert_eq!(live_depth(&[3, 0, 9], 10), Ok(3));
    assert_eq!(live_depth(&[3, 0, -1, -1], 10), Ok(2));
    assert_eq!(live_depth(&[-1, -1, -1], 10), Ok(0));
    assert_eq!(live_depth(&[], 10), Ok(0));
    assert_eq!(live_depth(&[9], 10), Ok(1), "the last base vector");

    let defect = |row: &[i64], base| live_depth(row, base).unwrap_err();
    // A neighbor after the padding: the padding is only ever a tail.
    let d = defect(&[3, -1, 7, -1], 10);
    assert_eq!(d.position, 2);
    assert!(d.defect.contains("after the sentinel at position 1"), "{}", d.defect);
    // The sentinel is -1 and nothing else.
    let d = defect(&[3, -2, -1], 10);
    assert_eq!(d.position, 1);
    assert!(d.defect.contains("the only sentinel is -1"), "{}", d.defect);
    let d = defect(&[3, -1, -7], 10);
    assert_eq!(d.position, 2);
    // A neighbor must be a base vector.
    let d = defect(&[3, 10], 10);
    assert_eq!(d.position, 1);
    assert!(d.defect.contains("names no base vector of 10"), "{}", d.defect);
    // And named once.
    let d = defect(&[3, 5, 3, -1], 10);
    assert_eq!(d.position, 2);
    assert!(d.defect.contains("position 0 already names"), "{}", d.defect);
}

// ── the reader ─────────────────────────────────────────────────────

/// **One definition for all three truths.** Each reads as live
/// neighbors in rank order, with its width and its depth per row —
/// the unfiltered truth included, which pads when the base holds fewer
/// vectors than the depth asked for.
#[test]
fn every_truth_reads_as_live_neighbors() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(&dir.join("g.ivec"), &[vec![2, 0, 1, -1], vec![1, 2, 0, -1]]);
    write_i32(&dir.join("f.ivec"), &[vec![2, 1, -1, -1], vec![-1, -1, -1, -1]]);
    write_i32(&dir.join("e.ivec"), &[vec![2, 1, -1, -1], vec![-1, -1, -1, -1]]);
    let view = profile(
        dir,
        &[
            "base_count: 3",
            "neighbor_indices: g.ivec",
            "prefiltered_neighbor_indices: f.ivec",
            "postfiltered_neighbor_indices: e.ivec",
        ],
    );

    // Three base vectors and a depth of four: the unfiltered truth has
    // three neighbors per row and one slot of padding.
    let g = GroundTruth::open(&*view, TruthKind::Unfiltered).unwrap();
    assert_eq!((g.kind(), g.queries(), g.width()), (TruthKind::Unfiltered, 2, 4));
    assert_eq!(g.neighbors(0).unwrap(), [2, 0, 1]);
    assert_eq!(g.depth(1).unwrap(), 3);

    for kind in [TruthKind::Prefiltered, TruthKind::Postfiltered] {
        let t = GroundTruth::open(&*view, kind).unwrap();
        assert_eq!(t.neighbors(0).unwrap(), [2, 1], "{kind:?}");
        assert_eq!(t.depth(0).unwrap(), 2);
        assert!(t.neighbors(1).unwrap().is_empty(), "a predicate that admits nothing");
        assert_eq!(t.depth(1).unwrap(), 0);
    }

    // One buffer serves a loop.
    let mut out = vec![99; 8];
    assert_eq!(g.neighbors_into(1, &mut out).unwrap(), 3);
    assert_eq!(out, [1, 2, 0]);

    assert!(g.neighbors(2).is_err(), "past the last query");
    assert_eq!(TruthKind::ALL.map(TruthKind::is_filtered), [false, true, true]);
    assert_eq!(TruthKind::Prefiltered.distances_facet(), "prefiltered_neighbor_distances");
}

/// **The read is the entries before the first negative one, and
/// nothing else.** Whether a row meets the definition is established
/// by verification, once, where the dataset is published; the reader a
/// measurement runs through does not establish it again. So a row that
/// breaks the definition reads as its prefix here, and is reported by
/// `verify`, which is what `live_depth` is for.
#[test]
fn the_reader_relies_on_verification_and_does_not_repeat_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(&dir.join("f.ivec"), &[vec![4, 1, -1], vec![4, -1, 2], vec![4, 9, -1], vec![4, 4, -1]]);
    write_base(dir, 8);
    let view = profile(dir, &["base_vectors: b.fvec", "prefiltered_neighbor_indices: f.ivec"]);
    let truth = GroundTruth::open(&*view, TruthKind::Prefiltered).unwrap();
    assert_eq!(truth.neighbors(0).unwrap(), [4, 1]);
    // Each of these rows breaks the definition; none is re-checked.
    assert_eq!(truth.neighbors(1).unwrap(), [4]);
    assert_eq!(truth.neighbors(2).unwrap(), [4, 9]);
    assert_eq!(truth.neighbors(3).unwrap(), [4, 4]);
    assert_eq!(truth.coverage(3, &mut NoProgress).unwrap().live, 7);
    // The check that does report them is the definition's own.
    for (row, position) in [(&[4i64, -1, 2][..], 2), (&[4, 9, -1][..], 1), (&[4, 4, -1][..], 1)] {
        assert_eq!(live_prefix(row), row.iter().position(|e| *e < 0).unwrap());
        assert_eq!(live_depth(row, 8).unwrap_err().position, position);
    }
    // And verification is where a dataset's rows are held to it.
    let msg = view.verify(&mut NoProgress).unwrap_err().to_string();
    assert!(msg.contains("V5 prefiltered_neighbor_indices") && msg.contains("row 1 position 2"), "{msg}");
}

/// A truth stored unsigned cannot hold a sentinel, so every entry is a
/// neighbor.
#[test]
fn an_unsigned_truth_has_no_padding() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_rows(&dir.join("g.u8vec"), &[vec![2u8, 0, 1], vec![0, 1, 200]], |e: u8| vec![e]);
    let view = profile(dir, &["base_count: 3", "neighbor_indices: g.u8vec"]);
    let g = GroundTruth::open(&*view, TruthKind::Unfiltered).unwrap();
    assert_eq!(g.neighbors(0).unwrap(), [2, 0, 1]);
    assert_eq!(g.depth(1).unwrap(), 3);
}

/// **A filtered facet on a profile whose base does not start at zero
/// is refused when it is opened.** Its truths and its admitted rows
/// are numbered consistently only from zero; the unfiltered truth,
/// which depends on no predicate, still opens.
#[test]
fn a_filtered_facet_over_a_base_window_past_zero_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_base(dir, 10);
    write_i32(&dir.join("g.ivec"), &[vec![1, 0]]);
    write_i32(&dir.join("f.ivec"), &[vec![1, -1]]);
    write_i32(&dir.join("e.ivec"), &[vec![1, -1]]);
    write_i32(&dir.join("r.ivvec"), &[vec![1]]);
    let facets = [
        "neighbor_indices: g.ivec",
        "prefiltered_neighbor_indices: f.ivec",
        "postfiltered_neighbor_indices: e.ivec",
        "metadata_results: r.ivvec",
    ];
    let mut windowed = vec!["base_vectors: 'b.fvec[4..8)'"];
    windowed.extend(facets);
    let view = profile(dir, &windowed);

    for kind in [TruthKind::Prefiltered, TruthKind::Postfiltered] {
        match GroundTruth::open(&*view, kind) {
            Err(Error::IncoherentFacet { facet, reason }) => {
                assert_eq!(facet, kind.indices_facet());
                assert!(reason.contains("start at 4"), "{reason}");
            }
            other => panic!("expected a refusal for {kind:?}, got {other:?}"),
        }
    }
    assert!(matches!(AdmittedRows::open(&*view), Err(Error::IncoherentFacet { .. })));
    assert_eq!(GroundTruth::open(&*view, TruthKind::Unfiltered).unwrap().neighbors(0).unwrap(), [1, 0]);

    // The same facets over a window that starts at zero open.
    let mut prefix = vec!["base_vectors: 'b.fvec[0..4)'"];
    prefix.extend(facets);
    let view = profile(dir, &prefix);
    for kind in TruthKind::ALL {
        assert_eq!(GroundTruth::open(&*view, kind).unwrap().queries(), 1, "{kind:?}");
    }
    AdmittedRows::open(&*view).unwrap();
}

// ── coverage ───────────────────────────────────────────────────────

/// **Coverage at a depth**: full rows, empty rows, and the ceiling — the
/// recall a perfect search scores when every row is scored out of k.
#[test]
fn coverage_counts_full_and_empty_rows_and_the_ceiling() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(
        &dir.join("f.ivec"),
        &[vec![0, 1, 2, 3], vec![4, 5, -1, -1], vec![6, -1, -1, -1], vec![-1, -1, -1, -1], vec![7, 8, 9, 0]],
    );
    let view = profile(dir, &["base_count: 10", "prefiltered_neighbor_indices: f.ivec"]);
    let truth = GroundTruth::open(&*view, TruthKind::Prefiltered).unwrap();

    let at = |k| truth.coverage(k, &mut NoProgress).unwrap();
    // At the facet's own depth.
    let c = at(4);
    assert_eq!((c.k, c.rows, c.full, c.empty, c.live), (4, 5, 2, 1, 11));
    assert_eq!(c.ceiling(), 11.0 / 20.0);
    // At a shallower depth a row is full when it has that many.
    let c = at(2);
    assert_eq!((c.full, c.empty, c.live), (3, 1, 7));
    assert_eq!(c.ceiling(), 0.7);
    let c = at(1);
    assert_eq!((c.full, c.empty, c.live), (4, 1, 4));
    assert_eq!(c.ceiling(), 0.8);

    // The facet says nothing past its own depth, or about depth zero.
    for k in [0, 5] {
        let msg = truth.coverage(k, &mut NoProgress).unwrap_err().to_string();
        assert!(msg.contains("4 neighbors per row"), "{msg}");
    }
}

/// A truth whose every row is full has a ceiling of one, and one with
/// no rows is not a division by zero.
#[test]
fn a_full_truth_has_a_ceiling_of_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(&dir.join("g.ivec"), &[vec![0, 1], vec![2, 3], vec![4, 0]]);
    let view = profile(dir, &["base_count: 5", "neighbor_indices: g.ivec"]);
    let c = GroundTruth::open(&*view, TruthKind::Unfiltered).unwrap().coverage(2, &mut NoProgress).unwrap();
    assert_eq!((c.full, c.empty, c.ceiling()), (3, 0, 1.0));
    let none = vectordata::ground_truth::Coverage { k: 10, rows: 0, full: 0, empty: 0, live: 0 };
    assert_eq!(none.ceiling(), 1.0);
}

/// **Coverage reports progress**: it reads every row, and of a remote
/// facet that is a fetch.
#[test]
fn coverage_reports_progress() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let rows: Vec<Vec<i32>> = (0..3000).map(|i| (0..100).map(|j| (i + j) % 1000).collect()).collect();
    write_i32(&dir.join("g.ivec"), &rows);
    let view = profile(dir, &["base_count: 1000", "neighbor_indices: g.ivec"]);
    let truth = GroundTruth::open(&*view, TruthKind::Unfiltered).unwrap();
    let mut heard: Vec<(String, u64, u64)> = Vec::new();
    let mut sink = |label: &str, done: u64, total: u64| heard.push((label.to_string(), done, total));
    let c = truth.coverage(100, &mut sink).unwrap();
    assert_eq!(c.full, 3000);
    assert!(heard.len() >= 4, "start, blocks and end: {heard:?}");
    assert!(heard.iter().all(|(label, _, total)| label == "coverage of neighbor_indices" && *total == 3000));
    assert_eq!((heard[0].1, heard.last().unwrap().1), (0, 3000));
    assert!(heard.windows(2).all(|w| w[0].1 <= w[1].1), "never backwards");
}

// ── admitted rows ──────────────────────────────────────────────────

/// **The admitted rows read the same in every stored form**: a
/// variable-length vector file, a fixed-width one, and the slab of
/// packed positions the dataset pipeline writes.
#[test]
fn admitted_rows_read_the_same_in_every_stored_form() {
    let rows: [Vec<i32>; 3] = [vec![1, 4, 6], vec![], vec![0, 7]];
    let forms: [(&str, Box<dyn Fn(&Path)>); 2] = [
        ("r.ivvec", Box::new(|p: &Path| write_i32(p, &[vec![1, 4, 6], vec![], vec![0, 7]]))),
        ("metadata_results.slab", Box::new(|p: &Path| write_results_slab(p, &[vec![1, 4, 6], vec![], vec![0, 7]]))),
    ];
    for (file, write) in forms {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        write(&dir.join(file));
        let view = profile(dir, &["base_count: 8", &format!("metadata_results: {file}")]);
        let admitted = AdmittedRows::open(&*view).unwrap();
        assert_eq!(admitted.queries(), 3, "{file}");
        for (query, expected) in rows.iter().enumerate() {
            let set = admitted.get(query).unwrap();
            assert_eq!(set.iter().collect::<Vec<_>>(), expected.iter().map(|e| *e as u64).collect::<Vec<_>>(), "{file}");
            assert_eq!(admitted.count_at(query).unwrap(), expected.len());
            for ordinal in 0..8u64 {
                assert_eq!(set.contains(ordinal), expected.contains(&(ordinal as i32)), "{file} q{query} o{ordinal}");
            }
        }
        assert!(admitted.get(3).is_err(), "past the last query");
    }

    // Fixed width: every query admits the same number of rows.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(&dir.join("r.ivec"), &[vec![1, 4], vec![0, 7]]);
    let view = profile(dir, &["base_count: 8", "metadata_results: r.ivec"]);
    let admitted = AdmittedRows::open(&*view).unwrap();
    assert_eq!(admitted.get(1).unwrap().iter().collect::<Vec<_>>(), [0, 7]);
}

/// **Making a set does not read its record.** Order is a publishing
/// guarantee, held by the evaluator that writes these records and by
/// verification that reads them; the reader relies on it. A record out
/// of order therefore opens as a set, and is verification's to report.
#[test]
fn an_admitted_row_is_not_read_to_be_made_a_set() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_base(dir, 8);
    write_rows(&dir.join("q.fvec"), &vec![vec![0.0f32, 1.0]; 2], |e: f32| e.to_le_bytes().to_vec());
    write_results_slab(&dir.join("metadata_results.slab"), &[vec![1, 4, 6], vec![4, 1]]);
    let view = profile(
        dir,
        &["base_vectors: b.fvec", "query_vectors: q.fvec", "metadata_results: metadata_results.slab"],
    );
    let admitted = AdmittedRows::open(&*view).unwrap();
    assert_eq!(admitted.get(1).unwrap().len(), 2, "opened, not judged");

    // Verification reads every admitted row when asked, and reports it.
    use vectordata::verify::{FilteredRows, VerifyOptions};
    let options = VerifyOptions { filtered_rows: FilteredRows::Every, ..Default::default() };
    let report = view.verify_report(&options, &mut NoProgress);
    let found: Vec<String> = report.failures.iter().map(|f| f.to_string()).collect();
    assert!(
        found.iter().any(|m| m.contains("V10 metadata_results") && m.contains("row 1") && m.contains("holds 1 after 4")),
        "{found:?}"
    );
}

/// A record that is not a whole number of positions is refused.
#[test]
fn a_ragged_admitted_record_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(dir.join("metadata_results.slab"), cfg).unwrap();
    w.add_record(&[1, 0, 0, 0, 2, 0]).unwrap();
    w.finish().unwrap();
    let view = profile(dir, &["base_count: 8", "metadata_results: metadata_results.slab"]);
    let msg = AdmittedRows::open(&*view).unwrap().get(0).unwrap_err().to_string();
    assert!(msg.contains("not a whole number of 4-byte positions"), "{msg}");
}

/// **An ordinal set has no lifetime.** It is read before a query is
/// issued and consulted after, on another thread, past the view it
/// came from; a clone is the same set.
#[test]
fn an_ordinal_set_outlives_its_view_and_crosses_threads() {
    fn lifetime_free<T: Clone + Send + Sync + 'static>() {}
    lifetime_free::<OrdinalSet>();

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_results_slab(&dir.join("metadata_results.slab"), &[vec![2, 3, 5, 7]]);
    let set = {
        let view = profile(dir, &["base_count: 8", "metadata_results: metadata_results.slab"]);
        AdmittedRows::open(&*view).unwrap().get(0).unwrap()
    };
    let copy = set.clone();
    let returned: Vec<u64> = vec![5, 6, 7];
    let verdicts = std::thread::spawn(move || returned.iter().map(|key| set.contains(*key)).collect::<Vec<_>>())
        .join()
        .unwrap();
    assert_eq!(verdicts, [true, false, true]);
    assert_eq!(copy, OrdinalSet::from_ordinals(&[2, 3, 5, 7]), "equal by what they hold");
    assert_eq!((copy.get(0), copy.get(3), copy.get(4)), (Some(2), Some(7), None));
    assert_eq!(format!("{copy:?}"), "OrdinalSet[2, 3, 5, 7]");
    let long = OrdinalSet::from_ordinals(&(0..40).collect::<Vec<u64>>());
    assert!(format!("{long:?}").ends_with("15, … 40 in all]"), "{long:?}");
}

/// **The prefiltered live depth is the lesser of the width and the
/// admitted count** — the number of rows a correct filtered search
/// returns, read from the truth instead of derived by each consumer.
#[test]
fn the_prefiltered_depth_is_the_lesser_of_width_and_admitted() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_i32(&dir.join("f.ivec"), &[vec![5, 1, 3], vec![2, 6, -1], vec![-1, -1, -1]]);
    write_i32(&dir.join("r.ivvec"), &[vec![0, 1, 3, 5, 7], vec![2, 6], vec![]]);
    let view = profile(
        dir,
        &["base_count: 8", "prefiltered_neighbor_indices: f.ivec", "metadata_results: r.ivvec"],
    );
    let truth = GroundTruth::open(&*view, TruthKind::Prefiltered).unwrap();
    let admitted = AdmittedRows::open(&*view).unwrap();
    for query in 0..3 {
        let set = admitted.get(query).unwrap();
        assert_eq!(truth.depth(query).unwrap(), truth.width().min(set.len()), "query {query}");
        assert!(truth.neighbors(query).unwrap().iter().all(|n| set.contains(*n)));
    }
}
