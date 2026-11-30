// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `verify partition-profiles` over generated label-partitioned
//! datasets: a consistent dataset in each layout must pass, and each
//! variant carrying one defect must fail the check named for it.
//!
//! Each test writes a tiny filtered-kNN dataset in the layout
//! `compute partition-profiles` produces: a `default` profile holding
//! every base and query vector, the label of each base vector, the
//! predicate of each query, and each query's filtered ground truth (its
//! nearest base vectors among those carrying its predicate, in the
//! profile's own positions); and one partition profile per label,
//! holding that label's base vectors, its queries, and their ground
//! truth in the partition's positions.
//!
//! The partition ground truth breaks every tie the other way from the
//! filtered ground truth, and one query has a tie at the depth
//! boundary. So the consistent datasets pass only through the tie
//! clause, and the mistranslation defect — which sits in a row's last
//! slot, at the boundary — fails only because a tie is verified by
//! recomputing the distance.
//!
//! The fixture and its defect classes came from the audit workload
//! this command replaces (nmbrs SRD-114); the dataset is declared the
//! way veks declares one.

mod support;

use std::path::Path;

use veks_pipeline::pipeline::command::{Options, Status};
use veks_pipeline::pipeline::commands::verify_partitions::{
    AuditOptions, AuditReport, audit_label_dataset,
};
use veks_pipeline::pipeline::registry::CommandRegistry;

/// The label of each base vector.
const METADATA: [u8; 8] = [0, 1, 2, 0, 1, 0, 2, 1];
/// The predicate of each query.
const PREDICATES: [u8; 6] = [1, 0, 2, 0, 1, 1];
/// The first coordinate of each query. The last, `4.0`, is the tie the
/// audit must tolerate: among the base vectors labelled `1` (`x` = 1,
/// 4, 7), 4 is nearest and 1 and 7 tie for the last place at depth
/// [`K`], so the filtered and the partition truth each name one.
const QUERY_X: [f32; 6] = [1.3, 4.6, 2.2, 0.8, 6.1, 4.0];
/// Ground-truth depth: every label has at least this many base vectors.
const K: usize = 2;

fn base_vector(i: usize) -> Vec<f32> {
    vec![i as f32, 0.0]
}

fn query_vector(q: usize) -> Vec<f32> {
    vec![QUERY_X[q], 0.25]
}

fn squared_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Which of two equidistant base vectors ranks first.
#[derive(Clone, Copy)]
enum TieBreak {
    LowerOrdinal,
    HigherOrdinal,
}

/// The base positions `admit` accepts, nearest to query `q` first,
/// ties broken by `ties`.
fn ranked(metadata: &[u8], q: usize, ties: TieBreak, admit: impl Fn(usize) -> bool) -> Vec<i32> {
    let query = query_vector(q);
    let mut all: Vec<(f32, i32)> = (0..metadata.len())
        .filter(|&i| admit(i))
        .map(|i| (squared_l2(&base_vector(i), &query), i as i32))
        .collect();
    all.sort_by(|a, b| {
        let by_ordinal = match ties {
            TieBreak::LowerOrdinal => a.1.cmp(&b.1),
            TieBreak::HigherOrdinal => b.1.cmp(&a.1),
        };
        a.0.partial_cmp(&b.0).expect("finite distances").then(by_ordinal)
    });
    all.into_iter().map(|(_, i)| i).collect()
}

/// Positions in `values` holding `v`, ascending.
fn ordinals_of(values: &[u8], v: u8) -> Vec<i32> {
    (0..values.len()).filter(|&i| values[i] == v).map(|i| i as i32).collect()
}

fn xvec<T: Copy>(records: &[Vec<T>], le: fn(T) -> [u8; 4]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in records {
        out.extend_from_slice(&(r.len() as i32).to_le_bytes());
        for x in r {
            out.extend_from_slice(&le(*x));
        }
    }
    out
}

/// Which queries a partition holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// The queries carrying the partition's label, in base order: what
    /// `compute partition-profiles` writes when it has predicates.
    Partitioned,
    /// Every query, rows indexed by the default query ordinal: what it
    /// writes when it has none.
    Shared,
}

/// One defect the audit must catch, or none.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Defect {
    None,
    /// A query carries a predicate no base vector has.
    PredicateWithoutMetadata,
    /// The filtered ground truth names a base position past the end.
    FilteredGtOutOfRange,
    /// A partition lost one of its base vectors.
    LabelBaseRowMissing,
    /// A partition lost one of its queries.
    LabelQueryRowMissing,
    /// A partition's ground truth names a position past its own end.
    LabelGtOutOfRange,
    /// A partition ground-truth row names one base vector twice.
    LabelGtRepeated,
    /// A partition's ground truth is shallower than the filtered
    /// ground truth of the queries it stands for.
    LabelGtShallow,
    /// A partition entry names an in-range base vector that is not in
    /// its query's filtered ground truth — in the row's last slot, at
    /// the depth boundary.
    LabelGtMistranslated,
    /// A partition row holds two boundary ties and so leaves out a
    /// neighbor that is strictly nearer.
    LabelGtDroppedNearer,
    /// A partition base vector differs from the one it stands for.
    LabelBaseVectorAltered,
    /// A partition query differs from the one it stands for.
    LabelQueryVectorAltered,
}

/// Write the dataset into `dir`. `metadata` is the label of each base
/// vector; the fixture's own, or one extended with a label no query
/// selects.
fn write_dataset(dir: &Path, layout: Layout, defect: Defect, metadata: &[u8]) {
    let mut predicates = PREDICATES.to_vec();
    if defect == Defect::PredicateWithoutMetadata {
        predicates[2] = 9;
    }
    let (n_base, n_query) = (metadata.len(), predicates.len());
    let put = |profile: &str, file: &str, bytes: Vec<u8>| {
        let p = dir.join("profiles").join(profile);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join(file), bytes).unwrap();
    };

    // The default profile.
    let base: Vec<Vec<f32>> = (0..n_base).map(base_vector).collect();
    let queries: Vec<Vec<f32>> = (0..n_query).map(query_vector).collect();
    let mut filtered: Vec<Vec<i32>> = (0..n_query)
        .map(|q| ranked(metadata, q, TieBreak::LowerOrdinal, |i| metadata[i] == PREDICATES[q])[..K].to_vec())
        .collect();
    let filtered_distances: Vec<Vec<f32>> = filtered
        .iter()
        .enumerate()
        .map(|(q, row)| row.iter().map(|&i| squared_l2(&base_vector(i as usize), &query_vector(q))).collect())
        .collect();
    if defect == Defect::FilteredGtOutOfRange {
        filtered[1][1] = n_base as i32;
    }
    let neighbors: Vec<Vec<i32>> =
        (0..n_query).map(|q| ranked(metadata, q, TieBreak::LowerOrdinal, |_| true)[..K].to_vec()).collect();
    put("default", "base_vectors.fvec", xvec(&base, f32::to_le_bytes));
    put("default", "query_vectors.fvec", xvec(&queries, f32::to_le_bytes));
    put("default", "neighbor_indices.ivec", xvec(&neighbors, i32::to_le_bytes));
    put("default", "prefiltered_neighbor_indices.ivec", xvec(&filtered, i32::to_le_bytes));
    put("default", "prefiltered_neighbor_distances.fvec", xvec(&filtered_distances, f32::to_le_bytes));
    put("default", "metadata_content.u8", metadata.to_vec());
    put("default", "metadata_predicates.u8", predicates.clone());

    let mut yaml = String::from(
        "format_version: 2\nname: labelled\nattributes:\n  distance_function: L2\nprofiles:\n  default:\n    \
         base_vectors: profiles/default/base_vectors.fvec\n    query_vectors: profiles/default/query_vectors.fvec\n    \
         neighbor_indices: profiles/default/neighbor_indices.ivec\n    \
         prefiltered_neighbor_indices: profiles/default/prefiltered_neighbor_indices.ivec\n    \
         prefiltered_neighbor_distances: profiles/default/prefiltered_neighbor_distances.fvec\n    \
         metadata_content: profiles/default/metadata_content.u8\n    \
         metadata_predicates: profiles/default/metadata_predicates.u8\n",
    );

    // One partition per label.
    let mut labels: Vec<u8> = metadata.to_vec();
    labels.sort();
    labels.dedup();
    for v in labels {
        let profile = format!("label_{v}");
        let globals = ordinals_of(metadata, v);
        let mut part_base: Vec<Vec<f32>> = globals.iter().map(|&g| base_vector(g as usize)).collect();
        let carrying = ordinals_of(&PREDICATES, v);
        // A label no query selects gets the whole query set, as the
        // writer gives it.
        let q_globals: Vec<i32> = match layout {
            Layout::Partitioned if !carrying.is_empty() => carrying,
            _ => (0..PREDICATES.len() as i32).collect(),
        };
        let mut part_queries: Vec<Vec<f32>> = q_globals.iter().map(|&g| query_vector(g as usize)).collect();
        let local = |g: &i32| globals.iter().position(|x| x == g).expect("a member") as i32;
        let mut part_gt: Vec<Vec<i32>> = q_globals
            .iter()
            .map(|&qg| ranked(metadata, qg as usize, TieBreak::HigherOrdinal, |i| metadata[i] == v)[..K].iter().map(local).collect())
            .collect();
        match defect {
            Defect::LabelBaseRowMissing if v == 1 => {
                part_base.pop();
            }
            Defect::LabelQueryRowMissing if v == 0 => {
                part_queries.pop();
            }
            Defect::LabelGtOutOfRange if v == 2 => part_gt[0][0] = part_base.len() as i32,
            Defect::LabelGtRepeated if v == 0 => part_gt[0][1] = part_gt[0][0],
            Defect::LabelGtShallow if v == 1 => {
                for row in &mut part_gt {
                    row[K - 1] = -1;
                }
            }
            Defect::LabelGtMistranslated if v == 1 => {
                // The one local position this row leaves out: in range,
                // distinct, and not among the query's nearest.
                let missing = (0..part_base.len() as i32).find(|l| !part_gt[0].contains(l)).expect("more base vectors than K");
                part_gt[0][1] = missing;
            }
            Defect::LabelGtDroppedNearer if v == 1 => {
                // The tie query's row, as the two tied vectors: each is
                // a boundary tie, and the nearest neighbor is gone.
                let row = match layout {
                    Layout::Partitioned => q_globals.iter().position(|q| *q == 5).unwrap(),
                    Layout::Shared => 5,
                };
                part_gt[row] = vec![local(&1), local(&7)];
            }
            Defect::LabelBaseVectorAltered if v == 0 => part_base[1][1] = 0.5,
            Defect::LabelQueryVectorAltered if v == 2 => part_queries[0][1] += 0.5,
            _ => {}
        }
        put(&profile, "base_vectors.fvec", xvec(&part_base, f32::to_le_bytes));
        put(&profile, "query_vectors.fvec", xvec(&part_queries, f32::to_le_bytes));
        put(&profile, "neighbor_indices.ivec", xvec(&part_gt, i32::to_le_bytes));
        yaml.push_str(&format!(
            "  {profile}:\n    partition: true\n    base_count: {}\n    \
             base_vectors: profiles/{profile}/base_vectors.fvec\n    \
             query_vectors: profiles/{profile}/query_vectors.fvec\n    \
             neighbor_indices: profiles/{profile}/neighbor_indices.ivec\n",
            globals.len()
        ));
    }
    std::fs::write(dir.join("dataset.yaml"), yaml).unwrap();
}

fn audit(dir: &Path, options: AuditOptions) -> AuditReport {
    audit_label_dataset(dir, options, &mut |_, _, _| {}).unwrap()
}

fn audit_of(layout: Layout, defect: Defect) -> AuditReport {
    let tmp = tempfile::tempdir().unwrap();
    write_dataset(tmp.path(), layout, defect, &METADATA);
    audit(tmp.path(), AuditOptions::default())
}

/// The fixture really carries a boundary tie broken both ways: the
/// filtered and the partition truth of the tie query name different
/// base vectors in their last slot, at the same distance.
#[test]
fn the_fixture_breaks_a_boundary_tie_both_ways() {
    let q = QUERY_X.len() - 1;
    let admit = |i: usize| METADATA[i] == PREDICATES[q];
    let filtered = &ranked(&METADATA, q, TieBreak::LowerOrdinal, admit)[..K];
    let partition = &ranked(&METADATA, q, TieBreak::HigherOrdinal, admit)[..K];
    assert_ne!(filtered[K - 1], partition[K - 1]);
    let d = |i: i32| squared_l2(&base_vector(i as usize), &query_vector(q));
    assert_eq!(d(filtered[K - 1]), d(partition[K - 1]));
}

/// **A consistent partitioned dataset passes**, and passes through the
/// tie clause: one query's truths differ only at the depth boundary.
#[test]
fn a_consistent_partitioned_dataset_passes() {
    let report = audit_of(Layout::Partitioned, Defect::None);
    assert!(report.passed(), "{:?}", report.failures);
    assert_eq!((report.partitions, report.shared), (3, 0));
    assert_eq!(report.compared, PREDICATES.len() as u64, "every query carries a label with a partition");
    assert_eq!(report.tied, 1, "the tie query, and only it");
    assert!(report.unselected.is_empty());
}

/// **Partitions sharing the whole query set are read through the
/// default query ordinal**, and pass when consistent.
#[test]
fn a_consistent_shared_query_dataset_passes() {
    let report = audit_of(Layout::Shared, Defect::None);
    assert!(report.passed(), "{:?}", report.failures);
    assert_eq!((report.partitions, report.shared), (3, 3));
    assert_eq!((report.compared, report.tied), (PREDICATES.len() as u64, 1));
}

/// **Each defect fails the audit, naming the check that caught it**,
/// the partition and the row.
#[test]
fn each_defect_fails_its_check() {
    for (defect, check, profile) in [
        (Defect::PredicateWithoutMetadata, "predicate_has_metadata", "default"),
        (Defect::FilteredGtOutOfRange, "filtered_gt_in_range", "default"),
        (Defect::LabelBaseRowMissing, "label_base_rows_match_metadata", "label_1"),
        (Defect::LabelQueryRowMissing, "label_query_rows_match_predicates", "label_0"),
        (Defect::LabelGtOutOfRange, "label_gt_in_range", "label_2"),
        (Defect::LabelGtRepeated, "label_gt_distinct", "label_0"),
        (Defect::LabelGtShallow, "label_gt_depth_matches_filtered_gt", "label_1"),
        (Defect::LabelGtMistranslated, "label_gt_matches_filtered_gt", "label_1"),
        (Defect::LabelGtDroppedNearer, "label_gt_matches_filtered_gt", "label_1"),
        (Defect::LabelBaseVectorAltered, "label_base_payload_matches", "label_0"),
        (Defect::LabelQueryVectorAltered, "label_query_payload_matches", "label_2"),
    ] {
        let report = audit_of(Layout::Partitioned, defect);
        assert_eq!(report.failures.len(), 1, "{defect:?} stops at its first failure: {:?}", report.failures);
        let failure = &report.failures[0];
        assert_eq!((failure.check, failure.profile.as_str()), (check, profile), "{defect:?}: {failure}");
    }
}

/// The defects a shared-query partition can carry fail their checks: a
/// lost query, ground truth translated through the wrong ordinal, and a
/// query that is not the default query at its ordinal.
#[test]
fn each_shared_query_defect_fails_its_check() {
    for (defect, check) in [
        (Defect::LabelQueryRowMissing, "label_query_rows_match_predicates"),
        (Defect::LabelGtMistranslated, "label_gt_matches_filtered_gt"),
        (Defect::LabelGtDroppedNearer, "label_gt_matches_filtered_gt"),
        (Defect::LabelQueryVectorAltered, "label_query_payload_matches"),
    ] {
        let report = audit_of(Layout::Shared, defect);
        assert_eq!(report.failures.len(), 1, "shared {defect:?}: {:?}", report.failures);
        assert_eq!(report.failures[0].check, check, "shared {defect:?}: {}", report.failures[0]);
    }
}

/// **A failure says what, where and why**, in terms a person can act
/// on: the row, the base vector, and for a tie the two distances.
#[test]
fn a_failure_names_the_row_and_what_was_found() {
    let text = |defect| audit_of(Layout::Partitioned, defect).failures[0].to_string();

    // The mistranslated entry sits in the last slot, where its stored
    // distance would be the boundary. It is caught because the distance
    // is recomputed: base vector 7 is 32.5525 from query 0, and the
    // boundary — the query's second-nearest of its label — is 7.3525
    // (7.3525004 as the 32-bit sum the truth stores).
    let m = text(Defect::LabelGtMistranslated);
    assert_eq!(
        m,
        "label_gt_matches_filtered_gt: profile 'label_1' row 0: position 1 names base vector 7 of the default \
         profile, which the filtered ground truth of query 0 does not name and which is not tied at the depth \
         boundary: its distance is 32.5525 and the boundary is 7.3525004"
    );

    // Two boundary ties in one row leave no room for the nearest.
    let m = text(Defect::LabelGtDroppedNearer);
    assert!(m.contains("does not name base vector 4 of the default profile"), "{m}");
    assert!(m.ends_with("names at distance 0.0625, nearer than the depth boundary 9.0625"), "{m}");

    let m = text(Defect::LabelBaseVectorAltered);
    assert_eq!(m, "label_base_payload_matches: profile 'label_0' row 1: is not base vector 3 of the default profile, which it stands for");

    let m = text(Defect::LabelQueryRowMissing);
    assert!(m.contains("holds 1 queries; 2 queries carry label 0 and the default profile has 6"), "{m}");

    let m = text(Defect::PredicateWithoutMetadata);
    assert_eq!(m, "predicate_has_metadata: profile 'default' row 2: the query's predicate is 9, which no base vector carries");

    let m = text(Defect::LabelGtShallow);
    assert!(m.contains("names 1 neighbors; the filtered ground truth of query 0, which it stands for, names 2"), "{m}");
}

/// **A label no query selects is not an inconsistency.** The writer
/// gives such a partition the whole query set; the audit reads it as
/// shared beside partitions that are not, passes, and reports the
/// label.
#[test]
fn a_label_no_query_selects_is_read_as_shared_and_reported() {
    let tmp = tempfile::tempdir().unwrap();
    // Three more base vectors, labelled 3; no predicate is 3.
    let mut metadata = METADATA.to_vec();
    metadata.extend([3, 3, 3]);
    write_dataset(tmp.path(), Layout::Partitioned, Defect::None, &metadata);
    let report = audit(tmp.path(), AuditOptions::default());
    assert!(report.passed(), "{:?}", report.failures);
    assert_eq!((report.partitions, report.shared), (4, 1));
    assert_eq!(report.unselected, [3]);
    assert_eq!(report.compared, PREDICATES.len() as u64, "no query stands for the unselected label");
}

/// **By default the audit stops at the first inconsistency; asked, it
/// runs every check.** A dataset with a wrong base vector and a
/// mistranslated truth in different partitions shows one or both.
#[test]
fn the_audit_stops_at_the_first_failure_unless_asked_for_all() {
    let tmp = tempfile::tempdir().unwrap();
    write_dataset(tmp.path(), Layout::Partitioned, Defect::LabelGtMistranslated, &METADATA);
    // A second defect, in another partition: alter a base vector of label 2.
    let path = tmp.path().join("profiles/label_2/base_vectors.fvec");
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 4;
    bytes[last..].copy_from_slice(&7.5f32.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();

    let first = audit(tmp.path(), AuditOptions::default());
    assert_eq!(first.failures.len(), 1);
    assert_eq!(first.failures[0].check, "label_gt_matches_filtered_gt");

    let all = audit(tmp.path(), AuditOptions { fail_fast: false, ..Default::default() });
    let found: Vec<(&str, &str)> = all.failures.iter().map(|f| (f.check, f.profile.as_str())).collect();
    assert_eq!(
        found,
        [("label_gt_matches_filtered_gt", "label_1"), ("label_base_payload_matches", "label_2")],
        "{:?}",
        all.failures
    );
}

/// **The tie tolerance is what admits a tie.** At zero the fixture's
/// tie — two distances that are bit for bit equal here — still passes;
/// a distance that merely rounds near the boundary does not pass a
/// tolerance tighter than the difference.
#[test]
fn a_tie_is_admitted_within_the_tolerance_and_not_beyond() {
    let tmp = tempfile::tempdir().unwrap();
    write_dataset(tmp.path(), Layout::Partitioned, Defect::None, &METADATA);
    assert!(audit(tmp.path(), AuditOptions { tie_tolerance: 0.0, ..Default::default() }).passed());

    // Nudge the stored boundary of the tie query: the partition's
    // tied entry is now 1% from it.
    let path = tmp.path().join("profiles/default/prefiltered_neighbor_distances.fvec");
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.len() - 4;
    let boundary = f32::from_le_bytes(bytes[at..].try_into().unwrap());
    bytes[at..].copy_from_slice(&(boundary * 1.01).to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    assert!(audit(tmp.path(), AuditOptions { tie_tolerance: 0.05, ..Default::default() }).passed());
    let strict = audit(tmp.path(), AuditOptions::default());
    assert_eq!(strict.failures[0].check, "label_gt_matches_filtered_gt", "{:?}", strict.failures);
}

/// A dataset with no partition profile is not one this audit applies
/// to, and says so rather than passing.
#[test]
fn a_dataset_without_partitions_is_not_audited() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("b.fvec"), xvec(&[vec![0.0f32, 1.0]], f32::to_le_bytes)).unwrap();
    std::fs::write(tmp.path().join("dataset.yaml"), "format_version: 2\nname: plain\nprofiles:\n  default:\n    base_vectors: b.fvec\n").unwrap();
    let err = audit_label_dataset(tmp.path(), AuditOptions::default(), &mut |_, _, _| {}).unwrap_err();
    assert!(err.contains("declares no partition profile"), "{err}");
}

/// **The audit reports progress** on the passes that read facets.
#[test]
fn the_audit_reports_progress() {
    let tmp = tempfile::tempdir().unwrap();
    write_dataset(tmp.path(), Layout::Partitioned, Defect::None, &METADATA);
    let mut heard: Vec<(String, u64, u64)> = Vec::new();
    let report = audit_label_dataset(tmp.path(), AuditOptions::default(), &mut |label, done, total| {
        heard.push((label.to_string(), done, total))
    })
    .unwrap();
    assert!(report.passed());
    for pass in [
        "auditing the filtered ground truth",
        "comparing base vectors of 'label_0'",
        "auditing the ground truth of 'label_1'",
        "comparing 'label_2' with the filtered ground truth",
    ] {
        let ours: Vec<&(String, u64, u64)> = heard.iter().filter(|h| h.0 == pass).collect();
        assert!(ours.len() >= 2, "{pass}: {heard:?}");
        assert_eq!(ours.first().unwrap().1, 0, "{pass} starts at zero");
        let last = ours.last().unwrap();
        assert_eq!(last.1, last.2, "{pass} ends complete");
    }
}

/// **As a command**: a consistent dataset is `Ok` with a summary, and
/// an inconsistent one is an error whose message is the failure. With
/// `all`, the message counts them.
#[test]
fn the_command_reports_the_verdict() {
    let registry = CommandRegistry::with_builtins();
    let run = |dir: &Path, all: bool| {
        let mut cmd = registry.get("verify partition-profiles").unwrap()();
        let (mut ctx, _sink) = support::test_ctx(dir);
        let mut options = Options::new();
        if all {
            options.set("all", "true");
        }
        cmd.execute(&options, &mut ctx)
    };

    let tmp = tempfile::tempdir().unwrap();
    write_dataset(tmp.path(), Layout::Partitioned, Defect::None, &METADATA);
    let ok = run(tmp.path(), false);
    assert_eq!(ok.status, Status::Ok, "{}", ok.message);
    assert!(ok.message.contains("3 partition profile(s)") && ok.message.contains("1 differing only by a verified boundary tie"), "{}", ok.message);

    write_dataset(tmp.path(), Layout::Partitioned, Defect::LabelGtRepeated, &METADATA);
    let failed = run(tmp.path(), false);
    assert_eq!(failed.status, Status::Error);
    assert!(failed.message.starts_with("label_gt_distinct: profile 'label_0' row 0:"), "{}", failed.message);

    let all = run(tmp.path(), true);
    assert_eq!(all.status, Status::Error);
    assert!(all.message.contains("label_gt_distinct"), "{}", all.message);
}
