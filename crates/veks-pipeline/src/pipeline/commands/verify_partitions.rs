// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `verify partition-profiles` — audit a label-partitioned dataset for
//! internal consistency.
//!
//! A label-partitioned dataset has a `default` profile — every base and
//! query vector, a label per base vector (`metadata_content`), a label
//! per query (`metadata_predicates`), and each query's filtered ground
//! truth in the profile's own base positions — and one **partition
//! profile** per label: that label's base vectors, its queries, and
//! their ground truth in the partition's own positions.
//!
//! Recall measured against such a dataset is only as good as the
//! dataset. A partition built from the wrong rows, or a ground truth
//! computed against a different base, reads downstream as a recall
//! problem in whatever is being measured, which no tuning fixes. This
//! audit checks the dataset against itself, so that when it passes, the
//! partition truth and the filtered truth name the same neighbors — up
//! to how a tie at the depth boundary was broken, which either side
//! may break either way.
//!
//! ## What a partition's queries are
//!
//! `compute partition-profiles` writes a partition the queries whose
//! predicate is its label, in base order, when there are any; and the
//! whole query set — a link to the default profile's — when it is
//! given no predicates, or when no query carries the label. The audit
//! reads a partition by the same rule: a partition holding as many
//! queries as carry its label is **partitioned**, one holding as many
//! as the default profile is **shared**, and anything else is a
//! failure. A shared partition's ground-truth rows are indexed by the
//! default query ordinal.
//!
//! ## Checks
//!
//! Each failure names its check, the profile and the row. The names
//! are stable: scripts and documents refer to them.
//!
//! | Check | What it holds |
//! |---|---|
//! | `metadata_rows_match_base` | one label per base vector |
//! | `predicate_rows_match_queries` | one predicate per query |
//! | `predicate_has_metadata` | every query's predicate is some base vector's label |
//! | `filtered_gt_rows_match_queries` | one filtered ground-truth row per query |
//! | `filtered_gt_not_negative`, `filtered_gt_in_range`, `filtered_gt_distinct` | every filtered row meets the ground-truth row definition |
//! | `filtered_gt_distances_match_indices` | one stored distance per filtered neighbor |
//! | `label_profile_names_a_value` | a partition's name ends in a label some base vector carries |
//! | `label_base_rows_match_metadata` | a partition has one base vector per base vector carrying its label |
//! | `label_query_rows_match_predicates` | … and one query per query carrying it, or every query |
//! | `label_gt_rows_match_queries` | … and one ground-truth row per query |
//! | `label_gt_not_negative`, `label_gt_in_range`, `label_gt_distinct` | every partition row meets the row definition |
//! | `label_gt_depth_matches_filtered_gt` | for each query carrying the label, its partition truth is as deep as its filtered truth |
//! | `label_gt_matches_filtered_gt` | … and, translated to the default profile's positions, names the same base vectors, but for a tie at the depth boundary |
//! | `label_base_payload_matches` | each partition base vector is the base vector it stands for, bit for bit |
//! | `label_query_payload_matches` | … and likewise each partition query |
//!
//! ## Ties
//!
//! Base vectors equidistant with a query's k-th neighbor are each a
//! valid k-th neighbor, so two correct ground truths may differ there.
//! The audit allows exactly that and verifies it: an entry one truth
//! has and the other lacks must be **at** the boundary distance. For
//! the partition's entry the distance is **recomputed** from the
//! vectors, in the published convention of the dataset's metric. A
//! stored distance would not do: a mistranslated entry in a row's last
//! slot keeps that slot's stored distance, which *is* the boundary.
//!
//! A label no query selects is not an inconsistency — the writer
//! provides for it — and is reported in the summary, not failed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use vectordata::ground_truth::{DefectKind, TruthKind, live_depth};
use vectordata::{DistanceFunction, TestDataView, TestDataViewExt, VectorReader};

use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options,
    Status, StreamContext, render_options_table,
};

use super::compute_partition_profiles::{read_metadata_labels, read_predicate_labels};

/// How far a recomputed distance may be from a stored boundary and
/// still be the same distance, relative: `|d − b| ≤ t·(|b| + 1)`.
///
/// Stored distances are 32-bit sums in whatever order the kernel
/// accumulated them; the recomputation is a 64-bit sum.
pub const DEFAULT_TIE_TOLERANCE: f64 = 1e-4;

/// One inconsistency: the check that found it, where, and what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditFailure {
    /// The check's name, from the [module](self) table.
    pub check: &'static str,
    /// The profile it concerns.
    pub profile: String,
    /// The row: a base vector, a query, or a partition-local row,
    /// as the check's sentence says.
    pub row: Option<u64>,
    /// What was found, as a sentence.
    pub found: String,
}

impl std::fmt::Display for AuditFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: profile '{}'", self.check, self.profile)?;
        if let Some(row) = self.row {
            write!(f, " row {row}")?;
        }
        write!(f, ": {}", self.found)
    }
}

/// How an audit is run.
#[derive(Debug, Clone)]
pub struct AuditOptions {
    /// Stop at the first inconsistency. Without it every check runs and
    /// every first failure of each check on each profile is reported.
    pub fail_fast: bool,
    /// See [`DEFAULT_TIE_TOLERANCE`].
    pub tie_tolerance: f64,
    /// Audit this one partition profile against the default profile,
    /// instead of every one. What a pipeline does as each partition's
    /// ground truth is computed.
    pub only: Option<String>,
    /// With [`only`](Self::only): that partition's ground truth, read
    /// from this file instead of from its profile's declaration. A
    /// pipeline computes a partition's truth before it declares it.
    pub only_indices: Option<PathBuf>,
}

impl Default for AuditOptions {
    fn default() -> Self {
        AuditOptions { fail_fast: true, tie_tolerance: DEFAULT_TIE_TOLERANCE, only: None, only_indices: None }
    }
}

/// What an audit ran and found.
#[derive(Debug, Clone, Default)]
pub struct AuditReport {
    /// The inconsistencies, in the order found.
    pub failures: Vec<AuditFailure>,
    /// Partition profiles audited.
    pub partitions: usize,
    /// Of those, how many hold the whole query set.
    pub shared: usize,
    /// Queries whose partition truth was compared with their filtered
    /// truth.
    pub compared: u64,
    /// Of those, how many differed only by a verified boundary tie.
    pub tied: u64,
    /// Labels some base vector carries and no query selects.
    pub unselected: Vec<u64>,
}

impl AuditReport {
    /// Whether nothing was found.
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Raised to unwind an audit that stops at its first failure.
struct Stop;

type Step = Result<(), Stop>;

/// The published distance between two vectors under `metric`: the
/// number a ground truth's distances file holds.
///
/// Computed the way the ground truth was: the pipeline's own distance
/// kernel, converted to the publication convention by the same function
/// the KNN commands write distances through. `None` for a metric the
/// pipeline does not compute ground truth by.
fn published_distance(metric: DistanceFunction, a: &[f64], b: &[f64]) -> Option<f64> {
    use crate::pipeline::simd_distance::{Metric, select_distance_fn_f64};
    let metric = Metric::try_from(metric).ok()?;
    let kernel = select_distance_fn_f64(metric)(a, b);
    Some(super::compute_prefiltered_knn::publication_distance(kernel, metric) as f64)
}

/// A distance as a message shows it: at the precision ground truth
/// stores, so `7.3525` and not the sixteen digits of its 64-bit sum.
fn shown(distance: f64) -> String {
    (distance as f32).to_string()
}

/// Whether two distances are one, within the tolerance.
fn tied(d: f64, boundary: f64, tolerance: f64) -> bool {
    (d - boundary).abs() <= tolerance * (boundary.abs() + 1.0)
}

/// The label a partition profile's name ends in: the digits after its
/// last `_`.
fn label_of(profile: &str) -> Option<u64> {
    profile.rsplit_once('_').and_then(|(_, digits)| digits.parse().ok())
}

/// Whether two vectors are the same, bit for bit.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

struct Audit<'a> {
    options: AuditOptions,
    report: AuditReport,
    progress: &'a mut dyn FnMut(&str, u64, u64),
}

impl Audit<'_> {
    /// Record a failure; stop if the audit stops at its first.
    fn fail(&mut self, check: &'static str, profile: &str, row: Option<u64>, found: String) -> Step {
        self.report.failures.push(AuditFailure { check, profile: profile.to_string(), row, found });
        if self.options.fail_fast { Err(Stop) } else { Ok(()) }
    }

    /// Whether `check` has already failed on `profile`: under a full
    /// run each check reports its first failure per profile, not every
    /// row of a file that is wrong throughout.
    fn failed(&self, check: &str, profile: &str) -> bool {
        self.report.failures.iter().any(|f| f.check == check && f.profile == profile)
    }

    /// Hold every row of a ground truth to the row definition, naming
    /// each kind of defect by the check `names` gives it.
    fn rows_meet_definition(
        &mut self,
        profile: &str,
        rows: &dyn VectorReader<i64>,
        base_count: u64,
        names: [&'static str; 3],
        label: &str,
    ) -> Step {
        let total = rows.count();
        (self.progress)(label, 0, total as u64);
        for row in 0..total {
            let entries = match rows.get(row) {
                Ok(entries) => entries,
                Err(e) => return self.fail(names[1], profile, Some(row as u64), format!("does not read: {e}")),
            };
            if let Err(defect) = live_depth(&entries, base_count) {
                let check = match defect.kind {
                    DefectKind::Padding => names[0],
                    DefectKind::OutOfRange => names[1],
                    DefectKind::Repeated => names[2],
                };
                if !self.failed(check, profile) {
                    self.fail(check, profile, Some(row as u64), format!("position {} {}", defect.position, defect.defect))?;
                }
            }
            if (row + 1) % 4096 == 0 {
                (self.progress)(label, (row + 1) as u64, total as u64);
            }
        }
        (self.progress)(label, total as u64, total as u64);
        Ok(())
    }
}

/// The live neighbors of row `row`, when the row meets the definition.
fn live(rows: &dyn VectorReader<i64>, row: usize, base_count: u64) -> Option<Vec<i64>> {
    let entries = rows.get(row).ok()?;
    let depth = live_depth(&entries, base_count).ok()?;
    Some(entries[..depth].to_vec())
}

/// Audit the label-partitioned dataset in `dataset_dir`.
///
/// `progress` hears `(label, done, total)` for each pass that reads a
/// facet. An `Err` is a dataset the audit cannot be run on at all — it
/// does not open, or declares no partition profile; inconsistencies are
/// the report's [`failures`](AuditReport::failures).
pub fn audit_label_dataset(
    dataset_dir: &Path,
    options: AuditOptions,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<AuditReport, String> {
    let config = vectordata::dataset::DatasetConfig::load(&dataset_dir.join("dataset.yaml"))
        .map_err(|e| format!("cannot load {}: {e}", dataset_dir.join("dataset.yaml").display()))?;
    let partitions: Vec<String> = config
        .profiles
        .profiles
        .iter()
        .filter(|(_, profile)| profile.partition)
        .map(|(name, _)| name.clone())
        .collect();
    if partitions.is_empty() {
        return Err(format!(
            "{} declares no partition profile (`partition: true`); there is nothing to audit",
            dataset_dir.display()
        ));
    }
    let partitions = match &options.only {
        None => partitions,
        Some(only) if partitions.contains(only) => vec![only.clone()],
        Some(only) => {
            return Err(format!(
                "'{only}' is not a partition profile of {}; its partition profiles are: {}",
                dataset_dir.display(),
                partitions.join(", ")
            ))
        }
    };
    let group = vectordata::TestDataGroup::load(&dataset_dir.to_string_lossy())
        .map_err(|e| format!("cannot open the dataset: {e}"))?;
    let default = group.profile("default").ok_or("the dataset has no `default` profile")?;
    let default_config = config.default_profile().ok_or("the dataset has no `default` profile")?;
    let facet_path = |facet: &str| -> Option<PathBuf> {
        default_config.views.get(facet).map(|view| dataset_dir.join(&view.source.path))
    };

    let mut audit = Audit { options: options.clone(), report: AuditReport::default(), progress };
    let _ = run(&mut audit, &*default, &group, &partitions, &facet_path);
    Ok(audit.report)
}

fn run(
    audit: &mut Audit<'_>,
    default: &dyn TestDataView,
    group: &vectordata::TestDataGroup,
    partitions: &[String],
    facet_path: &dyn Fn(&str) -> Option<PathBuf>,
) -> Step {
    const DEFAULT: &str = "default";
    let opened = |e: vectordata::Error| e.to_string();
    let base = match default.facet_as::<f64>("base_vectors") {
        Ok(reader) => reader,
        Err(e) => return audit.fail("metadata_rows_match_base", DEFAULT, None, format!("base_vectors does not open: {}", opened(e))),
    };
    let queries = match default.facet_as::<f64>("query_vectors") {
        Ok(reader) => reader,
        Err(e) => return audit.fail("predicate_rows_match_queries", DEFAULT, None, format!("query_vectors does not open: {}", opened(e))),
    };
    let (n_base, n_query) = (base.count(), queries.count());

    // The label of every base vector. Without it nothing else can be
    // held to anything, so a failure here ends the audit.
    let Some(metadata_path) = facet_path("metadata_content") else {
        audit.fail("metadata_rows_match_base", DEFAULT, None, "declares no metadata_content".to_string())?;
        return Err(Stop);
    };
    let labels = match read_metadata_labels(&metadata_path, n_base) {
        Ok(labels) => labels,
        Err(e) => {
            audit.fail("metadata_rows_match_base", DEFAULT, None, e)?;
            return Err(Stop);
        }
    };
    let mut ordinals_of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (ordinal, label) in labels.iter().enumerate() {
        ordinals_of.entry(*label).or_default().push(ordinal);
    }

    // The label each query selects, when the dataset has predicates.
    let predicates: Option<Vec<u64>> = match facet_path("metadata_predicates") {
        None => None,
        Some(path) => match read_predicate_labels(&path, n_query) {
            Ok(predicates) => Some(predicates),
            Err(e) => {
                audit.fail("predicate_rows_match_queries", DEFAULT, None, e)?;
                return Err(Stop);
            }
        },
    };
    let mut queries_of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    if let Some(predicates) = &predicates {
        for (query, predicate) in predicates.iter().enumerate() {
            if !ordinals_of.contains_key(predicate) && !audit.failed("predicate_has_metadata", DEFAULT) {
                audit.fail(
                    "predicate_has_metadata",
                    DEFAULT,
                    Some(query as u64),
                    format!("the query's predicate is {predicate}, which no base vector carries"),
                )?;
            }
            queries_of.entry(*predicate).or_default().push(query);
        }
        let selected: BTreeSet<u64> = queries_of.keys().copied().collect();
        audit.report.unselected = ordinals_of.keys().copied().filter(|l| !selected.contains(l)).collect();
    }

    // The default profile's filtered ground truth.
    let filtered_facet = TruthKind::Prefiltered.indices_facet();
    let declared = default.facet_manifest();
    let filtered = if declared.contains_key(filtered_facet) {
        match default.facet_as::<i64>(filtered_facet) {
            Ok(rows) => {
                if rows.count() != n_query {
                    audit.fail(
                        "filtered_gt_rows_match_queries",
                        DEFAULT,
                        None,
                        format!("{filtered_facet} holds {} rows for {n_query} queries", rows.count()),
                    )?;
                    None
                } else {
                    audit.rows_meet_definition(
                        DEFAULT,
                        &*rows,
                        n_base as u64,
                        ["filtered_gt_not_negative", "filtered_gt_in_range", "filtered_gt_distinct"],
                        "auditing the filtered ground truth",
                    )?;
                    Some(rows)
                }
            }
            Err(e) => {
                audit.fail("filtered_gt_rows_match_queries", DEFAULT, None, format!("{filtered_facet} does not open: {}", opened(e)))?;
                None
            }
        }
    } else {
        None
    };
    let filtered_distances = filtered
        .as_ref()
        .and_then(|_| default.facet_as::<f64>(TruthKind::Prefiltered.distances_facet()).ok());
    let metric = default.distance();

    for name in partitions {
        let Some(view) = group.profile(name) else {
            audit.fail("label_profile_names_a_value", name, None, "is declared and does not open".to_string())?;
            continue;
        };
        audit.report.partitions += 1;
        let ordinals = match label_of(name).and_then(|label| ordinals_of.get(&label).map(|o| (label, o))) {
            Some((_, ordinals)) => ordinals,
            None => {
                audit.fail(
                    "label_profile_names_a_value",
                    name,
                    None,
                    match label_of(name) {
                        Some(label) => format!("is named for label {label}, which no base vector carries"),
                        None => "has a name that does not end in `_<label>`".to_string(),
                    },
                )?;
                continue;
            }
        };
        let label = label_of(name).expect("matched above");
        let carrying: &[usize] = queries_of.get(&label).map(Vec::as_slice).unwrap_or(&[]);

        // The partition's base vectors: one per base vector carrying
        // the label, and each of them that vector.
        let part_base = match view.facet_as::<f64>("base_vectors") {
            Ok(reader) => reader,
            Err(e) => {
                audit.fail("label_base_rows_match_metadata", name, None, format!("base_vectors does not open: {}", opened(e)))?;
                continue;
            }
        };
        let base_agrees = part_base.count() == ordinals.len();
        if !base_agrees {
            audit.fail(
                "label_base_rows_match_metadata",
                name,
                None,
                format!("holds {} base vectors; {} base vectors carry label {label}", part_base.count(), ordinals.len()),
            )?;
        }
        if base_agrees {
            let pass = format!("comparing base vectors of '{name}'");
            (audit.progress)(&pass, 0, ordinals.len() as u64);
            for (local, global) in ordinals.iter().enumerate() {
                let same = match (part_base.get(local), base.get(*global)) {
                    (Ok(a), Ok(b)) => same_bits(&a, &b),
                    _ => false,
                };
                if !same {
                    audit.fail(
                        "label_base_payload_matches",
                        name,
                        Some(local as u64),
                        format!("is not base vector {global} of the default profile, which it stands for"),
                    )?;
                    break;
                }
                if (local + 1) % 4096 == 0 {
                    (audit.progress)(&pass, (local + 1) as u64, ordinals.len() as u64);
                }
            }
            (audit.progress)(&pass, ordinals.len() as u64, ordinals.len() as u64);
        }

        // The partition's queries: those carrying the label, or all.
        let part_queries = match view.facet_as::<f64>("query_vectors") {
            Ok(reader) => reader,
            Err(e) => {
                audit.fail("label_query_rows_match_predicates", name, None, format!("query_vectors does not open: {}", opened(e)))?;
                continue;
            }
        };
        let held = part_queries.count();
        // Where partition row `m` comes from in the default profile.
        let shared = if !carrying.is_empty() && held == carrying.len() {
            false
        } else if held == n_query {
            true
        } else {
            audit.fail(
                "label_query_rows_match_predicates",
                name,
                None,
                format!(
                    "holds {held} queries; {} queries carry label {label} and the default profile has {n_query}",
                    carrying.len()
                ),
            )?;
            continue;
        };
        audit.report.shared += shared as usize;
        let default_query = |row: usize| if shared { row } else { carrying[row] };
        for row in 0..held {
            let global = default_query(row);
            let same = match (part_queries.get(row), queries.get(global)) {
                (Ok(a), Ok(b)) => same_bits(&a, &b),
                _ => false,
            };
            if !same {
                audit.fail(
                    "label_query_payload_matches",
                    name,
                    Some(row as u64),
                    format!("is not query {global} of the default profile, which it stands for"),
                )?;
                break;
            }
        }

        // The partition's ground truth: one row per query, each
        // meeting the row definition over the partition's own base.
        let truth = match &audit.options.only_indices {
            Some(path) => vectordata::io::open_vec_as::<i64>(&path.to_string_lossy()).map_err(|e| e.to_string()),
            None if view.facet_manifest().contains_key("neighbor_indices") => {
                view.facet_as::<i64>("neighbor_indices").map_err(opened)
            }
            None => continue,
        };
        let truth = match truth {
            Ok(rows) => rows,
            Err(e) => {
                audit.fail("label_gt_rows_match_queries", name, None, format!("neighbor_indices does not open: {e}"))?;
                continue;
            }
        };
        if truth.count() != held {
            audit.fail(
                "label_gt_rows_match_queries",
                name,
                None,
                format!("neighbor_indices holds {} rows for {held} queries", truth.count()),
            )?;
            continue;
        }
        audit.rows_meet_definition(
            name,
            &*truth,
            ordinals.len() as u64,
            ["label_gt_not_negative", "label_gt_in_range", "label_gt_distinct"],
            &format!("auditing the ground truth of '{name}'"),
        )?;

        // The partition truth against the filtered truth, for each
        // query that carries the label.
        let (Some(filtered), true) = (&filtered, base_agrees) else { continue };
        let pass = format!("comparing '{name}' with the filtered ground truth");
        (audit.progress)(&pass, 0, carrying.len() as u64);
        for (rank, &query) in carrying.iter().enumerate() {
            let row = if shared { query } else { rank };
            let (Some(local), Some(global)) =
                (live(&*truth, row, ordinals.len() as u64), live(&**filtered, query, n_base as u64))
            else {
                // A row that fails the row definition is reported above.
                continue;
            };
            audit.report.compared += 1;
            if local.len() != global.len() {
                if !audit.failed("label_gt_depth_matches_filtered_gt", name) {
                    audit.fail(
                        "label_gt_depth_matches_filtered_gt",
                        name,
                        Some(row as u64),
                        format!(
                            "names {} neighbors; the filtered ground truth of query {query}, which it stands for, names {}",
                            local.len(),
                            global.len()
                        ),
                    )?;
                }
                continue;
            }
            let translated: Vec<i64> = local.iter().map(|l| ordinals[*l as usize] as i64).collect();
            let extra: Vec<(usize, i64)> =
                translated.iter().copied().enumerate().filter(|(_, t)| !global.contains(t)).collect();
            let missing: Vec<(usize, i64)> =
                global.iter().copied().enumerate().filter(|(_, g)| !translated.contains(g)).collect();
            if extra.is_empty() {
                continue;
            }
            if audit.failed("label_gt_matches_filtered_gt", name) {
                continue;
            }
            // The two differ. That is allowed only as a tie at the depth
            // boundary, and the boundary is the filtered row's last
            // stored distance.
            let stored = filtered_distances.as_deref().and_then(|d| d.get(query).ok());
            let Some(stored) = stored.filter(|d| d.len() >= global.len() && d[..global.len()].iter().all(|x| x.is_finite())) else {
                audit.fail(
                    "filtered_gt_distances_match_indices",
                    DEFAULT,
                    Some(query as u64),
                    format!(
                        "has no stored distance for each of its {} filtered neighbors, so a difference from \
                         partition '{name}' cannot be shown to be a tie",
                        global.len()
                    ),
                )?;
                continue;
            };
            let boundary = stored[global.len() - 1];
            let query_vector = queries.get(query).ok();
            let mut explained = true;
            for (position, entry) in &extra {
                let distance = match (metric, &query_vector, base.get(*entry as usize)) {
                    (Some(metric), Some(q), Ok(b)) => published_distance(metric, q, &b),
                    _ => None,
                };
                let is_tie = distance.is_some_and(|d| tied(d, boundary, audit.options.tie_tolerance));
                if !is_tie {
                    explained = false;
                    audit.fail(
                        "label_gt_matches_filtered_gt",
                        name,
                        Some(row as u64),
                        match distance {
                            Some(d) => format!(
                                "position {position} names base vector {entry} of the default profile, which the \
                                 filtered ground truth of query {query} does not name and which is not tied at the \
                                 depth boundary: its distance is {} and the boundary is {}",
                                shown(d),
                                shown(boundary)
                            ),
                            None => format!(
                                "position {position} names base vector {entry} of the default profile, which the \
                                 filtered ground truth of query {query} does not name; a tie cannot be verified \
                                 because the dataset's distance function is {}",
                                metric.map(|m| format!("{m:?}")).unwrap_or_else(|| "not declared".to_string())
                            ),
                        },
                    )?;
                    break;
                }
            }
            // And the other way: what the filtered truth names and the
            // partition does not must be at the boundary too, or the
            // partition dropped a neighbor that is strictly nearer.
            if explained {
                for (position, entry) in &missing {
                    if !tied(stored[*position], boundary, audit.options.tie_tolerance) {
                        explained = false;
                        audit.fail(
                            "label_gt_matches_filtered_gt",
                            name,
                            Some(row as u64),
                            format!(
                                "does not name base vector {entry} of the default profile, which the filtered \
                                 ground truth of query {query} names at distance {}, nearer than the depth \
                                 boundary {}",
                                shown(stored[*position]),
                                shown(boundary)
                            ),
                        )?;
                        break;
                    }
                }
            }
            audit.report.tied += explained as u64;
            if (rank + 1) % 1024 == 0 {
                (audit.progress)(&pass, (rank + 1) as u64, carrying.len() as u64);
            }
        }
        (audit.progress)(&pass, carrying.len() as u64, carrying.len() as u64);
    }
    Ok(())
}

/// Pipeline command: audit a label-partitioned dataset for internal consistency.
pub struct VerifyPartitionProfilesOp;

/// Creates a boxed [`VerifyPartitionProfilesOp`]; registered as the `verify partition-profiles` command.
pub fn factory() -> Box<dyn CommandOp> {
    Box::new(VerifyPartitionProfilesOp)
}

fn error_result(msg: impl Into<String>, start: Instant) -> CommandResult {
    CommandResult { status: Status::Error, message: msg.into(), produced: vec![], elapsed: start.elapsed() }
}

impl CommandOp for VerifyPartitionProfilesOp {
    fn command_path(&self) -> &str {
        "verify partition-profiles"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_VERIFY
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag {
        &crate::pipeline::command::LVL_PRIMARY
    }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Audit a label-partitioned dataset: every partition profile against the default profile it was cut from".into(),
            body: format!(
                r#"# verify partition-profiles

Audit a label-partitioned dataset for internal consistency: predicates
against metadata, the filtered ground truth, and every partition
profile's row counts, ground truth and vectors against the default
profile they were cut from.

Recall measured against such a dataset is only as good as the dataset.
A partition built from the wrong rows, or a ground truth computed
against another base, reads later as a recall problem in whatever is
being measured. When this passes, a partition's ground truth and the
default profile's filtered ground truth name the same neighbors for
every query, up to how a tie at the depth boundary was broken.

By default the audit stops at the first inconsistency and names the
check, the profile and the row. With `all`, every check runs and each
reports its first failure on each profile.

## What is checked

| Check | What it holds |
|---|---|
| `metadata_rows_match_base` | one label per base vector |
| `predicate_rows_match_queries` | one predicate per query |
| `predicate_has_metadata` | every query's predicate is some base vector's label |
| `filtered_gt_rows_match_queries` | one filtered ground-truth row per query |
| `filtered_gt_not_negative`, `filtered_gt_in_range`, `filtered_gt_distinct` | every filtered row meets the ground-truth row definition |
| `filtered_gt_distances_match_indices` | one stored distance per filtered neighbor |
| `label_profile_names_a_value` | a partition's name ends in a label some base vector carries |
| `label_base_rows_match_metadata` | a partition has one base vector per base vector carrying its label |
| `label_query_rows_match_predicates` | and one query per query carrying it, or every query |
| `label_gt_rows_match_queries` | and one ground-truth row per query |
| `label_gt_not_negative`, `label_gt_in_range`, `label_gt_distinct` | every partition row meets the row definition |
| `label_gt_depth_matches_filtered_gt` | for each query carrying the label, its partition truth is as deep as its filtered truth |
| `label_gt_matches_filtered_gt` | and, in the default profile's positions, names the same base vectors but for a boundary tie |
| `label_base_payload_matches` | each partition base vector is the base vector it stands for, bit for bit |
| `label_query_payload_matches` | and likewise each partition query |

A partition holds the queries carrying its label, or the whole query
set when no query carries it or the dataset was partitioned without
predicates; either is read as it is, and any other count fails.

A difference between a partition's truth and the filtered truth is
allowed only as a tie at the depth boundary, and the tie is verified by
recomputing the distance from the vectors. A label no query selects is
reported in the summary and is not a failure.

## Options

{}
"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();
        let dataset_dir = match options.get("directory") {
            Some(dir) => {
                let dir = Path::new(dir);
                if dir.is_absolute() { dir.to_path_buf() } else { ctx.workspace.join(dir) }
            }
            None => ctx.workspace.clone(),
        };
        let tie_tolerance = match options.parse_or("tie-tolerance", DEFAULT_TIE_TOLERANCE) {
            Ok(t) if t >= 0.0 => t,
            Ok(t) => return error_result(format!("tie-tolerance {t} is negative"), start),
            Err(e) => return error_result(e, start),
        };
        let all = match options.parse_or("all", false) {
            Ok(all) => all,
            Err(e) => return error_result(e, start),
        };

        // One bar per pass, replaced as the audit moves to the next.
        let ui = ctx.ui.clone();
        let mut bar: Option<(String, veks_core::ui::ProgressHandle)> = None;
        let mut progress = |label: &str, done: u64, total: u64| {
            if bar.as_ref().is_none_or(|(current, _)| current != label) {
                if let Some((_, finished)) = bar.take() {
                    finished.finish();
                }
                bar = Some((label.to_string(), ui.bar_with_unit(total, label, "rows")));
            }
            if let Some((_, handle)) = &bar {
                handle.set_position(done);
            }
        };
        let only = options.get("profile").map(str::to_string);
        let only_indices = options.get("indices").map(|p| {
            let p = Path::new(p);
            if p.is_absolute() { p.to_path_buf() } else { ctx.workspace.join(p) }
        });
        if only_indices.is_some() && only.is_none() {
            return error_result("`indices` names one partition's ground truth and needs `profile` to say which", start);
        }
        // A partition's ground truth is what the audit compares. Run for
        // one partition whose truth is not there, it would pass having
        // compared nothing, so that is refused, not passed.
        if let Some(profile) = &only {
            let present = match &only_indices {
                Some(path) => path.exists(),
                None => vectordata::dataset::DatasetConfig::load(&dataset_dir.join("dataset.yaml"))
                    .ok()
                    .and_then(|config| config.profile(profile).map(|p| p.views.contains_key("neighbor_indices")))
                    .unwrap_or(false),
            };
            if !present {
                return error_result(
                    match &only_indices {
                        Some(path) => format!(
                            "the ground truth of partition profile '{profile}' is not at {}; it must be \
                             computed before the partition can be audited",
                            path.display()
                        ),
                        None => format!(
                            "partition profile '{profile}' declares no neighbor_indices; its ground truth \
                             must be computed before it can be audited, or named with `indices`"
                        ),
                    },
                    start,
                );
            }
        }
        let audited = audit_label_dataset(
            &dataset_dir,
            AuditOptions { fail_fast: !all, tie_tolerance, only, only_indices },
            &mut progress,
        );
        if let Some((_, finished)) = bar.take() {
            finished.finish();
        }
        let report = match audited {
            Ok(report) => report,
            Err(e) => return error_result(e, start),
        };

        for failure in &report.failures {
            ctx.ui.log(&format!("  FAILED {failure}"));
        }
        if !report.unselected.is_empty() {
            let labels: Vec<String> = report.unselected.iter().map(u64::to_string).collect();
            ctx.ui.log(&format!("  note: no query selects label(s) {}", labels.join(", ")));
        }
        let summary = format!(
            "{} partition profile(s) ({} sharing the whole query set), {} queries compared with the filtered \
             ground truth, {} differing only by a verified boundary tie",
            report.partitions, report.shared, report.compared, report.tied
        );
        if report.passed() {
            ctx.ui.log(&format!("  label audit passed: {summary}"));
            CommandResult { status: Status::Ok, message: summary, produced: vec![], elapsed: start.elapsed() }
        } else {
            let first = &report.failures[0];
            error_result(
                if report.failures.len() == 1 {
                    first.to_string()
                } else {
                    format!("{} inconsistencies; the first: {first}", report.failures.len())
                },
                start,
            )
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "directory".into(),
                type_name: "Path".into(),
                required: false,
                default: None,
                description: "Dataset directory (default: the workspace)".into(),
                extended_description: None,
                role: OptionRole::Input,
            },
            OptionDesc {
                name: "profile".into(),
                type_name: "String".into(),
                required: false,
                default: None,
                description: "Audit this one partition profile against the default profile (default: every partition)".into(),
                extended_description: Some(
                    "What a pipeline runs for each partition once its ground truth is computed. The \
                     partition must declare its neighbor_indices; one that does not is refused, since \
                     an audit that compared no ground truth would pass having checked nothing."
                        .into(),
                ),
                role: OptionRole::Config,
            },
            OptionDesc {
                name: "indices".into(),
                type_name: "Path".into(),
                required: false,
                default: None,
                description: "With `profile`: that partition's ground truth, when its profile does not declare it yet".into(),
                extended_description: Some(
                    "A pipeline computes a partition's ground truth before the profile declares it; \
                     this names the file."
                        .into(),
                ),
                role: OptionRole::Input,
            },
            OptionDesc {
                name: "all".into(),
                type_name: "bool".into(),
                required: false,
                default: Some("false".into()),
                description: "Run every check and report each one's first failure per profile, instead of stopping at the first".into(),
                extended_description: None,
                role: OptionRole::Config,
            },
            OptionDesc {
                name: "tie-tolerance".into(),
                type_name: "float".into(),
                required: false,
                default: Some(DEFAULT_TIE_TOLERANCE.to_string()),
                description: "How far a recomputed distance may be from the stored depth boundary and still be a tie, relative".into(),
                extended_description: Some(
                    "A distance d ties a boundary b when |d - b| <= t * (|b| + 1). Stored distances are \
                     32-bit sums in the kernel's accumulation order; the recomputation is a 64-bit sum."
                        .into(),
                ),
                role: OptionRole::Config,
            },
        ]
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        crate::pipeline::command::manifest_from_keys(step_id, self.command_path(), options, &["indices"], &[])
    }
}
