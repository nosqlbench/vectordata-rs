// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `analyze predicate-forms` — enumerate the shapes a predicate facet holds.
//!
//! A system under test declares indexes against predicate *forms*, not
//! predicates: `topic_l3 = ? AND citation_percentile >= ?` needs the same
//! indexes whatever the literals are. This command decodes every
//! predicate, abstracts its literals, canonicalises conjunct order, and
//! reports the distinct forms with their counts, the fields each form
//! touches and how (equality, range, set, pattern), and the grammar
//! space actually used: depth, arity, conjunction and operator kinds.
//! With the `families` namespace present, forms are attributed to the
//! families that produced them; with evaluation indices, each form
//! carries its realised selectivity range.

use std::path::PathBuf;
use std::time::Instant;

use slabtastic::SlabReader;
use vectordata::predicate_forms::{FormCensus, PredicateForm};
pub use vectordata::predicate_forms::{FormClasses, form_of};
use veks_core::formats::pnode::PNode;

use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options,
    Status, StreamContext, render_options_table,
};

use super::compute_prefiltered_knn::PredicateIndices;
use super::verify_predicate_strata::{read_mnodes, text};

/// Pipeline command: enumerate the distinct literal-abstracted predicate forms in a predicate facet.
pub struct AnalyzePredicateFormsOp;

/// Creates a boxed [`AnalyzePredicateFormsOp`]; registered as the `analyze predicate-forms` command.
pub fn factory() -> Box<dyn CommandOp> {
    Box::new(AnalyzePredicateFormsOp)
}

impl CommandOp for AnalyzePredicateFormsOp {
    fn command_path(&self) -> &str {
        "analyze predicate-forms"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_ANALYZE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag {
        &crate::pipeline::command::LVL_PRIMARY
    }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Enumerate the predicate forms a facet holds, with the indexes each needs".into(),
            body: format!(
                r#"# analyze predicate-forms

Decode every predicate in a facet, abstract its literals, and report
the distinct forms present: `topic_l3 = ? AND citation_percentile >= ?`
is one form however many predicates instantiate it. Conjunct order is
canonicalised, so `A AND B` and `B AND A` are the same form.

Each form is listed with its **shape key** — the canonical, stable
name a consumer prepares one statement under and labels its
measurements with (`citation_percentile.range_topic_l3.eq`), and the
value of the `form` attribute on a uniform profile. A form that is not
a flat conjunction of named-field comparisons has no key, and says why.

For each form: how many predicates take it, which fields it touches and
by what access — equality, inequality, range, set membership, pattern —
and, when `--metadata-indices` is given, the realised selectivity range
of its predicates. The field × access table that follows is the index
declaration a system under test needs to serve the whole facet.

When the facet carries a `families` namespace (a stratified facet), each
form is attributed to the families that produced it.

## Options

{}
"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let predicates_path = match options.require("predicates") {
            Ok(s) => resolve(s, &ctx.workspace),
            Err(e) => return error_result(e, start),
        };
        let indices_path = options.get("metadata-indices").map(|s| resolve(s, &ctx.workspace));
        let metadata_path = options.get("metadata").map(|s| resolve(s, &ctx.workspace));

        let pred_reader = match SlabReader::open(&predicates_path) {
            Ok(r) => r,
            Err(e) => {
                return error_result(
                    format!("open predicates {}: {}", predicates_path.display(), e),
                    start,
                )
            }
        };
        let n_preds = pred_reader.total_records() as usize;

        let indices = match &indices_path {
            Some(p) => match PredicateIndices::open(p) {
                Ok(r) => Some(r),
                Err(e) => {
                    return error_result(
                        format!("open metadata-indices {}: {}", p.display(), e),
                        start,
                    )
                }
            },
            None => None,
        };
        let metadata_total: u64 = metadata_path
            .as_ref()
            .and_then(|p| SlabReader::open(p).ok().map(|r| r.total_records()))
            .unwrap_or(0);

        // Families are optional: a plain predicate facet has none, a
        // stratified one has one record per predicate.
        let families: Option<Vec<String>> = read_mnodes(
            &predicates_path,
            Some(vectordata::metadata_schema::FAMILIES_NAMESPACE),
        )
        .ok()
        .filter(|f| f.len() == n_preds)
        .map(|f| f.iter().map(|m| text(m, "family").unwrap_or_default()).collect());

        let mut census = FormCensus::new();
        for i in 0..n_preds {
            let pnode = match pred_reader.get(i as i64) {
                Ok(bytes) => match PNode::from_bytes_named(&bytes) {
                    Ok(p) => p,
                    Err(e) => {
                        return error_result(format!("decode predicate at ordinal {i}: {e}"), start)
                    }
                },
                Err(e) => return error_result(format!("read predicate at ordinal {i}: {e}"), start),
            };
            let selectivity = match &indices {
                Some(idx) => match idx.get_ordinals(i) {
                    Ok(ords) if metadata_total > 0 => Some(ords.len() as f64 / metadata_total as f64),
                    Ok(_) => None,
                    Err(e) => {
                        return error_result(format!("read indices for predicate {i}: {e}"), start)
                    }
                },
                None => None,
            };
            census.record(&pnode, families.as_ref().map(|f| f[i].as_str()), selectivity);
        }

        let census = census.sorted();
        render(ctx, &census, n_preds, families.is_some(), metadata_total > 0);

        CommandResult {
            status: Status::Ok,
            message: format!(
                "{} predicates take {} distinct forms over {} fields",
                n_preds,
                census.forms().len(),
                census.fields().len()
            ),
            produced: vec![],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            opt(
                "predicates",
                "Path",
                true,
                None,
                "Predicate slab (PNode records; a `families` namespace, if present, attributes forms)",
                OptionRole::Input,
            ),
            opt(
                "metadata-indices",
                "Path",
                false,
                None,
                "Per-predicate matching ordinals, as produced by `compute evaluate-predicates`; adds each form's selectivity range",
                OptionRole::Input,
            ),
            opt(
                "metadata",
                "Path",
                false,
                None,
                "Metadata slab — the record count that turns match counts into selectivities",
                OptionRole::Input,
            ),
        ]
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        crate::pipeline::command::manifest_from_keys(
            step_id,
            self.command_path(),
            options,
            &["predicates", "metadata-indices", "metadata"],
            &[],
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Forms
// ─────────────────────────────────────────────────────────────────────────────

// The census itself — forms, accesses, the grammar space — is the
// library's (`vectordata::predicate_forms`). This command reads a facet
// into it, adds each predicate's realised selectivity, and reports it.

/// Census a predicate facet for its structural class (PS-23), the way
/// `analyze predicate-forms` does, without the report.
pub fn facet_form_classes(path: &std::path::Path) -> Result<FormClasses, String> {
    let reader = SlabReader::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let n = reader.total_records() as usize;
    let mut census = FormCensus::new();
    for i in 0..n {
        let bytes = reader
            .get(i as i64)
            .map_err(|e| format!("read predicate {i} of {}: {e}", path.display()))?;
        let node = PNode::from_bytes_named(&bytes)
            .map_err(|e| format!("decode predicate {i} of {}: {e}", path.display()))?;
        census.record(&node, None, None);
    }
    Ok(census.classes())
}

// ─────────────────────────────────────────────────────────────────────────────
// Rendering
// ─────────────────────────────────────────────────────────────────────────────

fn render(ctx: &mut StreamContext, census: &FormCensus, n_preds: usize, with_families: bool, with_sel: bool) {
    let say = |ctx: &mut StreamContext, line: String| ctx.ui.log(&line);

    say(ctx, format!("predicate forms — {n_preds} predicates, {} distinct forms", census.forms().len()));
    say(ctx, String::new());
    say(ctx, "grammar space used".into());
    say(ctx, format!("  fields:      {}", census.fields().len()));
    say(ctx, format!("  max depth:   {}   max leaves per predicate: {}", census.max_depth(), census.max_leaves()));
    let junctions: Vec<String> = census.junctions().iter().map(|(k, n)| format!("{k}×{n}")).collect();
    say(ctx, format!("  junctions:   {}", if junctions.is_empty() { "none (every predicate is a single leaf)".to_string() } else { junctions.join("  ") }));
    let ops: Vec<String> = census.operators().iter().map(|(k, n)| format!("{k}×{n}")).collect();
    say(ctx, format!("  operators:   {}", ops.join("  ")));
    say(ctx, String::new());

    let mut forms: Vec<&PredicateForm> = census.forms().iter().collect();
    forms.sort_by(|a, b| b.count().cmp(&a.count()).then(a.form().cmp(b.form())));
    let width = forms.iter().map(|f| f.form().len()).max().unwrap_or(4).max(4);
    let sel_head = if with_sel { "   selectivity min / median / max" } else { "" };
    say(ctx, format!("{:<width$}   {:>7}  {:>6}{sel_head}", "form", "count", "share", width = width));
    for stats in &forms {
        let form = stats.form();
        let share = 100.0 * stats.count() as f64 / n_preds.max(1) as f64;
        let mut line = format!("{:<width$}   {:>7}  {:>5.1}%", form, stats.count(), share, width = width);
        if with_sel && !stats.selectivities().is_empty() {
            let mut s = stats.selectivities().to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            line.push_str(&format!(
                "   {:.2e} / {:.2e} / {:.2e}",
                s[0],
                s[s.len() / 2],
                s[s.len() - 1]
            ));
        }
        say(ctx, line);
        match (stats.key(), stats.unkeyed()) {
            (Some(key), _) => say(ctx, format!("{:<width$}   key: {key}", "", width = width)),
            (None, Some(why)) => say(ctx, format!("{:<width$}   key: none — {why}", "", width = width)),
            (None, None) => {}
        }
        if with_families && !stats.families().is_empty() {
            let fams: Vec<String> = stats.families().iter().map(|(f, n)| format!("{f}×{n}")).collect();
            say(ctx, format!("{:<width$}   families: {}", "", fams.join(", "), width = width));
        }
    }
    say(ctx, String::new());

    say(ctx, "index needs — predicates touching each field by access".into());
    let needs = census.index_needs();
    let fw = needs.keys().map(|(f, _)| f.len()).max().unwrap_or(5).max(5);
    say(ctx, format!("  {:<fw$}  {:<10}  {:>7}", "field", "access", "preds", fw = fw));
    for ((field, access), n) in &needs {
        say(ctx, format!("  {:<fw$}  {:<10}  {:>7}", field, access.label(), n, fw = fw));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn resolve(s: &str, workspace: &std::path::Path) -> PathBuf {
    let p = PathBuf::from(s);
    if p.is_absolute() { p } else { workspace.join(p) }
}

fn opt(name: &str, type_name: &str, required: bool, default: Option<&str>, description: &str, role: OptionRole) -> OptionDesc {
    OptionDesc {
        name: name.to_string(),
        type_name: type_name.to_string(),
        required,
        default: default.map(|s| s.to_string()),
        description: description.to_string(),
        extended_description: None,
        role,
    }
}

fn error_result(message: String, start: Instant) -> CommandResult {
    CommandResult {
        status: Status::Error,
        message,
        produced: vec![],
        elapsed: start.elapsed(),
    }
}
