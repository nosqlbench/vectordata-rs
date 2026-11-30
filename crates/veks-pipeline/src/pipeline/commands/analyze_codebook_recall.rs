// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Pipeline command: what a k-means codebook is worth to a vector
//! search, by trainer.
//!
//! Trains a codebook on the base vectors with each trainer asked for
//! (e-means, Lloyd), from the same initial centroids; files the base
//! under each codebook as an inverted file; answers every query at a
//! range of probe counts; and reports, against the dataset's exact
//! ground truth, the recall each codebook gives and how much of the
//! base it scans to give it. The training and the search are
//! [`veks_cluster`]'s; this command reads the dataset and prints the
//! report.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use veks_cluster::{ClusterError, Clustering, EmeansConfig, InvertedFile, LloydConfig, ProbeRecall, Recipe};

use super::source_window::{resolve_source, resolve_window};
use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options, ResourceDesc, Status,
    StreamContext, render_options_table,
};

/// Rows read per bulk read while loading a vector file.
const LOAD_ROWS: usize = 8192;

/// Probe counts measured when none are asked for.
const DEFAULT_PROBES: &str = "1,2,4,8,16,32,64";

/// Neighbours scored per query when none are asked for, as far as the
/// ground truth holds that many.
const DEFAULT_NEIGHBORS: usize = 10;

/// A codebook trainer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Trainer {
    /// [`veks_cluster::emeans`].
    Emeans,
    /// [`veks_cluster::lloyd`].
    Lloyd,
}

impl Trainer {
    fn name(self) -> &'static str {
        match self {
            Self::Emeans => "emeans",
            Self::Lloyd => "lloyd",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name.trim().to_lowercase().replace('-', "").as_str() {
            "emeans" => Some(Self::Emeans),
            "lloyd" => Some(Self::Lloyd),
            _ => None,
        }
    }
}

/// What a measurement is asked for, once its options are read against
/// the data.
#[derive(Debug, Clone, PartialEq)]
struct Plan {
    trainers: Vec<Trainer>,
    clusters: usize,
    neighbors: usize,
    probes: Vec<usize>,
    epochs: f64,
    lloyd_iterations: usize,
    seed: u64,
}

/// One trainer's codebook, measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct TrainerReport {
    trainer: Trainer,
    /// Passes over the base the trainer made.
    passes: usize,
    /// Updates per pass, for e-means; 1 for Lloyd.
    updates: usize,
    train_seconds: f64,
    /// Mean squared distance from a base vector to its centroid.
    mse: f64,
    /// `k · Σ size² / n²` over the inverted lists.
    imbalance: f64,
    /// Lists left empty.
    empty_lists: usize,
    /// Clusters revived by a split during training.
    splits: usize,
    recall: Vec<ProbeReport>,
}

/// One probe count's measurement.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct ProbeReport {
    probes: usize,
    recall: f64,
    /// The mean fraction of the base scanned per query.
    scanned: f64,
}

/// The whole report.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct Report {
    base_count: usize,
    dim: usize,
    query_count: usize,
    clusters: usize,
    neighbors: usize,
    seed: u64,
    trainers: Vec<TrainerReport>,
}

/// What a measurement is doing, for the caller's progress display.
enum Phase<'a> {
    /// A phase of `total` units begins.
    Begin { label: String, total: u64, unit: &'a str },
    /// The current phase is at `done` units.
    At(u64),
    /// The current phase is over.
    End,
}

/// Pipeline command: codebook recall by trainer.
pub struct AnalyzeCodebookRecallOp;

/// Creates a boxed [`AnalyzeCodebookRecallOp`]; registered as the
/// `analyze codebook-recall` command.
pub fn factory() -> Box<dyn CommandOp> {
    Box::new(AnalyzeCodebookRecallOp)
}

impl CommandOp for AnalyzeCodebookRecallOp {
    fn command_path(&self) -> &str {
        "analyze codebook-recall"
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
            summary: "Report the search recall of k-means codebooks trained by e-means and Lloyd".into(),
            body: format!(
                "# analyze codebook-recall\n\n\
                Report the search recall of k-means codebooks, by trainer.\n\n\
                ## Description\n\n\
                A codebook — `clusters` centroids standing for the base vectors — is what an \
                inverted-file index is built on. This command trains one with each trainer asked \
                for, from the same initial centroids, and measures what each is worth to a search:\n\n\
                1. **Train** a codebook on the base vectors: `emeans` (mini-batch k-means with a \
                moving average, `epochs` passes) and `lloyd` (full-batch, `lloyd-iterations` passes).\n\
                2. **File** every base vector under its nearest centroid.\n\
                3. **Search**: for each query, scan only the lists of the `probes` centroids nearest \
                it and keep the `neighbors` nearest vectors found.\n\
                4. **Score** against the ground truth in `indices`: the fraction of each query's true \
                nearest neighbours the search returned (recall), and the fraction of the base it \
                scanned to find them.\n\n\
                The report has a row per trainer — passes, training time, mean squared error, list \
                imbalance, empty lists, splits — and a row per probe count with each trainer's recall \
                and scanned fraction. Equal recall at equal scanned fraction in less training time is \
                the better trainer.\n\n\
                ## Distance\n\n\
                Training and search are by squared L2. The ground truth must rank by L2 too: indices \
                computed with L2, or with cosine or dot product over normalized vectors, which rank \
                the same. Ground truth from another ranking measures the disagreement between the \
                two metrics, not the codebook.\n\n\
                ## Inputs\n\n\
                Base and query vectors of any element type that reads exactly as f32 (f32, f16, bf16 \
                and the 8- and 16-bit integers). A base may be a window of a file — \
                `base.fvecs[0..10M)`, or `range` — as a sized profile's is; ground-truth ordinals \
                then count from the window's start. The whole base is held in memory as f32, so this \
                is a command for a base that fits: give it a profile sized to the machine.\n\n\
                ## Options\n\n{}",
                render_options_table(&options)
            ),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "mem".into(), description: "The base and query vectors as f32, and the inverted lists".into(), adjustable: false },
            ResourceDesc { name: "threads".into(), description: "Assignment and search across cores".into(), adjustable: true },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();
        let fail = |message: String| error_result(message, start);

        // A base or query may carry a window (`base.fvecs[0..10M)`), as a
        // sized profile's does; `range` narrows the base further.
        let source = |name: &str| options.require(name).and_then(|s| resolve_source(s, &ctx.workspace));
        let (base_source, query_source, indices_path) = match (
            source("base"),
            source("query"),
            options.require("indices").map(|s| resolve_path(s, &ctx.workspace)),
        ) {
            (Ok(b), Ok(q), Ok(i)) => (b, q, i),
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => return fail(e),
        };
        let base_window = resolve_window(base_source.window, options.get("range"));
        let (base_path, query_path) = (base_source.path, query_source.path);
        let output_path = options.get("output").map(|s| resolve_path(s, &ctx.workspace));

        let threads = ctx.governor.current_or("threads", ctx.threads as u64) as usize;
        let pool = match rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build() {
            Ok(pool) => pool,
            Err(e) => return fail(format!("thread pool: {e}")),
        };

        let (base, dim) = match load_f32(&base_path, base_window, "base vectors", &ctx.ui) {
            Ok(loaded) => loaded,
            Err(e) => return fail(e),
        };
        let (queries, query_dim) = match load_f32(&query_path, query_source.window, "query vectors", &ctx.ui) {
            Ok(loaded) => loaded,
            Err(e) => return fail(e),
        };
        if query_dim != dim {
            return fail(format!(
                "query vectors have {query_dim} dimensions and base vectors {dim}: {} against {}",
                query_path.display(),
                base_path.display()
            ));
        }
        let base_count = base.len() / dim;
        let query_count = queries.len() / dim;
        let (truth, width) = match load_truth(&indices_path, query_count, base_count) {
            Ok(loaded) => loaded,
            Err(e) => return fail(e),
        };
        let plan = match plan_from(options, base_count, width) {
            Ok(plan) => plan,
            Err(e) => return fail(e),
        };

        ctx.ui.log(&format!(
            "codebook-recall: {base_count} base x {dim}, {query_count} queries, recall@{}, {} lists, L2, {threads} threads",
            plan.neighbors, plan.clusters
        ));

        let ui = &ctx.ui;
        let mut bar: Option<veks_core::ui::ProgressHandle> = None;
        let measured = pool.install(|| {
            measure(&base, dim, &queries, &truth, width, &plan, &mut |phase| match phase {
                Phase::Begin { label, total, unit } => bar = Some(ui.bar_with_unit(total, label, unit)),
                Phase::At(done) => {
                    if let Some(bar) = &bar {
                        bar.set_position(done);
                    }
                }
                Phase::End => {
                    if let Some(bar) = bar.take() {
                        bar.finish();
                    }
                }
            })
        });
        let report = match measured {
            Ok(report) => report,
            Err(e) => return fail(e),
        };

        for line in render(&report) {
            ctx.ui.log(&line);
        }

        let mut produced = Vec::new();
        if let Some(out) = output_path {
            if let Some(parent) = out.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                return fail(format!("creating {}: {e}", parent.display()));
            }
            let json = match serde_json::to_string_pretty(&report) {
                Ok(json) => json,
                Err(e) => return fail(format!("encoding the report: {e}")),
            };
            if let Err(e) = std::fs::write(&out, json) {
                return fail(format!("writing {}: {e}", out.display()));
            }
            produced.push(out);
        }

        CommandResult { status: Status::Ok, message: summary(&report), produced, elapsed: start.elapsed() }
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        let output_keys: Vec<&str> = if options.get("output").is_some() { vec!["output"] } else { vec![] };
        crate::pipeline::command::manifest_from_keys(
            step_id,
            self.command_path(),
            options,
            &["base", "query", "indices"],
            &output_keys,
        )
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        let option = |name: &str, type_name: &str, required: bool, default: Option<&str>, description: &str, role| OptionDesc {
            name: name.to_string(),
            type_name: type_name.to_string(),
            required,
            default: default.map(str::to_string),
            description: description.to_string(),
            extended_description: None,
            role,
        };
        vec![
            option(
                "base",
                "Path",
                true,
                None,
                "Base vectors: any element type that reads exactly as f32. May carry a window, `base.fvecs[0..10M)`",
                OptionRole::Input,
            ),
            option("query", "Path", true, None, "Query vectors, of the base's dimension; may carry a window", OptionRole::Input),
            option(
                "range",
                "String",
                false,
                None,
                "Window of the base to measure, `[0..N)`: intersected with a window the base path carries. Ground-truth ordinals count from the window's start",
                OptionRole::Config,
            ),
            option(
                "indices",
                "Path",
                true,
                None,
                "Exact ground-truth neighbour ordinals into the base, one record per query, nearest first, ranked by L2",
                OptionRole::Input,
            ),
            option("output", "Path", false, None, "Write the report as JSON as well as printing it", OptionRole::Output),
            option(
                "clusters",
                "int",
                false,
                None,
                "Centroids in each codebook, and so lists in each index: 2 to one per 8 base vectors. Unset, 4·√n for n base vectors",
                OptionRole::Config,
            ),
            option(
                "neighbors",
                "int",
                false,
                None,
                "Neighbours scored per query (recall@neighbors), at most what the ground truth holds. Unset, 10, or all the ground truth holds when that is fewer",
                OptionRole::Config,
            ),
            option(
                "probes",
                "list",
                false,
                Some(DEFAULT_PROBES),
                "Comma-separated probe counts: lists scanned per query. A count above `clusters` scans every list",
                OptionRole::Config,
            ),
            option("trainers", "list", false, Some("emeans,lloyd"), "Comma-separated trainers to measure: emeans, lloyd", OptionRole::Config),
            option("epochs", "float", false, Some("2"), "e-means epoch budget; fractions are honoured", OptionRole::Config),
            option("lloyd-iterations", "int", false, Some("25"), "Lloyd full passes", OptionRole::Config),
            option(
                "seed",
                "int",
                false,
                Some("1234"),
                "Seed of the initial centroids, shared by the trainers, and of e-means' row orders",
                OptionRole::Config,
            ),
        ]
    }
}

/// Read a measurement's options against a base of `base_count` vectors
/// and ground truth `width` neighbours wide.
fn plan_from(options: &Options, base_count: usize, width: usize) -> Result<Plan, String> {
    let trainers = options
        .get("trainers")
        .unwrap_or("emeans,lloyd")
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| Trainer::parse(s).ok_or_else(|| format!("unknown trainer '{}': use emeans, lloyd", s.trim())))
        .collect::<Result<Vec<_>, _>>()?;
    let mut distinct: Vec<Trainer> = Vec::new();
    for trainer in trainers {
        if !distinct.contains(&trainer) {
            distinct.push(trainer);
        }
    }
    if distinct.is_empty() {
        return Err("no trainer to measure: use emeans, lloyd".into());
    }

    let most = base_count / 8;
    if most < 2 {
        return Err(format!("{base_count} base vectors are too few to cluster: at least 16 are needed"));
    }
    let clusters = match options.parse_opt::<usize>("clusters")? {
        Some(k) if (2..=most).contains(&k) => k,
        Some(k) => return Err(format!("clusters={k} is outside 2 to {most}, one per 8 of {base_count} base vectors")),
        None => ((4.0 * (base_count as f64).sqrt()).round() as usize).clamp(2, most),
    };
    let neighbors = match options.parse_opt::<usize>("neighbors")? {
        Some(k) if (1..=width).contains(&k) => k,
        Some(k) => return Err(format!("neighbors={k} is outside 1 to {width}, what the ground truth holds per query")),
        None => DEFAULT_NEIGHBORS.min(width),
    };
    let mut probes = options
        .get("probes")
        .unwrap_or(DEFAULT_PROBES)
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| match s.trim().parse::<usize>() {
            Ok(p) if p >= 1 => Ok(p.min(clusters)),
            _ => Err(format!("probe count '{}' is not a whole number of at least 1", s.trim())),
        })
        .collect::<Result<Vec<_>, _>>()?;
    probes.sort_unstable();
    probes.dedup();
    if probes.is_empty() {
        return Err("no probe count to measure".into());
    }
    let epochs = options.parse_opt::<f64>("epochs")?.unwrap_or(2.0);
    if !(epochs.is_finite() && epochs > 0.0) {
        return Err(format!("epochs={epochs} reads nothing"));
    }
    let lloyd_iterations = options.parse_opt::<usize>("lloyd-iterations")?.unwrap_or(25);
    if lloyd_iterations == 0 {
        return Err("lloyd-iterations=0 trains nothing".into());
    }
    let seed = options.parse_opt::<u64>("seed")?.unwrap_or(1234);
    Ok(Plan { trainers: distinct, clusters, neighbors, probes, epochs, lloyd_iterations, seed })
}

/// Train, file, search and score under `plan`. `truth` holds `width`
/// true neighbour ordinals per query. `phase` is told what is running.
fn measure(
    base: &[f32],
    dim: usize,
    queries: &[f32],
    truth: &[u32],
    width: usize,
    plan: &Plan,
    phase: &mut dyn FnMut(Phase<'_>),
) -> Result<Report, String> {
    let base_count = base.len() / dim;
    let query_count = queries.len() / dim;
    let mut trainers = Vec::with_capacity(plan.trainers.len());
    for &trainer in &plan.trainers {
        let started = Instant::now();
        let (found, updates): (Clustering, usize) = match trainer {
            Trainer::Emeans => {
                let config = EmeansConfig { epochs: plan.epochs, seed: plan.seed, ..EmeansConfig::new(plan.clusters) };
                let recipe = Recipe::resolve(base_count, dim, &config).map_err(|e| format!("emeans: {e}"))?;
                phase(Phase::Begin {
                    label: format!("emeans: training {} centroids (batch {})", plan.clusters, recipe.batch_size),
                    total: recipe.total_steps as u64,
                    unit: "updates",
                });
                let found = veks_cluster::emeans(base, dim, &config, &mut |p| {
                    phase(Phase::At(p.step as u64));
                    true
                });
                (found.map_err(trainer_error(trainer))?, base_count.div_ceil(recipe.batch_size))
            }
            Trainer::Lloyd => {
                let config = LloydConfig { k: plan.clusters, iterations: plan.lloyd_iterations, seed: plan.seed };
                phase(Phase::Begin {
                    label: format!("lloyd: training {} centroids", plan.clusters),
                    total: plan.lloyd_iterations as u64,
                    unit: "iterations",
                });
                let found = veks_cluster::lloyd(base, dim, &config, &mut |p| {
                    phase(Phase::At(p.step as u64));
                    true
                });
                (found.map_err(trainer_error(trainer))?, 1)
            }
        };
        let train_seconds = started.elapsed().as_secs_f64();
        phase(Phase::End);

        phase(Phase::Begin { label: format!("{}: filing base vectors", trainer.name()), total: base_count as u64, unit: "vectors" });
        let index = InvertedFile::build_reporting(base, dim, &found.centroids, &mut |filed| {
            phase(Phase::At(filed as u64));
            true
        })
        .ok_or("filing was stopped")?;
        phase(Phase::End);

        phase(Phase::Begin { label: format!("{}: searching", trainer.name()), total: query_count as u64, unit: "queries" });
        let recall = veks_cluster::recall_at_probes(&index, base, queries, truth, width, plan.neighbors, &plan.probes, &mut |done| {
            phase(Phase::At(done as u64));
            true
        })
        .ok_or("the search was stopped")?;
        phase(Phase::End);

        trainers.push(TrainerReport {
            trainer,
            passes: found.passes.len(),
            updates,
            train_seconds,
            mse: index.objective() / base_count as f64,
            imbalance: index.imbalance(),
            empty_lists: index.lists().iter().filter(|l| l.is_empty()).count(),
            splits: found.passes.iter().map(|p| p.splits).sum(),
            recall: recall.into_iter().map(|ProbeRecall { probes, recall, scanned }| ProbeReport { probes, recall, scanned }).collect(),
        });
    }
    Ok(Report { base_count, dim, query_count, clusters: plan.clusters, neighbors: plan.neighbors, seed: plan.seed, trainers })
}

fn trainer_error(trainer: Trainer) -> impl Fn(ClusterError) -> String {
    move |e| format!("{}: {e}", trainer.name())
}

/// The report as lines: a table of trainers, then a table of probe
/// counts with each trainer's recall and scanned fraction.
fn render(report: &Report) -> Vec<String> {
    let mut lines = vec![String::new()];
    lines.push(format!(
        "  {:<8} {:>6} {:>9} {:>14} {:>10} {:>6} {:>7}",
        "trainer", "passes", "train", "mse", "imbalance", "empty", "splits"
    ));
    for t in &report.trainers {
        lines.push(format!(
            "  {:<8} {:>6} {:>8.2}s {:>14.6} {:>10.3} {:>6} {:>7}",
            t.trainer.name(),
            t.passes,
            t.train_seconds,
            t.mse,
            t.imbalance,
            t.empty_lists,
            t.splits
        ));
    }
    lines.push(String::new());
    let mut header = format!("  {:>6}", "probes");
    for t in &report.trainers {
        header.push_str(&format!(" {:>16} {:>9}", format!("{} recall@{}", t.trainer.name(), report.neighbors), "scanned"));
    }
    lines.push(header);
    let rows = report.trainers.first().map_or(0, |t| t.recall.len());
    for row in 0..rows {
        let mut line = format!("  {:>6}", report.trainers[0].recall[row].probes);
        for t in &report.trainers {
            let at = &t.recall[row];
            line.push_str(&format!(" {:>16.4} {:>8.3}%", at.recall, at.scanned * 100.0));
        }
        lines.push(line);
    }
    lines.push(String::new());
    lines
}

/// One line for the command's result: each trainer's training time and
/// its recall at the largest probe count that scans under a tenth of
/// the base, or at the smallest count when none does.
fn summary(report: &Report) -> String {
    let Some(first) = report.trainers.first() else {
        return "no trainer measured".into();
    };
    let row = first.recall.iter().rposition(|p| p.scanned < 0.1).unwrap_or(0);
    let parts: Vec<String> = report
        .trainers
        .iter()
        .map(|t| format!("{} {:.4} (trained in {:.2}s)", t.trainer.name(), t.recall[row].recall, t.train_seconds))
        .collect();
    format!(
        "recall@{} at {} of {} lists: {}",
        report.neighbors,
        first.recall[row].probes,
        report.clusters,
        parts.join(", ")
    )
}

/// The vectors of the file at `path` — all of them, or those in
/// `window`, clamped to the file — as f32, row-major, with their
/// dimension, reporting progress under `what`.
fn load_f32(
    path: &Path,
    window: Option<(usize, usize)>,
    what: &str,
    ui: &veks_core::ui::UiHandle,
) -> Result<(Vec<f32>, usize), String> {
    let reader = vectordata::io::open_vec_as::<f32>(&path.to_string_lossy())
        .map_err(|e| format!("failed to open {what} {}: {e}", path.display()))?;
    let (held, dim) = (reader.count(), reader.dim());
    let (first, end) = match window {
        Some((start, end)) => (start.min(held), end.min(held)),
        None => (0, held),
    };
    let count = end.saturating_sub(first);
    if count == 0 || dim == 0 {
        return Err(match window {
            Some((start, end)) => format!("{what} {} hold no vectors in [{start}..{end}): the file has {held}", path.display()),
            None => format!("{what} {} hold no vectors", path.display()),
        });
    }
    let bar = ui.bar_with_unit(count as u64, format!("loading {what}"), "vectors");
    let mut rows = vec![0.0f32; count * dim];
    let mut at = 0usize;
    while at < count {
        let take = LOAD_ROWS.min(count - at);
        let read = reader
            .read_into(first + at, &mut rows[at * dim..(at + take) * dim])
            .map_err(|e| format!("reading {what} {} at vector {}: {e}", path.display(), first + at))?;
        if read == 0 {
            return Err(format!("{what} {} ended at vector {} of {held}", path.display(), first + at));
        }
        at += read;
        bar.set_position(at as u64);
    }
    bar.finish();
    Ok((rows, dim))
}

/// The ground truth at `path`: `width` neighbour ordinals for each of
/// `query_count` queries, every one a base ordinal.
fn load_truth(path: &Path, query_count: usize, base_count: usize) -> Result<(Vec<u32>, usize), String> {
    let reader = vectordata::io::open_vec_as::<i64>(&path.to_string_lossy())
        .map_err(|e| format!("failed to open ground truth {}: {e}", path.display()))?;
    let (count, width) = (reader.count(), reader.dim());
    if width == 0 {
        return Err(format!("ground truth {} holds no neighbours", path.display()));
    }
    if count != query_count {
        return Err(format!(
            "ground truth {} has {count} records for {query_count} queries",
            path.display()
        ));
    }
    let mut ordinals = vec![0i64; count * width];
    let mut at = 0usize;
    while at < count {
        let take = LOAD_ROWS.min(count - at);
        let read = reader
            .read_into(at, &mut ordinals[at * width..(at + take) * width])
            .map_err(|e| format!("reading ground truth {} at record {at}: {e}", path.display()))?;
        if read == 0 {
            return Err(format!("ground truth {} ended at record {at} of {count}", path.display()));
        }
        at += read;
    }
    let mut truth = Vec::with_capacity(ordinals.len());
    for (i, &ordinal) in ordinals.iter().enumerate() {
        if ordinal < 0 || ordinal as u64 >= base_count as u64 {
            return Err(format!(
                "ground truth {} names base vector {ordinal} for query {}, and the base holds {base_count}: \
                 the indices are for another base",
                path.display(),
                i / width
            ));
        }
        truth.push(ordinal as u32);
    }
    Ok((truth, width))
}

fn resolve_path(s: &str, workspace: &Path) -> PathBuf {
    let p = Path::new(s);
    if p.is_absolute() { p.to_path_buf() } else { workspace.join(p) }
}

fn error_result(message: String, start: Instant) -> CommandResult {
    CommandResult { status: Status::Error, message, produced: vec![], elapsed: start.elapsed() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::progress::ProgressLog;
    use indexmap::IndexMap;
    use std::sync::Arc;
    use veks_core::ui::{TestSink, UiEvent};

    const DIM: usize = 8;

    fn test_ctx(dir: &Path, sink: Arc<TestSink>) -> StreamContext {
        StreamContext {
            attributes: Vec::new(),
            dataset_name: String::new(),
            profile: String::new(),
            profile_names: vec![],
            workspace: dir.to_path_buf(),
            cache: dir.join(".cache"),
            defaults: IndexMap::new(),
            dry_run: false,
            progress: ProgressLog::new(),
            threads: 2,
            step_id: String::new(),
            governor: crate::pipeline::resource::ResourceGovernor::default_governor(),
            ui: veks_core::ui::UiHandle::new(sink),
            status_interval: std::time::Duration::from_secs(1),
            estimated_total_steps: 0,
            provenance_selector: crate::pipeline::provenance::ProvenanceFlags::STRICT,
        }
    }

    /// `n` vectors of `DIM` elements around 12 overlapping centres: a
    /// value is a centre coordinate plus a spread as wide as the
    /// centres are apart, both from a fixed hash, so a query's
    /// neighbours fall across several lists.
    fn vectors(n: usize, salt: usize) -> Vec<f32> {
        let hash = |x: usize| (x.wrapping_mul(2_654_435_761) >> 7) % 1000;
        (0..n * DIM)
            .map(|i| {
                let (row, d) = (i / DIM, i % DIM);
                hash((row + salt) % 12 * 31 + d) as f32 * 0.01 + hash(i + salt * 7919) as f32 * 0.012
            })
            .collect()
    }

    /// The `k` base ordinals nearest each query, nearest first, ties to
    /// the lower ordinal.
    fn brute_force(base: &[f32], queries: &[f32], k: usize) -> Vec<u32> {
        let mut truth = Vec::new();
        for q in 0..queries.len() / DIM {
            let query = &queries[q * DIM..(q + 1) * DIM];
            let mut all: Vec<(f32, u32)> = (0..base.len() / DIM)
                .map(|row| (query.iter().zip(&base[row * DIM..(row + 1) * DIM]).map(|(a, b)| (a - b) * (a - b)).sum(), row as u32))
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            truth.extend(all[..k].iter().map(|&(_, row)| row));
        }
        truth
    }

    fn write_f32(path: &Path, rows: &[f32]) {
        let mut w = veks_io::XvecWriter::<f32>::create(path, DIM).unwrap();
        for row in 0..rows.len() / DIM {
            w.write(&rows[row * DIM..(row + 1) * DIM]).unwrap();
        }
        w.finish().unwrap();
    }

    fn write_i32(path: &Path, rows: &[u32], width: usize) {
        let mut w = veks_io::XvecWriter::<i32>::create(path, width).unwrap();
        for row in rows.chunks(width) {
            w.write(&row.iter().map(|&v| v as i32).collect::<Vec<_>>()).unwrap();
        }
        w.finish().unwrap();
    }

    /// A dataset on disk: 3000 base vectors, 80 queries, exact truth 20
    /// wide. Returns the options naming its files.
    fn dataset(dir: &Path) -> (Options, Vec<f32>, Vec<f32>, Vec<u32>) {
        let (base, queries) = (vectors(3000, 0), vectors(80, 5));
        let truth = brute_force(&base, &queries, 20);
        write_f32(&dir.join("base.fvecs"), &base);
        write_f32(&dir.join("query.fvecs"), &queries);
        write_i32(&dir.join("indices.ivecs"), &truth, 20);
        let mut opts = Options::new();
        opts.set("base", "base.fvecs");
        opts.set("query", "query.fvecs");
        opts.set("indices", "indices.ivecs");
        (opts, base, queries, truth)
    }

    fn quiet() -> impl FnMut(Phase<'_>) {
        |_| {}
    }

    #[test]
    fn the_report_measures_each_trainer_against_the_truth() {
        let dir = tempfile::tempdir().unwrap();
        let (mut opts, base, queries, truth) = dataset(dir.path());
        opts.set("clusters", "40");
        opts.set("probes", "1,4,40");
        let plan = plan_from(&opts, 3000, 20).unwrap();
        let report = measure(&base, DIM, &queries, &truth, 20, &plan, &mut quiet()).unwrap();

        assert_eq!((report.base_count, report.dim, report.query_count), (3000, DIM, 80));
        assert_eq!((report.clusters, report.neighbors), (40, 10));
        assert_eq!(report.trainers.iter().map(|t| t.trainer).collect::<Vec<_>>(), [Trainer::Emeans, Trainer::Lloyd]);
        for t in &report.trainers {
            assert_eq!(t.recall.iter().map(|p| p.probes).collect::<Vec<_>>(), [1, 4, 40], "{}", t.trainer.name());
            // every list scanned is the exact answer, whatever the codebook
            assert_eq!((t.recall[2].recall, t.recall[2].scanned), (1.0, 1.0), "{}", t.trainer.name());
            assert!(t.recall[0].recall > 0.0 && t.recall[0].recall < t.recall[1].recall, "one probe is a partial answer: {:?}", t.recall);
            assert!(t.recall[0].scanned < t.recall[1].scanned && t.recall[1].scanned < 1.0, "{:?}", t.recall);
            assert!(t.mse > 0.0 && t.imbalance >= 1.0 && t.train_seconds >= 0.0);
        }
        let (emeans, lloyd) = (&report.trainers[0], &report.trainers[1]);
        assert_eq!((emeans.passes, lloyd.passes, lloyd.updates, lloyd.splits), (2, 25, 1, 0));
        assert!(emeans.updates > 1, "e-means updates many times a pass: {}", emeans.updates);
        // the same data, the same seed: codebooks of comparable quality
        assert!(emeans.mse < lloyd.mse * 1.25 && lloyd.mse < emeans.mse * 1.25, "{} against {}", emeans.mse, lloyd.mse);
    }

    #[test]
    fn the_command_prints_the_report_and_writes_it() {
        let dir = tempfile::tempdir().unwrap();
        let (mut opts, ..) = dataset(dir.path());
        opts.set("clusters", "40");
        opts.set("probes", "1,4,40");
        opts.set("output", "out/report.json");
        let sink = Arc::new(TestSink::new());
        let mut ctx = test_ctx(dir.path(), sink.clone());
        let result = AnalyzeCodebookRecallOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert!(result.message.starts_with("recall@10 at ") && result.message.contains("emeans 0.") && result.message.contains("lloyd 0."), "{}", result.message);
        assert_eq!(result.produced, [dir.path().join("out/report.json")]);

        let log = sink.log_messages().join("\n");
        assert!(log.contains("codebook-recall: 3000 base x 8, 80 queries, recall@10, 40 lists, L2"), "{log}");
        assert!(log.contains("trainer") && log.contains("emeans recall@10") && log.contains("lloyd recall@10"), "{log}");
        assert!(log.lines().any(|l| l.trim_start().starts_with("40 ") && l.contains("1.0000  100.000%")), "{log}");

        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("out/report.json")).unwrap()).unwrap();
        assert_eq!(json["clusters"], 40);
        assert_eq!(json["trainers"][0]["trainer"], "emeans");
        assert_eq!(json["trainers"][1]["recall"][2]["recall"], 1.0);
    }

    /// **Every phase that can run long reports its progress**: loading
    /// each file, and per trainer the training, the filing and the
    /// search, each to its total.
    #[test]
    fn every_phase_reports_progress() {
        let dir = tempfile::tempdir().unwrap();
        let (mut opts, ..) = dataset(dir.path());
        opts.set("clusters", "40");
        let sink = Arc::new(TestSink::new());
        let mut ctx = test_ctx(dir.path(), sink.clone());
        assert_eq!(AnalyzeCodebookRecallOp.execute(&opts, &mut ctx).status, Status::Ok);

        let events = sink.events();
        let bars: Vec<(String, u64)> = events
            .iter()
            .filter_map(|e| match e {
                UiEvent::ProgressCreate { label, total, .. } => Some((label.clone(), *total)),
                _ => None,
            })
            .collect();
        let labels: Vec<&str> = bars.iter().map(|(label, _)| label.as_str()).collect();
        assert_eq!(labels.len(), 8, "{labels:?}");
        assert_eq!(&labels[..2], ["loading base vectors", "loading query vectors"]);
        assert!(labels[2].starts_with("emeans: training 40 centroids (batch "), "{labels:?}");
        assert_eq!(&labels[3..5], ["emeans: filing base vectors", "emeans: searching"]);
        assert_eq!(&labels[5..], ["lloyd: training 40 centroids", "lloyd: filing base vectors", "lloyd: searching"]);
        assert_eq!((bars[0].1, bars[1].1, bars[3].1, bars[4].1, bars[5].1), (3000, 80, 3000, 80, 25));
        // each bar reached its total
        let mut last = std::collections::HashMap::new();
        let mut totals = std::collections::HashMap::new();
        for e in &events {
            match e {
                UiEvent::ProgressCreate { id, total, .. } => {
                    totals.insert(*id, *total);
                }
                UiEvent::ProgressUpdate { id, position } => {
                    last.insert(*id, *position);
                }
                _ => {}
            }
        }
        for (id, total) in totals {
            assert_eq!(last.get(&id), Some(&total), "{id} stopped short of {total}");
        }
    }

    #[test]
    fn options_are_read_against_the_data() {
        let plan = |pairs: &[(&str, &str)]| {
            let mut opts = Options::new();
            for (k, v) in pairs {
                opts.set(*k, *v);
            }
            plan_from(&opts, 10_000, 100)
        };
        let standard = plan(&[]).unwrap();
        assert_eq!(standard.clusters, 400, "4·√10000");
        assert_eq!((standard.neighbors, standard.epochs, standard.lloyd_iterations, standard.seed), (10, 2.0, 25, 1234));
        assert_eq!(standard.probes, [1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(standard.trainers, [Trainer::Emeans, Trainer::Lloyd]);

        let stated = plan(&[("trainers", "Lloyd, lloyd"), ("probes", "8, 2,2,9999"), ("clusters", "50"), ("neighbors", "100"), ("epochs", "1.5")]).unwrap();
        assert_eq!(stated.trainers, [Trainer::Lloyd]);
        assert_eq!(stated.probes, [2, 8, 50], "ascending, once, capped at the lists there are");
        assert_eq!((stated.clusters, stated.neighbors, stated.epochs), (50, 100, 1.5));

        // truth narrower than 10: score what it holds
        let mut opts = Options::new();
        opts.set("clusters", "4");
        assert_eq!(plan_from(&opts, 100, 3).unwrap().neighbors, 3);
        // a small base caps the default cluster count at one per 8 vectors
        assert_eq!(plan_from(&Options::new(), 100, 3).unwrap().clusters, 12);

        for (pairs, want) in [
            (&[("trainers", "kmeans++")][..], "unknown trainer 'kmeans++'"),
            (&[("trainers", " , ")][..], "no trainer to measure"),
            (&[("clusters", "1")][..], "clusters=1 is outside 2 to 1250"),
            (&[("clusters", "5000")][..], "clusters=5000 is outside 2 to 1250"),
            (&[("neighbors", "101")][..], "neighbors=101 is outside 1 to 100"),
            (&[("neighbors", "0")][..], "neighbors=0 is outside 1 to 100"),
            (&[("probes", "4,x")][..], "probe count 'x'"),
            (&[("probes", "0")][..], "probe count '0'"),
            (&[("epochs", "0")][..], "epochs=0 reads nothing"),
            (&[("lloyd-iterations", "0")][..], "lloyd-iterations=0 trains nothing"),
        ] {
            let err = plan(pairs).unwrap_err();
            assert!(err.contains(want), "{pairs:?}: {err}");
        }
        assert!(plan_from(&Options::new(), 15, 3).unwrap_err().contains("too few to cluster"));
    }

    #[test]
    fn inputs_that_do_not_fit_are_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let (opts, base, ..) = dataset(dir.path());
        let run = |opts: &Options| {
            let mut ctx = test_ctx(dir.path(), Arc::new(TestSink::new()));
            let result = AnalyzeCodebookRecallOp.execute(opts, &mut ctx);
            assert_eq!(result.status, Status::Error, "{}", result.message);
            result.message
        };
        assert!(run(&Options::new()).contains("base"));

        // truth for another base: an ordinal past the end
        write_i32(&dir.path().join("far.ivecs"), &[2999u32, 3000].repeat(80), 2);
        let mut far = opts.clone();
        far.set("indices", "far.ivecs");
        assert!(run(&far).contains("names base vector 3000 for query 0, and the base holds 3000"), "{}", run(&far));

        // truth for another query set
        write_i32(&dir.path().join("short.ivecs"), &[1u32, 2], 2);
        let mut short = opts.clone();
        short.set("indices", "short.ivecs");
        assert!(run(&short).contains("has 1 records for 80 queries"));

        // queries of another dimension
        let mut w = veks_io::XvecWriter::<f32>::create(&dir.path().join("wide.fvecs"), DIM + 1).unwrap();
        w.write(&[0.0; DIM + 1]).unwrap();
        w.finish().unwrap();
        let mut wide = opts.clone();
        wide.set("query", "wide.fvecs");
        assert!(run(&wide).contains("query vectors have 9 dimensions and base vectors 8"));

        // a base too small to cluster
        write_f32(&dir.path().join("tiny.fvecs"), &base[..10 * DIM]);
        write_i32(&dir.path().join("tiny.ivecs"), &[0u32; 80], 1);
        let mut tiny = opts.clone();
        tiny.set("base", "tiny.fvecs");
        tiny.set("indices", "tiny.ivecs");
        assert!(run(&tiny).contains("10 base vectors are too few to cluster"));

        let mut missing = opts.clone();
        missing.set("base", "absent.fvecs");
        assert!(run(&missing).contains("failed to open base vectors"));
    }

    /// **A windowed base is its window**: the path's window and `range`
    /// intersect, the ground truth counts from the window's start, and
    /// vectors outside it are not read into the measurement.
    #[test]
    fn a_windowed_base_is_measured_as_its_window() {
        let dir = tempfile::tempdir().unwrap();
        let (_, base, queries, _) = dataset(dir.path());
        // the window is vectors 500..2500; its truth is brute force over those alone
        let truth = brute_force(&base[500 * DIM..2500 * DIM], &queries, 10);
        write_i32(&dir.path().join("window.ivecs"), &truth, 10);
        let mut opts = Options::new();
        opts.set("base", "base.fvecs[500..2800)");
        opts.set("range", "[0..2500)");
        opts.set("query", "query.fvecs[0..80)");
        opts.set("indices", "window.ivecs");
        opts.set("clusters", "30");
        opts.set("probes", "30");
        opts.set("trainers", "lloyd");
        let sink = Arc::new(TestSink::new());
        let mut ctx = test_ctx(dir.path(), sink.clone());
        let result = AnalyzeCodebookRecallOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        let log = sink.log_messages().join("\n");
        assert!(log.contains("codebook-recall: 2000 base x 8, 80 queries"), "{log}");
        assert!(log.lines().any(|l| l.trim_start().starts_with("30 ") && l.contains("1.0000  100.000%")), "{log}");

        opts.set("range", "[2900..3000)");
        let mut ctx = test_ctx(dir.path(), Arc::new(TestSink::new()));
        let empty = AnalyzeCodebookRecallOp.execute(&opts, &mut ctx);
        assert_eq!(empty.status, Status::Error);
        assert!(empty.message.contains("hold no vectors in ["), "{}", empty.message);
    }

    /// **A u8 base reads as f32 and is measured like any other.**
    #[test]
    fn an_eight_bit_base_is_measured() {
        let dir = tempfile::tempdir().unwrap();
        let as_u8 = |rows: &[f32]| rows.iter().map(|&v| (v * 20.0) as u8).collect::<Vec<u8>>();
        let (base, queries) = (as_u8(&vectors(2000, 0)), as_u8(&vectors(40, 5)));
        let widen = |rows: &[u8]| rows.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        let truth = brute_force(&widen(&base), &widen(&queries), 10);
        for (name, rows) in [("base.bvecs", &base), ("query.bvecs", &queries)] {
            let mut w = veks_io::XvecWriter::<u8>::create(&dir.path().join(name), DIM).unwrap();
            for row in rows.chunks(DIM) {
                w.write(row).unwrap();
            }
            w.finish().unwrap();
        }
        write_i32(&dir.path().join("indices.ivecs"), &truth, 10);
        let mut opts = Options::new();
        opts.set("base", "base.bvecs");
        opts.set("query", "query.bvecs");
        opts.set("indices", "indices.ivecs");
        opts.set("clusters", "20");
        opts.set("probes", "20");
        opts.set("trainers", "emeans");
        let sink = Arc::new(TestSink::new());
        let mut ctx = test_ctx(dir.path(), sink.clone());
        let result = AnalyzeCodebookRecallOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        // ties are common among small integers; every list scanned still finds an equally near set
        let log = sink.log_messages().join("\n");
        let line = log.lines().find(|l| l.trim_start().starts_with("20 ")).unwrap();
        let recall: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!(recall > 0.95, "{line}");
    }
}
