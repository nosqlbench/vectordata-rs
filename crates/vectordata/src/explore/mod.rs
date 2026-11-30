// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! CLI support. `vectordata explore` — interactive visualization and exploration.
//!
//! Owns the ratatui-based dataset browser, raw-values grid, and REPL
//! command engine. Originally lived in `veks/src/explore/`; migrated
//! into vectordata to make `vectordata explore` self-contained — the
//! TUI never had a real pipeline-command-framework dependency (the
//! wiring that looked like one was dead code).
//!
//! The source argument accepts either a local file path or a
//! `dataset:profile:facet` specifier from the catalog.

mod dataset_picker;
pub(crate) mod palette;
pub(crate) mod pca;
pub mod shared;
mod unified;

/// Resolve the configured cache directory or exit the process with a
/// helpful error message. Used as the entry-point fallback when the
/// explore TUI needs to know where remote-cache blobs live and has
/// nowhere sensible to proceed without one.
pub(crate) fn cache_dir_or_exit() -> std::path::PathBuf {
    match crate::settings::cache_dir() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: cannot resolve cache_dir from settings: {e}");
            std::process::exit(1);
        }
    }
}

/// Deterministic seeded RNG used by sampling code in the explore
/// TUI. Mirrors the `veks-pipeline::rng::seeded_rng` shape that the
/// pre-migration code called into — same xoshiro256++ generator, so
/// any test that pins a sample under a given seed continues to
/// produce identical output.
pub(crate) fn seeded_rng(seed: u64) -> rand_xoshiro::Xoshiro256PlusPlus {
    // SeedableRng is re-exported by rand_xoshiro itself so this works
    // without a separate `rand` dependency in vectordata's
    // (non-dev) deps.
    use rand_xoshiro::rand_core::SeedableRng;
    rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed)
}

pub use shared::SampleMode;

/// Session UI theme, derived from the active (palette, curve) pair.
/// Initialized from settings/flags by [`run`] and mutable at runtime
/// — the picker's settings screen (Ctrl-G) and the explorer's
/// `p`/`f` cycles write through here so one pair themes everything
/// live. Consumers that render before initialization get the
/// resolution chain (settings → project standard).
#[allow(clippy::type_complexity)]
static THEME_STATE: std::sync::RwLock<Option<(palette::Palette, palette::Curve, palette::Theme)>> =
    std::sync::RwLock::new(None);

pub(crate) fn theme() -> palette::Theme {
    if let Some((_, _, t)) = *THEME_STATE.read().unwrap() {
        return t;
    }
    let (p, c) = resolve_palette_curve(None, None);
    set_theme(p, c);
    palette::Theme::derive(p, c)
}

/// Replace the session theme. The derived chrome is cached alongside
/// the pair so `theme()` is a lock-read + copy.
pub(crate) fn set_theme(p: palette::Palette, c: palette::Curve) {
    *THEME_STATE.write().unwrap() = Some((p, c, palette::Theme::derive(p, c)));
}

/// The active (palette, curve) pair, initializing on first use.
pub(crate) fn theme_palette_curve() -> (palette::Palette, palette::Curve) {
    if let Some((p, c, _)) = *THEME_STATE.read().unwrap() {
        return (p, c);
    }
    let (p, c) = resolve_palette_curve(None, None);
    set_theme(p, c);
    (p, c)
}

/// Persist the active (palette, curve) pair to `settings.yaml` as the
/// user's default theme — the "save theme" action on the picker's
/// settings screen (Ctrl-G) and behind Ctrl-S in the explorer.
/// Comment-preserving line edits.
pub(crate) fn save_theme_to_settings() -> Result<std::path::PathBuf, String> {
    let (p, c) = theme_palette_curve();
    crate::settings::write_setting("palette", p.name())?;
    crate::settings::write_setting("curve", c.name())
}

/// "Reset Display Options": remove the display-related settings keys
/// (`palette`, `curve`, `disabled_columns`) so the project standard
/// applies again, and reset the session theme to match. Catalog
/// enablement is data scope, not display — deliberately untouched.
pub(crate) fn reset_display_options() -> Result<(), String> {
    // Reset the live session theme FIRST and unconditionally, so the UI
    // reverts to the standard immediately even if a settings key is absent
    // or the file can't be rewritten (e.g. protected settings) — otherwise
    // an early `?` return would leave the old theme applied on screen.
    set_theme(palette::Palette::default(), palette::Curve::default());
    crate::settings::remove_setting("palette")?;
    crate::settings::remove_setting("curve")?;
    crate::settings::remove_setting("disabled_columns")?;
    Ok(())
}

/// Resolve the (palette, curve) pair: CLI flag > settings.yaml key >
/// project standard. Unknown names warn and fall through so a typo'd
/// setting degrades to the standard instead of breaking the UI.
pub(crate) fn resolve_palette_curve(
    flag_palette: Option<&str>,
    flag_curve: Option<&str>,
) -> (palette::Palette, palette::Curve) {
    let parse_p = |s: &str, origin: &str| {
        palette::Palette::parse(s).or_else(|| {
            eprintln!(
                "warning: unknown palette '{s}' ({origin}); valid: {}. Using standard.",
                palette::ALL_PALETTES
                    .iter()
                    .map(|p| p.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            None
        })
    };
    let parse_c = |s: &str, origin: &str| {
        palette::Curve::parse(s).or_else(|| {
            eprintln!(
                "warning: unknown curve '{s}' ({origin}); valid: {}. Using standard.",
                palette::ALL_CURVES
                    .iter()
                    .map(|c| c.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            None
        })
    };
    let p = flag_palette
        .and_then(|s| parse_p(s, "--palette"))
        .or_else(|| {
            crate::settings::setting_value("palette").and_then(|s| parse_p(&s, "settings.yaml"))
        })
        .unwrap_or_default();
    let c = flag_curve
        .and_then(|s| parse_c(s, "--curve"))
        .or_else(|| {
            crate::settings::setting_value("curve").and_then(|s| parse_c(&s, "settings.yaml"))
        })
        .unwrap_or_default();
    (p, c)
}

/// Resolve how principal components are computed: CLI flag >
/// settings.yaml key > project standard, for the method (`--pc-method`,
/// `pc_method:`) and for the e-means cluster count (`--pc-clusters`,
/// `pc_clusters:`). As with the theme, a value that names nothing warns
/// and falls through, so a typo'd setting degrades to the standard.
pub(crate) fn resolve_pc_plan(flag_method: Option<&str>, flag_clusters: Option<usize>, seed: u64) -> pca::PcPlan {
    let (plan, warnings) = pc_plan_from(
        flag_method,
        flag_clusters,
        crate::settings::setting_value("pc_method").as_deref(),
        crate::settings::setting_value("pc_clusters").as_deref(),
        seed,
    );
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
    plan
}

/// [`resolve_pc_plan`] over the settings values it would read: the
/// plan, and a warning for each value that named nothing.
fn pc_plan_from(
    flag_method: Option<&str>,
    flag_clusters: Option<usize>,
    setting_method: Option<&str>,
    setting_clusters: Option<&str>,
    seed: u64,
) -> (pca::PcPlan, Vec<String>) {
    let mut warnings = Vec::new();
    let mut method = |value: Option<&str>, origin: &str| {
        let value = value?;
        let parsed = pca::PcMethod::parse(value);
        if parsed.is_none() {
            let valid: Vec<&str> = pca::ALL_PC_METHODS.iter().map(|m| m.name()).collect();
            warnings.push(format!("unknown PC method '{value}' ({origin}); valid: {}. Using standard.", valid.join(", ")));
        }
        parsed
    };
    let method = method(flag_method, "--pc-method").or_else(|| method(setting_method, "settings.yaml")).unwrap_or_default();
    let mut clusters = |value: Option<usize>, shown: Option<&str>, origin: &str| {
        let shown = shown?;
        let accepted = value.filter(|&k| k >= pca::MIN_PC_CLUSTERS);
        if accepted.is_none() {
            warnings.push(format!(
                "PC cluster count '{shown}' ({origin}) is not a whole number of at least {}. Using standard.",
                pca::MIN_PC_CLUSTERS
            ));
        }
        accepted
    };
    let flag_shown = flag_clusters.map(|k| k.to_string());
    let clusters = clusters(flag_clusters, flag_shown.as_deref(), "--pc-clusters")
        .or_else(|| clusters(setting_clusters.and_then(|s| s.trim().parse().ok()), setting_clusters, "settings.yaml"))
        .unwrap_or(pca::DEFAULT_PC_CLUSTERS);
    (pca::PcPlan { method, clusters, seed }, warnings)
}

/// Unified vector space explorer — norms, distances, eigenvalues, PCA
/// in one TUI. Run without any source flag to pop the catalog picker.
#[derive(veks_completion_derive::VeksCli)]
pub struct ExploreArgs {
    /// Dataset from catalog, with an optional selector (PS-1):
    /// `img-search`, `img-search:default`, or `tessera:size=10m,predicates=uniform-2`.
    /// The explorer shows one profile, so the selector must name exactly one;
    /// none means `default`.
    #[arg(long, conflicts_with = "source")]
    pub dataset: Option<String>,
    /// Any data source: local file path or dataset:profile:facet
    #[arg(long)]
    pub source: Option<String>,
    /// Profile selector (used with --dataset; outranks a selector carried by the spec)
    #[arg(long)]
    pub profile: Option<String>,
    /// Number of vectors to sample
    #[arg(long, default_value = "50000")]
    pub sample: usize,
    /// Random seed
    #[arg(long, default_value = "42")]
    pub seed: u64,
    /// Sampling mode [clumped, streaming, sparse]. Clumped is the
    /// default: whole transfer chunks, evenly spaced across the file,
    /// so a remote sample covers the full distribution while wasting
    /// none of the downloaded blocks. Streaming reads the head of the
    /// file (fastest, distribution-biased); sparse is fully random
    /// (best coverage, one chunk download per vector when remote).
    #[arg(long, default_value = "clumped", value_parser = ["streaming", "clumped", "sparse"])]
    pub sample_mode: SampleMode,
    /// Color palette for visualization AND the UI theme (overrides
    /// the `palette:` settings key; standard: turbo).
    #[arg(long)]
    pub palette: Option<String>,
    /// Intensity curve for visualization AND the UI theme (overrides
    /// the `curve:` settings key; standard: square).
    #[arg(long)]
    pub curve: Option<String>,
    /// How principal components are computed [power, emeans] (overrides
    /// the `pc_method:` settings key; standard: power). `power` is
    /// power iteration on the sample. `emeans` clusters the sample with
    /// e-means and takes the components of the weighted centroids: the
    /// between-cluster components, with the clustering's cost reported
    /// on the status line. `e` cycles the method in the explorer.
    #[arg(long)]
    pub pc_method: Option<String>,
    /// Clusters `--pc-method emeans` trains (overrides the
    /// `pc_clusters:` settings key; standard: 256), capped at one per 8
    /// sampled vectors. At most one fewer component than clusters comes
    /// out.
    #[arg(long)]
    pub pc_clusters: Option<usize>,
}

/// Resolve the data source from mutually exclusive --dataset / --source options.
///
/// `--profile` is a selector that outranks whatever selector the spec
/// carries (PS-14): the spec's head is found by its shape (PS-2), so a
/// URL keeps its scheme and port, and the flag replaces what follows.
/// A spec with no selector is left alone; the opener reads it as
/// `default` (PS-10). `Err` when both are given: the command line
/// refuses that, and so does a program that sets both.
fn resolve_input(
    dataset: Option<String>,
    source: Option<String>,
    profile: Option<String>,
) -> Result<Option<String>, &'static str> {
    let base = match (dataset, source) {
        (Some(ds), None) => ds,
        (None, Some(src)) => src,
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => return Err("--dataset and --source are mutually exclusive — pass only one"),
    };

    Ok(Some(match profile {
        Some(p) => {
            let (head, _) = crate::dataset::selector::DatasetSpec::split_head(&base);
            format!("{head}:{p}")
        }
        None => base,
    }))
}

/// Launch the unified explore TUI over the configured catalogs: the
/// `vectordata explore` command. See [`run_with_sources`].
pub fn run(args: ExploreArgs) -> i32 {
    match crate::datasets::sources_for_run(&crate::catalog::CatalogSources::new(), &crate::catalog::sources::config_dir(), &[], &[]) {
        Ok(run) => run_with_sources(args, run.sources().clone()),
        Err(code) => code,
    }
}

/// Launch the unified explore TUI over `sources`: the catalogs a
/// program assembled, which may include its own
/// ([`CatalogSources::with`](crate::catalog::CatalogSources::with)).
/// The explorer lists and opens exactly these; it never reads the
/// configured catalogs on its own.
///
/// When no source is supplied, the catalog picker pops first; each
/// picker selection routes through a per-row action menu (visualize /
/// precache / purge / ping). Actions run in-place with the picker's
/// chrome temporarily suspended so the picker's UI state — cursor,
/// expanded set, filter, scroll, last menu cursor — is preserved across
/// every action. An edit to `catalogs.yaml` on the catalogs screen
/// re-reads the configured catalogs and keeps the program's.
///
/// A catalog the user disabled is not read by `--dataset`/`--source`.
/// The picker reads it ([`CatalogSources::including_disabled`](crate::catalog::CatalogSources::including_disabled))
/// and hides its rows until it is turned back on in the session.
///
/// The commands its hints suggest are named under `vectordata`;
/// [`run_with_sources_as`] names them under a program's own command.
pub fn run_with_sources(args: ExploreArgs, sources: crate::catalog::CatalogSources) -> i32 {
    run_with_sources_as("vectordata", args, sources)
}

/// [`run_with_sources`] for a program that embeds the command line:
/// `invoked` is what the user typed to reach it — `"vectordata"`, or
/// e.g. `"fvec bench vectordata"`, as for
/// [`shell::bin_main_as`](crate::shell::bin_main_as) — and the commands
/// the explorer's hints suggest are named under it
/// (`fvec bench vectordata datasets precache …`).
pub fn run_with_sources_as(invoked: &str, args: ExploreArgs, mut sources: crate::catalog::CatalogSources) -> i32 {
    use dataset_picker::{ActionFlow, PickerAction, PickerOutcome};

    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(
            std::io::stdout(),
            crossterm::terminal::LeaveAlternateScreen,
            crossterm::cursor::Show,
        );
        original_hook(info);
    }));

    let ExploreArgs {
        dataset,
        source,
        profile,
        sample,
        seed,
        sample_mode,
        palette: palette_flag,
        curve: curve_flag,
        pc_method: pc_method_flag,
        pc_clusters: pc_clusters_flag,
    } = args;
    // Resolve the theme once for the whole session — the picker's
    // chrome and the explorer's data colors derive from the same
    // (palette, curve) pair.
    let (resolved_palette, resolved_curve) =
        resolve_palette_curve(palette_flag.as_deref(), curve_flag.as_deref());
    set_theme(resolved_palette, resolved_curve);
    let pc_plan = resolve_pc_plan(pc_method_flag.as_deref(), pc_clusters_flag, seed);

    // Non-interactive path: explicit source or dataset → straight to
    // the explorer, no picker, no menu.
    if dataset.is_some() || source.is_some() {
        let src = match resolve_input(dataset, source, profile) {
            Ok(src) => src.expect("guarded above: at least one of --dataset/--source is set here"),
            Err(message) => {
                eprintln!("error: {message}");
                return 2;
            }
        };
        // Catalogs are read only for a source that names a dataset in one.
        let catalog = if shared::names_catalog_dataset(&src) {
            crate::datasets::open_catalog(&sources)
        } else {
            crate::catalog::Catalog::default()
        };
        return match unified::run_interactive_explore(
            invoked,
            &src,
            &catalog,
            sample,
            seed,
            sample_mode,
            resolved_palette,
            resolved_curve,
            pc_plan,
        ) {
            unified::ExploreExit::Quit | unified::ExploreExit::Back => 0,
        };
    }

    // Interactive path: picker owns the loop and dispatches actions
    // inline. Visualize → Quit exits the picker too; Visualize → Back
    // keeps the picker open. locate/download/purge/ping always return
    // to the picker so the user can chain operations.
    //
    // The picker returns `Reload` when its catalog set changed (a
    // source added/removed in the settings editor); re-running it
    // re-resolves catalogs and rebuilds the dataset list against the
    // new configuration. The dispatch closure captures only `Copy`
    // values, so it is re-created cheaply each pass.
    // A reload comes from a catalog change made in the config view, so
    // reopen the picker straight onto that view (Catalogs tab) to show the
    // result. The first run starts on the dataset list.
    let mut start_in_settings = false;
    loop {
        // One catalog per pass, its problems printed before the picker
        // takes the screen; the picker shows them on its status line, and
        // every action looks datasets up in this same catalog. The picker
        // turns catalogs on and off in the session (`disabled_catalogs`),
        // so it reads the disabled ones too and hides their rows itself.
        let picked = sources.including_disabled();
        let catalog = crate::datasets::open_catalog(&picked);
        let dispatch = |specifier: &str, action: PickerAction, pause: bool| -> ActionFlow {
            match action {
                PickerAction::Visualize => {
                    // Interactive viewer — `pause` is irrelevant; the
                    // viewer owns the terminal until the user exits it.
                    let _ = pause;
                    match unified::run_interactive_explore(
                        invoked,
                        specifier,
                        &catalog,
                        sample,
                        seed,
                        sample_mode,
                        resolved_palette,
                        resolved_curve,
                        pc_plan,
                    ) {
                        unified::ExploreExit::Quit => ActionFlow::Exit,
                        unified::ExploreExit::Back => ActionFlow::Stay,
                    }
                }
                PickerAction::Locate => {
                    run_locate(specifier, &catalog, pause);
                    ActionFlow::Stay
                }
                PickerAction::Download => {
                    run_precache(specifier, &catalog, pause);
                    ActionFlow::Stay
                }
                PickerAction::Purge => {
                    run_purge(specifier, &catalog, pause);
                    ActionFlow::Stay
                }
                PickerAction::Ping => {
                    run_ping(specifier, &catalog, pause);
                    ActionFlow::Stay
                }
                PickerAction::Describe | PickerAction::Source => {
                    // Picker-local — the action menu handles them
                    // directly via `is_picker_local()` and never reaches
                    // dispatch. These arms are unreachable in practice
                    // but the match needs to be exhaustive.
                    let _ = pause;
                    ActionFlow::Stay
                }
            }
        };
        match dataset_picker::run_picker(invoked, &picked, &catalog, dispatch, start_in_settings) {
            PickerOutcome::Done => return 0,
            PickerOutcome::Failed => return 1,
            PickerOutcome::Reload => {
                start_in_settings = true;
                sources = sources.reload_configured();
            }
        }
    }
}

/// The Locate action: print the dataset's cache location with the
/// picker's chrome suspended, then return to the picker (pausing
/// after the last item like every other action). Output is
/// shell-friendly — a `#`-commented header per dataset and either
/// the bare path or a commented not-cached note, so real paths
/// filter out with `grep -v '^#'`.
fn run_locate(specifier: &str, catalog: &crate::catalog::Catalog, pause: bool) {
    // The dataset's cache: the one its catalog names, if any.
    let general = cache_dir_or_exit();
    let named = catalog.lookup(&specifier_head(specifier)).ok().and_then(|e| e.cache_dir());
    for line in locate_lines(specifier, &crate::settings::dataset_cache_dir_or(named, &general)) {
        println!("{line}");
    }
    if pause {
        pause_for_keypress();
    }
}

/// Pure body of [`run_locate`].
fn locate_lines(specifier: &str, cache_root: &std::path::Path) -> Vec<String> {
    let dataset = specifier_head(specifier);
    let dir = cache_root.join(&dataset);
    vec![
        format!("# location of {dataset} on local system:"),
        if dir.is_dir() {
            dir.display().to_string()
        } else {
            format!("# {dataset}: not cached")
        },
    ]
}

/// Split a `dataset[:selector]` specifier by the head's shape (PS-2).
/// The picker builds `dataset:profile` itself; a typed `--dataset`
/// can carry any selector, and a malformed one is reported rather
/// than looked up.
fn split_specifier(
    specifier: &str,
) -> Result<(String, Option<String>), crate::dataset::selector::SelectorError> {
    let spec = crate::dataset::selector::DatasetSpec::parse(specifier)?;
    Ok((spec.head, spec.selector.map(|s| s.text().to_string())))
}

/// The dataset a specifier names, whatever follows it. For a surface
/// that acts on the dataset as a whole (locate, purge) the selector is
/// not consulted, and a malformed one must not hide the dataset.
fn specifier_head(specifier: &str) -> String {
    split_specifier(specifier)
        .map(|(head, _)| head)
        .unwrap_or_else(|_| specifier.to_string())
}

/// Pause for a keystroke so the user can read the action's stderr
/// output before the picker re-takes the screen.
fn pause_for_keypress() {
    eprintln!();
    eprintln!("Press Enter to return to the picker…");
    let mut buf = String::new();
    let _ = std::io::stdin().read_line(&mut buf);
}

fn run_precache(specifier: &str, catalog: &crate::catalog::Catalog, pause: bool) {
    // Picker-initiated precache drives the *highlighted profile only*.
    // Earlier this stripped the `:profile` suffix and walked every
    // profile via `ProfileSelection::AllProfiles`, but for datasets
    // with many sized profiles (e.g. `example-1b` has ~130)
    // that's two pathologies at once:
    //   1. `plan_prebuffer` opens FacetStorage for every facet of
    //      every profile to learn its total_size, which means O(130
    //      × ~5) `.mref` HEAD probes serialised behind the planner
    //      before any progress line prints — looked like the
    //      precache had hung.
    //   2. `total_bytes` double-counts every windowed profile against
    //      the same underlying file, producing wildly inflated
    //      headlines ("169 TiB to download" for a 1.3 TiB dataset).
    // Sized/windowed profiles share base URLs, so the registry +
    // cache dedup means precaching the default already fills the
    // shared file for every window. Partition profiles have their
    // own bytes and need to be precached explicitly — but that's
    // what the picker rows are for: the user highlights the partition
    // profile and runs precache against it directly.
    let code = crate::datasets::precache::run(crate::datasets::precache::PrecacheRequest {
        catalog: Some(catalog.clone()),
        ..crate::datasets::precache::PrecacheRequest::all(specifier, &crate::catalog::sources::config_dir())
    });
    if code != 0 {
        eprintln!("(precache exited with status {code})");
    }
    if pause {
        pause_for_keypress();
    }
}

/// The dataset a purge acts on and the profiles its selector names,
/// looked up as every surface looks a name up: case-insensitively, and
/// an ambiguous name is refused with the catalogs it is in.
fn purge_target(
    catalog: &crate::catalog::Catalog,
    dataset: &str,
    selector: Option<&str>,
) -> Result<(crate::dataset::CatalogEntry, Vec<String>), String> {
    let entry = catalog.lookup(dataset).map_err(|e| e.to_string())?;
    let selected = entry.select(selector).map_err(|e| format!("dataset '{dataset}': {e}"))?;
    Ok((entry.clone(), selected))
}

fn run_purge(specifier: &str, catalog: &crate::catalog::Catalog, pause: bool) {
    // Purge acts on the profiles the selector names (PS-9): a file is
    // removed only when no unmatched profile references it, so the
    // base every profile shares survives a purge of one, and
    // `profile=*` frees everything. The cache is content-addressed by
    // URL, so this is a guard over shared files, not a per-profile
    // layout.
    let (dataset, selector) = match split_specifier(specifier) {
        Ok(split) => split,
        Err(e) => {
            eprintln!("error: {e}");
            if pause {
                pause_for_keypress();
            }
            return;
        }
    };
    let (entry, selected) = match purge_target(catalog, &dataset, selector.as_deref()) {
        Ok(target) => target,
        Err(e) => {
            eprintln!("error: {e}");
            if pause {
                pause_for_keypress();
            }
            return;
        }
    };
    let cache_dir = crate::settings::cache_dir().unwrap_or_else(|e| {
        eprintln!("error: cannot resolve cache_dir: {e}");
        std::process::exit(1);
    });
    let what = format!("{dataset}:{}", selector.as_deref().unwrap_or("default"));
    let outcome = dataset_picker::purge_cache_for_profiles(&entry, &selected, &cache_dir);
    for note in &outcome.skipped {
        eprintln!("skipped: {note}");
    }
    for (path, keeper) in &outcome.kept {
        println!("kept {} — still referenced by profile '{keeper}'", path.display());
    }
    if outcome.removed.is_empty() {
        println!("No cached entries removed for '{what}'.");
    } else {
        println!(
            "Purged {} cache entr{} for '{what}' ({}):",
            outcome.removed.len(),
            if outcome.removed.len() == 1 { "y" } else { "ies" },
            format_bytes_short(outcome.freed)
        );
        for path in &outcome.removed {
            println!("  - {}", path.display());
        }
    }
    if pause {
        pause_for_keypress();
    }
}

pub(crate) fn format_bytes_short(n: u64) -> String {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    if n >= GIB {
        format!("{:.1} GiB", n as f64 / GIB as f64)
    } else if n >= MIB {
        format!("{:.1} MiB", n as f64 / MIB as f64)
    } else if n >= KIB {
        format!("{:.1} KiB", n as f64 / KIB as f64)
    } else {
        format!("{n} B")
    }
}

fn run_ping(specifier: &str, catalog: &crate::catalog::Catalog, pause: bool) {
    let (dataset, selector) = match split_specifier(specifier) {
        Ok(split) => split,
        Err(e) => {
            eprintln!("error: {e}");
            if pause {
                pause_for_keypress();
            }
            return;
        }
    };
    // The catalog the picker built its row list from, so a ping from
    // inside the picker hits exactly the catalogs the user can see.
    let code = crate::datasets::ping::run_via_catalog(catalog, &dataset, selector.as_deref());
    if code != 0 {
        eprintln!("(ping exited with status {code})");
    }
    if pause {
        pause_for_keypress();
    }
}

// `run_pipeline_command` lived here as `#[allow(dead_code)]`
// scaffolding for invoking pipeline `CommandOp` instances from the
// explore TUI. It was the only consumer of `veks-pipeline`'s
// `StreamContext` / `ProgressLog` / `ResourceGovernor` / `ui::*`
// inside this module, and nothing ever called it. It was deleted
// during the migration into vectordata — explore is now leaf-crate
// code and has no business reaching back up into the pipeline
// command framework. Re-add a vectordata-local equivalent if a
// future need surfaces.

#[cfg(test)]
mod tests {
    use super::locate_lines;
    use super::pca::{DEFAULT_PC_CLUSTERS, PcMethod, PcPlan};

    /// **The PC plan resolves flag over setting over standard**, for
    /// the method and the cluster count independently, and carries the
    /// session's seed.
    #[test]
    fn the_pc_plan_is_flag_then_setting_then_standard() {
        let plan = |fm, fc, sm, sc| super::pc_plan_from(fm, fc, sm, sc, 7);
        let standard = PcPlan { method: PcMethod::Power, clusters: DEFAULT_PC_CLUSTERS, seed: 7 };
        assert_eq!(plan(None, None, None, None), (standard, vec![]));
        assert_eq!(plan(None, None, Some("emeans"), Some("64")).0, PcPlan { method: PcMethod::Emeans, clusters: 64, seed: 7 });
        assert_eq!(
            plan(Some("power"), Some(32), Some("emeans"), Some("64")).0,
            PcPlan { method: PcMethod::Power, clusters: 32, seed: 7 },
            "a flag outranks the setting"
        );
        assert_eq!(plan(Some("E-Means"), None, None, Some(" 128 ")).0, PcPlan { method: PcMethod::Emeans, clusters: 128, seed: 7 });
    }

    /// **A value that names nothing warns and falls through**: a bad
    /// flag to the setting, a bad setting to the standard.
    #[test]
    fn a_pc_value_that_names_nothing_warns_and_falls_through() {
        let (plan, warnings) = super::pc_plan_from(Some("svd"), Some(1), Some("emeans"), Some("64"), 1);
        assert_eq!((plan.method, plan.clusters), (PcMethod::Emeans, 64));
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("unknown PC method 'svd' (--pc-method); valid: power, emeans"), "{}", warnings[0]);
        assert!(warnings[1].contains("'1' (--pc-clusters) is not a whole number of at least 2"), "{}", warnings[1]);

        let (plan, warnings) = super::pc_plan_from(None, None, Some("lanczos"), Some("many"), 1);
        assert_eq!((plan.method, plan.clusters), (PcMethod::Power, DEFAULT_PC_CLUSTERS));
        assert!(warnings[0].contains("'lanczos' (settings.yaml)") && warnings[1].contains("'many' (settings.yaml)"), "{warnings:?}");
    }

    /// **A purge finds its dataset as every surface does**,
    /// case-insensitively. The explorer compared names exactly, so a
    /// dataset `catalog.lookup` found was "not found" here.
    #[test]
    fn a_purge_finds_its_dataset_whatever_its_case() {
        let entry = crate::dataset::CatalogEntry::builder("MixedCase")
            .home(&crate::Location::parse("https://h/MixedCase/").unwrap())
            .dataset(
                crate::dataset::DatasetConfig::builder("MixedCase")
                    .profile("default", |p| p)
                    .build()
                    .unwrap(),
            )
            .build()
            .unwrap();
        let sources = crate::catalog::CatalogSources::new()
            .with(crate::catalog::CatalogBuilder::named("c").entry(entry).build());
        let catalog = crate::catalog::Catalog::of(&sources);
        let (entry, selected) = super::purge_target(&catalog, "mixedcase", None).unwrap();
        assert_eq!(entry.name(), "MixedCase");
        assert_eq!(selected, ["default"]);
    }

    /// Locate prints a commented per-dataset header, then the cache
    /// directory when present or a `#`-commented note when not — so
    /// shell consumers can filter real paths with `grep -v '^#'`.
    #[test]
    fn locate_lines_header_then_path_or_note() {
        let tmp = tempfile::tempdir().unwrap();
        let cached = tmp.path().join("ds-a");
        std::fs::create_dir_all(&cached).unwrap();

        assert_eq!(
            locate_lines("ds-a:default", tmp.path()),
            vec![
                "# location of ds-a on local system:".to_string(),
                cached.display().to_string(),
            ]
        );
        // Profile suffix is irrelevant — the cache is dataset-keyed.
        assert_eq!(
            locate_lines("ds-a:100k", tmp.path())[1],
            cached.display().to_string()
        );
        assert_eq!(
            locate_lines("ds-b:default", tmp.path()),
            vec![
                "# location of ds-b on local system:".to_string(),
                "# ds-b: not cached".to_string(),
            ]
        );
    }
}
