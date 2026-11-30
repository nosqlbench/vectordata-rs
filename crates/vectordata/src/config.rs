// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! CLI support. Canonical implementation of the user-facing `config` admin
//! commands.
//!
//! Every operation lives here once. Both the in-tree `vectordata`
//! binary and the `veks` CLI dispatch into this module; there is no
//! parallel implementation. Functions print directly to stdout/stderr
//! and return a process-style exit code (`0` on success, non-zero on
//! failure) so callers can simply `std::process::exit(code)`.
//!
//! Operations:
//!
//! - [`show`] — print the active configuration (settings file path,
//!   `cache_dir`, status, used space, protect flag).
//! - [`set_cache`] — write a new `cache_dir` into `settings.yaml`,
//!   honoring `protect_settings: true` unless `force=true`.
//! - [`list_mounts`] — enumerate writable mount points with available
//!   and total space; the standard "where should I put my cache"
//!   helper.
//! - [`add_catalog`], [`remove_catalog`], [`list_catalogs`] —
//!   manage `catalogs.yaml`, the list of catalog sources used by
//!   [`crate::catalog::resolver::Catalog::of`].
//! - [`set_catalog_disabled`] — `config catalog disable`/`enable`:
//!   edit the `disabled_catalogs` setting, the catalogs not assembled.

use std::path::{Path, PathBuf};

use crate::catalog::sources::{CatalogSources, raw_catalog_entries};
use crate::mounts;
use crate::settings::{self, SettingsWriteError, WriteCacheOutcome};

// ─── show ────────────────────────────────────────────────────────────

/// Print the active vectordata configuration. Mirrors the historical
/// `veks datasets config get` output. Returns 0 unconditionally —
/// "no configuration" is informational, not an error.
pub fn show() -> i32 {
    let settings_path = settings::settings_path();
    let cats_path = catalogs_path();
    let config_dir = crate::catalog::sources::config_dir();
    let cats_configured = !raw_catalog_entries(&config_dir).is_empty();

    println!("Configuration: {}", settings_path.display());

    if !settings_path.exists() {
        println!("  (settings file does not exist)");
        println!();
        println!("First-run setup — three quick steps:");
        println!("  1. Pick a cache directory:");
        println!("       vectordata config set cache <path>");
        println!("       (or `vectordata config set cache auto` to choose the largest writable mount)");
        println!("  2. Subscribe to a catalog of published datasets:");
        println!("       vectordata config catalog add <URL-or-path>");
        println!("  3. Browse what's available:");
        println!("       vectordata datasets       # TUI");
        println!("       vectordata datasets list  # text");
        return 0;
    }

    match settings::cache_dir() {
        Ok(cache) => {
            println!("  cache_dir: {}", cache.display());
            if cache.is_dir() {
                println!("  Status:    Active");
                let used = dir_size(&cache);
                println!("  Used:      {}", fmt_bytes(used));
            } else if cache.exists() {
                println!("  Status:    Error — path exists but is not a directory");
            } else {
                println!("  Status:    Not yet created");
            }
        }
        Err(_) => println!("  cache_dir: (not set)"),
    }
    println!("  protect_settings: {}", settings::protect_settings());
    println!("  offline: {}", if settings::offline() { "on" } else { "off" });

    println!();
    println!("Catalogs: {}", cats_path.display());
    if cats_configured {
        // Defer to `list-catalogs` for the actual enumeration — keeps
        // a single source of truth for catalog output.
        let entries = crate::catalog::sources::named_catalog_entries(&config_dir);
        let disabled = settings::disabled_catalogs();
        for (i, e) in entries.iter().enumerate() {
            println!("  {:>3}. {}{}", i + 1, e.location, disabled_mark(&e.name, &disabled));
        }
    } else {
        println!("  (no catalogs configured)");
        println!();
        println!("Add one to discover published datasets:");
        println!("  vectordata config catalog add <URL-or-path>");
    }
    0
}

// ─── get-cache ───────────────────────────────────────────────────────

/// Print the configured `cache_dir` to stdout (one line, no
/// decoration) so it can be captured by `$(vectordata config
/// get-cache)`. Returns 1 with the actionable configuration error on
/// stderr when no `cache_dir:` is configured — distinct from
/// [`show`], which is purely informational.
pub fn get_cache() -> i32 {
    match settings::cache_dir() {
        Ok(p) => { println!("{}", p.display()); 0 }
        Err(e) => { eprintln!("{e}"); 1 }
    }
}

// ─── set-cache ───────────────────────────────────────────────────────

/// Sentinel values for [`set_cache`] that trigger auto-resolution.
/// Both spellings are accepted; `largest-writable-mount` is what the
/// help text advertises and `auto` is the shorter alias.
pub const AUTO_CACHE_SENTINEL_LONG: &str = "largest-writable-mount";
/// Short alias of [`AUTO_CACHE_SENTINEL_LONG`].
pub const AUTO_CACHE_SENTINEL_SHORT: &str = "auto";

/// Write `cache_dir` into `settings.yaml`. Honors
/// `protect_settings: true` unless `force=true`. Creates the target
/// directory if it does not exist.
///
/// When `cache_dir` is `largest-writable-mount` (or the `auto`
/// alias), picks a sensible default:
///
/// - If the largest writable mount is on a different filesystem than
///   `$HOME`, uses `<that-mount>/vectordata-cache/`.
/// - Otherwise (largest mount is the same filesystem as `$HOME`),
///   uses `$HOME/.cache/vectordata/`.
///
/// The "largest" rule looks at available bytes, not total — so a
/// nearly-full big disk loses to a smaller-but-mostly-empty one.
pub fn set_cache(cache_dir: &Path, force: bool) -> i32 {
    let resolved = match resolve_cache_spec(cache_dir) {
        Ok(p) => p,
        Err(e) => { eprintln!("{e}"); return 1; }
    };
    let cache_dir = resolved.as_path();
    match settings::write_cache_dir(cache_dir, force) {
        Ok(WriteCacheOutcome::Wrote) => {
            println!("Configuration updated:");
            println!("  settings.yaml: {}", settings::settings_path().display());
            println!("  cache_dir:     {}", cache_dir.display());
            0
        }
        Ok(WriteCacheOutcome::AlreadySet) => {
            println!("cache_dir already set to {}; settings.yaml unchanged.",
                cache_dir.display());
            0
        }
        Err(SettingsWriteError::Protected { settings_path, existing_cache_dir }) => {
            let existing = existing_cache_dir.as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(not set)".to_string());
            eprintln!("error: refusing to overwrite protected settings at {}.",
                settings_path.display());
            eprintln!("Current cache_dir: {existing}");
            eprintln!("Re-run with --force to overwrite.");
            1
        }
        Err(SettingsWriteError::Io(e)) => {
            eprintln!("error: writing settings: {e}");
            1
        }
    }
}

/// Resolve a `set_cache` input. Pass-through for normal paths;
/// expands [`AUTO_CACHE_SENTINEL_LONG`] / [`AUTO_CACHE_SENTINEL_SHORT`]
/// to a concrete path picked from the live mount table.
fn resolve_cache_spec(input: &Path) -> Result<PathBuf, String> {
    let s = input.to_string_lossy();
    if s == AUTO_CACHE_SENTINEL_LONG || s == AUTO_CACHE_SENTINEL_SHORT {
        let resolved = pick_auto_cache_dir()?;
        println!("auto-resolved cache_dir → {}", resolved.display());
        return Ok(resolved);
    }
    Ok(input.to_path_buf())
}

/// Pick a cache directory based on the live mount table. Delegates
/// to [`settings::auto_resolved_cache_dir`] so the same selection
/// rule applies whether the user types `set-cache auto` or the
/// `cache_dir()` auto-bootstrap kicks in implicitly.
fn pick_auto_cache_dir() -> Result<PathBuf, String> {
    settings::auto_resolved_cache_dir().map(|r| r.path)
}

// ─── list-mounts ─────────────────────────────────────────────────────

pub use crate::mounts::MountInfo;

/// List writable mount points suitable for `cache_dir`. By default
/// hides mounts with less than 100 MiB free; pass `show_all=true` to
/// include them. Returns 0 unconditionally.
pub fn list_mounts(show_all: bool) -> i32 {
    let mounts = mounts::enumerate();
    let min = if show_all { 0 } else { 100 * 1024 * 1024 };

    println!("{:<40} {:>12} {:>12} {:>8}", "Mount Point", "Available", "Total", "Writable");
    println!("{}", "-".repeat(76));

    let mut count = 0;
    for m in &mounts {
        if m.available < min { continue; }
        let display = if m.path.len() > 38 {
            format!("...{}", &m.path[m.path.len() - 35..])
        } else { m.path.clone() };
        println!("{:<40} {:>12} {:>12} {:>8}",
            display, fmt_bytes(m.available), fmt_bytes(m.total),
            if m.writable { "Yes" } else { "No " });
        count += 1;
    }
    if count == 0 {
        println!("No suitable mount points found.");
        if !show_all {
            println!("Pass --all to include mounts with < 100 MiB free.");
        }
    } else {
        println!();
        println!("To set the cache dir: vectordata config set cache <path>");
    }
    0
}

// ─── catalog management ─────────────────────────────────────────────

/// Specifier for [`remove_catalog`]: caller passes either a literal
/// URL/path or a 1-based index from [`list_catalogs`] output.
pub enum RemoveCatalogSpec<'a> {
    /// Match against the recorded URL/path string.
    Source(&'a str),
    /// 1-based index into the catalogs.yaml list.
    Index(usize),
}

fn catalogs_path() -> PathBuf {
    PathBuf::from(crate::catalog::sources::config_dir()).join("catalogs.yaml")
}

/// The configured catalogs, by name, as `catalogs.yaml` writes them:
/// the one reading the config commands share with the catalog loader.
fn load_catalog_entries() -> Vec<crate::catalog::sources::NamedCatalogSource> {
    crate::catalog::sources::named_catalog_entries(&crate::catalog::sources::config_dir())
}

// ── Comment-preserving textual edits ────────────────────────────────
//
// `catalogs.yaml` is a hand-edited file: commenting an entry out (and
// back in) is a normal workflow. Writes therefore NEVER round-trip
// through a YAML serializer — that would discard every comment and
// reflow the user's formatting. Instead, `add` appends one entry line
// and `remove` deletes exactly the matching entry line; every other
// byte of the file is preserved.

/// True when a line is a block-sequence entry (`- value`) — the
/// legacy list form.
fn is_list_entry_line(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("- ") || t == "-"
}

/// `(name, location)` of a top-level map entry line (`name: url`),
/// the default form going forward. Comments and list lines are not
/// map entries.
fn map_entry_line(line: &str) -> Option<(String, String)> {
    let t = line.trim_start();
    if t.starts_with('#') || is_list_entry_line(line) { return None; }
    let (key, value) = t.split_once(':')?;
    let key = key.trim();
    let value = value.trim().trim_matches('"').trim_matches('\'');
    if key.is_empty() || value.is_empty() { return None; }
    Some((key.to_string(), value.to_string()))
}

/// Parse the scalar value of a legacy list entry line, unquoting via
/// the YAML scalar parser so `- "url"` and `- url` compare equal.
fn entry_line_value(line: &str) -> Option<String> {
    let t = line.trim_start().strip_prefix('-')?.trim();
    if t.is_empty() { return None; }
    serde_yaml::from_str::<String>(t).ok()
}

/// Append a catalog entry, preserving the rest of the file
/// byte-for-byte. New entries use the map form (`name: url`) — the
/// default going forward — unless the existing file is a legacy list,
/// where a list line keeps the document a valid sequence. Refuses
/// structures it can't edit line-wise.
fn append_entry_text(content: &str, name: &str, source: &str) -> Result<String, String> {
    let mut has_list = false;
    let mut has_map = false;
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        if is_list_entry_line(line) { has_list = true; continue; }
        if map_entry_line(line).is_some() { has_map = true; continue; }
        return Err(format!(
            "catalogs.yaml contains a line that is neither a list entry nor a \
             name: url mapping ({t:?}); refusing to edit it automatically"));
    }
    if has_list && has_map {
        return Err("catalogs.yaml mixes list and map entries; fix it manually".to_string());
    }
    let mut out = content.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if has_list {
        out.push_str(&format!("- {source}\n"));
    } else {
        out.push_str(&format!("{name}: {source}\n"));
    }
    Ok(out)
}

/// Remove the entry line(s) matching `target` — a legacy list value,
/// a map entry's location, or a map entry's NAME — preserving every
/// other byte (comments and commented-out entries included).
/// Returns `(new_content, removed_any)`.
fn remove_entry_text(content: &str, target: &str) -> (String, bool) {
    let mut removed = false;
    let kept: Vec<&str> = content.lines()
        .filter(|line| {
            let is_match = entry_line_value(line).as_deref() == Some(target)
                || map_entry_line(line)
                    .is_some_and(|(k, v)| k == target || v == target);
            if is_match { removed = true; }
            !is_match
        })
        .collect();
    let mut out = kept.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    (out, removed)
}

/// The structural shape of `catalogs.yaml`, so the explorer can prompt
/// before rewriting a legacy list file (which can't store names) into the
/// name-based map form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogsFormat {
    /// No entries (missing/empty file).
    Empty,
    /// Legacy `- url` sequence — names are synthesized, not storable.
    List,
    /// `name: url` mapping — names persist.
    Map,
    /// Both shapes present — not auto-editable.
    Mixed,
}

/// Classify the on-disk `catalogs.yaml`.
pub fn catalogs_format() -> CatalogsFormat {
    match std::fs::read_to_string(catalogs_path()) {
        Ok(c) => classify_catalogs(&c),
        Err(_) => CatalogsFormat::Empty,
    }
}

fn classify_catalogs(content: &str) -> CatalogsFormat {
    let mut has_list = false;
    let mut has_map = false;
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if is_list_entry_line(line) {
            has_list = true;
        } else if map_entry_line(line).is_some() {
            has_map = true;
        }
    }
    match (has_list, has_map) {
        (true, true) => CatalogsFormat::Mixed,
        (true, false) => CatalogsFormat::List,
        (false, true) => CatalogsFormat::Map,
        (false, false) => CatalogsFormat::Empty,
    }
}

/// Rewrite a legacy list-form `catalogs.yaml` into the name-based map form
/// (`name: url`), deriving a name per entry from its URL and preserving
/// every comment / blank line. Returns the number of entries converted
/// (0 if already map/empty). Refuses a mixed file.
pub fn convert_catalogs_to_map() -> Result<usize, String> {
    convert_catalogs_to_map_at(&catalogs_path())
}

/// [`convert_catalogs_to_map`] on the `catalogs.yaml` at `path`.
fn convert_catalogs_to_map_at(path: &Path) -> Result<usize, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    let (new_content, converted) = list_to_map_text(&content)?;
    if converted > 0 {
        crate::atomic_file::replace_config(path, new_content.as_bytes(), false)
            .map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    Ok(converted)
}

/// Pure core of [`convert_catalogs_to_map`]: list entries become
/// `name: url` (name derived from the URL, deduped), every other line is
/// kept verbatim. A trailing inline comment on a list line is preserved.
fn list_to_map_text(content: &str) -> Result<(String, usize), String> {
    if classify_catalogs(content) == CatalogsFormat::Mixed {
        return Err("catalogs.yaml mixes list and map entries; fix it manually".to_string());
    }
    let mut taken: Vec<String> = Vec::new();
    let mut converted = 0usize;
    let mut out: Vec<String> = Vec::new();
    for line in content.lines() {
        if is_list_entry_line(line)
            && let Some(url) = entry_line_value(line)
        {
            // Preserve any YAML inline comment (" #…") after the value.
            let comment = line.trim_start().strip_prefix('-')
                .and_then(|after| after.find(" #").map(|i| after[i..].to_string()))
                .unwrap_or_default();
            let name = derive_catalog_name(&url, &taken);
            taken.push(name.clone());
            out.push(format!("{name}: {url}{comment}"));
            converted += 1;
            continue;
        }
        out.push(line.to_string());
    }
    let mut joined = out.join("\n");
    if !joined.is_empty() {
        joined.push('\n');
    }
    Ok((joined, converted))
}

/// Derive a symbolic catalog name from its location: the last path
/// segment's stem, lowercased and sanitized to `[a-z0-9-]`. Empty
/// when nothing usable remains — the caller falls back to the
/// made-up enumeration.
fn derive_catalog_name(location: &str, taken: &[String]) -> String {
    let sep = crate::location::is_path_separator;
    let last = location.trim_end_matches(sep).rsplit(sep).next().unwrap_or("");
    let stem = last.rsplit_once('.').map(|(s, _)| s).unwrap_or(last);
    let slug: String = stem.to_lowercase().chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    let base = if slug.is_empty() {
        // Same promotion rule as legacy list files: stringified index.
        taken.len().to_string()
    } else {
        slug
    };
    if !taken.iter().any(|t| t == &base) {
        return base;
    }
    let mut n = 2;
    loop {
        let candidate = format!("{base}-{n}");
        if !taken.iter().any(|t| t == &candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn append_catalog_entry(name: &str, source: &str) -> Result<PathBuf, String> {
    append_catalog_entry_at(&catalogs_path(), name, source)
}

/// [`append_catalog_entry`] on the `catalogs.yaml` at `path`.
fn append_catalog_entry_at(path: &Path, name: &str, source: &str) -> Result<PathBuf, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    let content = if path.is_file() {
        std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?
    } else {
        String::new()
    };
    let new_content = append_entry_text(&content, name, source)?;
    crate::atomic_file::replace_config(path, new_content.as_bytes(), false)
        .map_err(|e| format!("writing {}: {e}", path.display()))?;
    Ok(path.to_path_buf())
}

/// The location a catalog source is saved as: a URL as written; a
/// path made absolute against `cwd`, with `.` and `..` resolved
/// lexically (symlinks are kept as named), so the saved entry resolves
/// from any working directory and names the directory it is in.
fn saved_location(source: &str, cwd: &Path) -> String {
    if source.contains("://") {
        return source.to_string();
    }
    let mut out = PathBuf::new();
    for part in cwd.join(source).components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out.to_string_lossy().into_owned()
}

/// [`saved_location`] against the process's working directory; the
/// source as written when there is none to read.
fn saved_location_here(source: &str) -> String {
    match std::env::current_dir() {
        Ok(cwd) => saved_location(source, &logical_cwd(std::env::var_os("PWD").as_deref().map(Path::new), cwd)),
        Err(_) => source.to_string(),
    }
}

/// The working directory as the user named it: the shell's `$PWD` when
/// it is the same directory as `physical` (the OS's answer, with
/// symlinks resolved: `/private/var/…` for a `/var/…` on macOS), else
/// `physical`. So `catalog add .` saves the spelling the user is in,
/// as LF's "symlinks are kept as named" asks.
fn logical_cwd(pwd: Option<&Path>, physical: PathBuf) -> PathBuf {
    match pwd {
        Some(pwd)
            if pwd.is_absolute()
                && std::fs::canonicalize(pwd).ok().is_some_and(|p| Some(p) == std::fs::canonicalize(&physical).ok()) =>
        {
            pwd.to_path_buf()
        }
        _ => physical,
    }
}

fn remove_catalog_entry(source: &str) -> Result<bool, String> {
    remove_catalog_entry_at(&catalogs_path(), source, &saved_location_here(source))
}

/// [`remove_catalog_entry`] on the `catalogs.yaml` at `path`: the entry
/// whose name or location is `source` as given, else the one saved as
/// `saved` (the location `source` is saved as), so a path is found by
/// the spelling it was added by as well as the one it was saved as.
fn remove_catalog_entry_at(path: &Path, source: &str, saved: &str) -> Result<bool, String> {
    if !path.is_file() { return Ok(false); }
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    let (mut new_content, mut removed) = remove_entry_text(&content, source);
    if !removed && saved != source {
        (new_content, removed) = remove_entry_text(&content, saved);
    }
    if removed {
        crate::atomic_file::replace_config(path, new_content.as_bytes(), false)
            .map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    Ok(removed)
}

// The palette/curve settings configure the `explore` TUI's
// appearance, so the whole surface lives behind the `explore`
// feature — its single authority for the name lists and defaults is
// `crate::explore::palette`, which only compiles with that feature.
// Library consumers without `explore` (e.g. `vecd`) don't see these.

/// Canonical palette names for `config set palette` validation and
/// tab-completion. Delegates to the palette module's single
/// authority so the lists can't drift.
#[cfg(feature = "explore")]
pub fn ui_palette_names() -> Vec<&'static str> {
    crate::explore::palette::ALL_PALETTES.iter().map(|p| p.name()).collect()
}

/// Canonical curve names; see [`ui_palette_names`].
#[cfg(feature = "explore")]
pub fn ui_curve_names() -> Vec<&'static str> {
    crate::explore::palette::ALL_CURVES.iter().map(|c| c.name()).collect()
}

/// Canonical principal-component method names for `config set
/// pc_method` and `explore --pc-method`; see [`ui_palette_names`].
#[cfg(feature = "explore")]
pub fn ui_pc_method_names() -> Vec<&'static str> {
    crate::explore::pca::ALL_PC_METHODS.iter().map(|m| m.name()).collect()
}

/// Print one UI setting (`palette` / `curve` / `pc_method` /
/// `pc_clusters`): the configured value or the project standard when
/// unset.
#[cfg(feature = "explore")]
pub fn get_ui_setting(key: &str) -> i32 {
    let standard = match key {
        "palette" => crate::explore::palette::Palette::default().name().to_string(),
        "curve" => crate::explore::palette::Curve::default().name().to_string(),
        "pc_method" => crate::explore::pca::PcMethod::default().name().to_string(),
        "pc_clusters" => crate::explore::pca::DEFAULT_PC_CLUSTERS.to_string(),
        _ => { eprintln!("unknown UI setting '{key}'"); return 2; }
    };
    match crate::settings::setting_value(key) {
        Some(v) => println!("{v}"),
        None => println!("{standard}"),
    }
    0
}

/// What `config set pc_clusters` saves for `value`: the count, or why
/// it is not one the e-means method can train.
#[cfg(feature = "explore")]
fn pc_clusters_value(value: &str) -> Result<usize, String> {
    let least = crate::explore::pca::MIN_PC_CLUSTERS;
    match value.trim().parse::<usize>() {
        Ok(k) if k >= least => Ok(k),
        _ => Err(format!("pc_clusters '{}' is not a whole number of at least {least}", value.trim())),
    }
}

/// Validate and persist a UI setting (`palette` / `curve` /
/// `pc_method` / `pc_clusters`) to `settings.yaml` via the
/// comment-preserving line editor.
#[cfg(feature = "explore")]
pub fn set_ui_setting(key: &str, value: &str) -> i32 {
    if key == "pc_clusters" {
        return match pc_clusters_value(value).and_then(|k| {
            crate::settings::write_setting(key, &k.to_string()).map(|path| (k, path))
        }) {
            Ok((k, path)) => { println!("{key} = {k}\nSaved to {}", path.display()); 0 }
            Err(e) => { eprintln!("error: {e}"); 1 }
        };
    }
    let valid = match key {
        "palette" => ui_palette_names(),
        "curve" => ui_curve_names(),
        "pc_method" => ui_pc_method_names(),
        _ => { eprintln!("unknown UI setting '{key}'"); return 2; }
    };
    let value = value.trim().to_lowercase();
    if !valid.contains(&value.as_str()) {
        eprintln!("unknown {key} '{value}' (valid: {})", valid.join(", "));
        return 1;
    }
    match crate::settings::write_setting(key, &value) {
        Ok(path) => { println!("{key} = {value}\nSaved to {}", path.display()); 0 }
        Err(e) => { eprintln!("error: {e}"); 1 }
    }
}

/// Print offline mode as it is in effect for this process: `on` / `off`
/// (standard: off), with the environment variable named when it is
/// what decided.
pub fn get_offline() -> i32 {
    let setting = crate::settings::setting_value(crate::settings::OFFLINE_KEY);
    let env = std::env::var(crate::settings::OFFLINE_ENV).ok();
    println!("{}", offline_state_line(setting.as_deref(), env.as_deref()));
    0
}

/// What `config get offline` prints for this settings value and
/// environment value: the state, and the variable when it is what
/// decided. A value the variable does not recognize decides nothing,
/// so it is not named.
fn offline_state_line(setting: Option<&str>, env: Option<&str>) -> String {
    let state = if crate::settings::offline_from(setting, env) { "on" } else { "off" };
    match env {
        Some(v) if offline_env_decides(v) => format!("{state} (from {}={v})", crate::settings::OFFLINE_ENV),
        _ => state.to_string(),
    }
}

/// Whether an [`OFFLINE_ENV`](crate::settings::OFFLINE_ENV) value
/// decides offline mode over the setting: it does when the outcome no
/// longer depends on the setting.
fn offline_env_decides(env: &str) -> bool {
    use crate::settings::offline_from;
    offline_from(Some("on"), Some(env)) == offline_from(Some("off"), Some(env))
}

/// Validate and persist offline mode to `settings.yaml` via the
/// comment-preserving line editor.
pub fn set_offline(value: &str) -> i32 {
    let norm = match value.trim().to_lowercase().as_str() {
        "on" | "true" | "yes" | "1" | "enabled" => "on",
        "off" | "false" | "no" | "0" | "disabled" => "off",
        other => {
            eprintln!("invalid offline value '{other}' (use on or off)");
            return 1;
        }
    };
    match crate::settings::write_setting(crate::settings::OFFLINE_KEY, norm) {
        Ok(path) => {
            println!("offline = {norm}\nSaved to {}", path.display());
            if std::env::var(crate::settings::OFFLINE_ENV).is_ok_and(|v| offline_env_decides(&v)) {
                println!("(note: {} is set in this environment and takes precedence)", crate::settings::OFFLINE_ENV);
            }
            0
        }
        Err(e) => { eprintln!("error: {e}"); 1 }
    }
}

/// Print the update-check switch: `on` / `off` (standard: on).
pub fn get_update_check() -> i32 {
    let enabled = crate::update_check::enabled_setting(
        crate::settings::setting_value(crate::update_check::SETTING_KEY).as_deref());
    println!("{}", if enabled { "on" } else { "off" });
    0
}

/// Validate and persist the update-check switch to `settings.yaml`
/// via the comment-preserving line editor.
pub fn set_update_check(value: &str) -> i32 {
    let norm = match value.trim().to_lowercase().as_str() {
        "on" | "true" | "yes" | "1" | "enabled" => "on",
        "off" | "false" | "no" | "0" | "disabled" => "off",
        other => {
            eprintln!("invalid update_check value '{other}' (use on or off)");
            return 1;
        }
    };
    match crate::settings::write_setting(crate::update_check::SETTING_KEY, norm) {
        Ok(path) => {
            println!("update_check = {norm}\nSaved to {}", path.display());
            0
        }
        Err(e) => { eprintln!("error: {e}"); 1 }
    }
}

/// Verify a catalog source end-to-end before it is accepted:
///
/// 1. The location must parse into at least one dataset entry.
/// 2. The first dataset must pass a **catalog ping** — every facet
///    of its default (or first) profile reachable through the same
///    access layer the runtime uses for real reads. A catalog whose
///    document parses but whose data endpoints are dead or
///    mis-based is refused here instead of failing later at first
///    use.
///
/// Returns the dataset count on success, a human-readable refusal
/// otherwise. Pure with respect to configuration — nothing is read
/// from or written to `catalogs.yaml` — so it is directly testable
/// against a fixture server.
pub fn verify_catalog_source(name: &str, source: &str) -> Result<usize, String> {
    let sources = CatalogSources::new().add_named_catalog(name, source);
    let catalog = crate::datasets::open_catalog(&sources);
    let count = catalog.datasets().len();
    if count == 0 {
        return Err("no datasets found at this location".to_string());
    }
    let first = &catalog.datasets()[0];
    let name = first.name();
    let profiles = first.profile_names();
    let profile = if profiles.contains(&"default") {
        "default".to_string()
    } else {
        profiles.first().map(|p| p.to_string()).unwrap_or_else(|| "default".to_string())
    };
    println!("Verifying endpoint with a catalog ping — dataset '{name}', profile '{profile}':");
    let code = crate::datasets::ping::run_via_catalog(&catalog, name, Some(&profile));
    if code != 0 {
        return Err(format!(
            "catalog ping failed for dataset '{name}' (profile '{profile}') —              the catalog parses but its data endpoint is not serving"));
    }
    Ok(count)
}

/// Outcome of [`try_add_catalog`] on success: either a freshly
/// recorded catalog (with its saved name + dataset count) or a no-op
/// because the same location was already configured.
pub enum AddCatalogOutcome {
    /// The source was verified and appended to `catalogs.yaml`.
    Added {
        /// The symbolic name it was saved under.
        name: String,
        /// Dataset count reported by [`verify_catalog_source`].
        count: usize,
    },
    /// The exact location was already present; nothing changed.
    AlreadyConfigured,
}

/// Non-printing core of [`add_catalog`]: resolve/validate the name,
/// verify the source (parse to ≥1 dataset AND answer a catalog ping),
/// and append it to `catalogs.yaml` byte-preservingly. Returns the
/// outcome on success, or a human-readable error string with nothing
/// saved. Shared by the CLI wrapper and the explorer's catalog editor
/// so both surfaces apply the identical verify-then-save contract.
pub fn try_add_catalog(source: &str, name: Option<&str>) -> Result<AddCatalogOutcome, String> {
    let source = saved_location_here(source);
    let source = source.as_str();
    let entries = load_catalog_entries();
    if entries.iter().any(|e| e.location == source) {
        return Ok(AddCatalogOutcome::AlreadyConfigured);
    }
    let taken: Vec<String> = entries.iter().map(|e| e.name.clone()).collect();
    let name = match name {
        Some(n) => {
            let n = n.trim();
            if n.is_empty() {
                return Err("catalog name is empty".to_string());
            }
            if taken.iter().any(|t| t == n) {
                return Err(format!("catalog name '{n}' is already in use"));
            }
            n.to_string()
        }
        None => derive_catalog_name(source, &taken),
    };
    let count = verify_catalog_source(&name, source).map_err(|e| format!("{source} — {e}"))?;
    append_catalog_entry(&name, source)?;
    Ok(AddCatalogOutcome::Added { name, count })
}

/// Append a catalog source to `catalogs.yaml` **without** verifying it —
/// for the explorer's "save it anyway, disabled" path when verification
/// fails, so a typo'd URL isn't lost and can be fixed in place. Validates
/// the name (non-empty, unique) and refuses an already-configured
/// location, but performs no parse/ping. Returns the saved name.
pub fn force_add_catalog(name: &str, source: &str) -> Result<String, String> {
    let source = saved_location_here(source);
    let source = source.as_str();
    let entries = load_catalog_entries();
    if entries.iter().any(|e| e.location == source) {
        return Err(format!("already configured: {source}"));
    }
    let name = name.trim();
    if name.is_empty() {
        return Err("catalog name is empty".to_string());
    }
    if entries.iter().any(|e| e.name == name) {
        return Err(format!("catalog name '{name}' is already in use"));
    }
    append_catalog_entry(name, source)?;
    Ok(name.to_string())
}

/// Append a catalog source. The source must pass
/// [`verify_catalog_source`] — parse to at least one dataset AND
/// answer a catalog ping — before anything is recorded. Returns 1
/// if verification fails; nothing is saved in that case.
///
/// A path is saved absolute, against the working directory, and named
/// after the directory it ends in unless `name` is given: `add .` in
/// `/data/stage` saves `stage: /data/stage`. A URL is saved as written.
pub fn add_catalog(source: &str, name: Option<&str>) -> i32 {
    add_catalog_ex(source, name, false, false)
}

/// [`add_catalog`] with two opt-in relaxations for registering an endpoint
/// that isn't ready to be probed yet (e.g. a private/self-signed `vecd`
/// namespace you're about to publish *to*):
///
/// - `no_verify` — skip the parse+ping gate and append the source
///   unconditionally (via [`force_add_catalog`]). Lets you name a catalog
///   before any dataset exists there, so later commands can address it by
///   name (`login`/`push --to`/…) without re-pasting the URL.
/// - `trust_self_signed` — record the source's origin under
///   `settings.yaml`'s `trust_self_signed:` list first, so the **insecure**
///   relaxed-TLS mode is in force for it (local dev only). Done before any
///   verification so a verify fetch over a self-signed cert can succeed.
///
/// This makes `config catalog add` the single place a catalog's URL needs
/// to appear on the client side.
pub fn add_catalog_ex(
    source: &str,
    name: Option<&str>,
    no_verify: bool,
    trust_self_signed: bool,
) -> i32 {
    // A path is saved absolute, so every message names what is saved.
    let source = saved_location_here(source);
    let source = source.as_str();
    if trust_self_signed {
        match crate::credentials::origin_of_str(source) {
            Some(origin) => match crate::settings::add_trust_self_signed(&origin) {
                Ok(_) => println!("Trusting self-signed cert for {origin} (relaxed TLS — dev only)."),
                Err(e) => eprintln!("warning: could not record trust_self_signed for {origin}: {e}"),
            },
            None => eprintln!("note: --trust-self-signed ignored — '{source}' has no URL origin"),
        }
    }

    if no_verify {
        let entries = load_catalog_entries();
        if entries.iter().any(|e| e.location == source) {
            println!("Already configured: {source}");
            return 0;
        }
        let taken: Vec<String> = entries.iter().map(|e| e.name.clone()).collect();
        let resolved = match name {
            Some(n) => n.trim().to_string(),
            None => derive_catalog_name(source, &taken),
        };
        return match force_add_catalog(&resolved, source) {
            Ok(n) => {
                println!("Saved as '{n}' (unverified) to {}", catalogs_path().display());
                0
            }
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        };
    }

    match try_add_catalog(source, name) {
        Ok(AddCatalogOutcome::AlreadyConfigured) => {
            println!("Already configured: {source}");
            0
        }
        Ok(AddCatalogOutcome::Added { name, count }) => {
            println!("OK   {source} ({count} dataset(s))");
            println!("Saved as '{name}' to {}", catalogs_path().display());
            0
        }
        Err(e) => {
            eprintln!("FAIL {e}");
            eprintln!("Not saved.");
            1
        }
    }
}

/// `vectordata config overlay set`: set `key: value` for `dataset` (in
/// `catalog`, when given) in `<config_dir>/overlays.yaml`, keeping every
/// comment and every other line. The value is read as YAML.
pub fn overlay_set(config_dir: &Path, catalog: Option<&str>, dataset: &str, key: &str, value: &str) -> i32 {
    let path = crate::overlay::user_overlay_path(config_dir);
    let parsed: serde_yaml::Value = match serde_yaml::from_str(value) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: '{value}' is not a YAML value: {e}");
            return 1;
        }
    };
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let edited = match crate::overlay::set_text(&text, catalog, dataset, key, &parsed) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    if let Err(e) = std::fs::create_dir_all(config_dir).and_then(|()| crate::atomic_file::replace_config(&path, edited.as_bytes(), false)) {
        eprintln!("error: writing {}: {e}", path.display());
        return 1;
    }
    let scope = catalog.map(|c| format!(" in catalog '{c}'")).unwrap_or_default();
    println!("{dataset}{scope}: {key} = {value}  ({})", path.display());
    0
}

/// `vectordata config overlay unset`: remove `key` for `dataset` from
/// `<config_dir>/overlays.yaml`; 1 when the overlay does not set it.
pub fn overlay_unset(config_dir: &Path, catalog: Option<&str>, dataset: &str, key: &str) -> i32 {
    let path = crate::overlay::user_overlay_path(config_dir);
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("Not set: {} has no overlay file", config_dir.display());
        return 1;
    };
    let (edited, removed) = crate::overlay::unset_text(&text, catalog, dataset, key);
    if !removed {
        eprintln!("Not set: {dataset} {key}");
        return 1;
    }
    if let Err(e) = crate::atomic_file::replace_config(&path, edited.as_bytes(), false) {
        eprintln!("error: writing {}: {e}", path.display());
        return 1;
    }
    println!("Removed: {dataset} {key}");
    0
}

/// `vectordata config overlay show`: what `<config_dir>/overlays.yaml`
/// states, for `dataset` or for every dataset, with what reading it
/// reported.
pub fn overlay_show(config_dir: &Path, dataset: Option<&str>) -> i32 {
    let path = crate::overlay::user_overlay_path(config_dir);
    let overlay = match crate::overlay::Overlay::load_user(config_dir) {
        None => {
            println!("No overlay: {} does not exist.", path.display());
            println!("  vectordata config overlay set <dataset> <key> <value>");
            return 0;
        }
        Some(Err(e)) => {
            eprintln!("error: {e}");
            return 1;
        }
        Some(Ok(o)) => o,
    };
    println!("{}", path.display());
    for w in overlay.warnings() {
        println!("  warning: {w}");
    }
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    match dataset {
        Some(name) => {
            let values = overlay.values_for(None, name);
            if values.is_empty() {
                println!("  {name}: nothing stated");
            }
            for (k, v) in values {
                println!("  {name}: {k} = {}", crate::dataset::yaml_edit::render_scalar(&v).unwrap_or_else(|_| format!("{v:?}")));
            }
        }
        None => print!("{text}"),
    }
    0
}

/// Non-printing removal of the `catalogs.yaml` entry whose name,
/// URL/path (or, for legacy list entries, value) equals `target`,
/// preserving every other byte. Returns whether a line was removed.
/// The explorer's catalog editor calls this directly; the CLI's
/// [`remove_catalog`] adds index resolution + console output.
pub fn try_remove_catalog(target: &str) -> Result<bool, String> {
    remove_catalog_entry(target)
}

/// Remove a catalog source by name, URL/path, or 1-based index.
/// Returns 1 if the spec doesn't match anything.
pub fn remove_catalog(spec: RemoveCatalogSpec<'_>) -> i32 {
    let entries = load_catalog_entries();
    let target = match spec {
        RemoveCatalogSpec::Source(s) => s.to_string(),
        RemoveCatalogSpec::Index(n) => {
            if n == 0 || n > entries.len() {
                eprintln!("error: index {n} out of range (1..{})", entries.len());
                return 1;
            }
            let e = &entries[n - 1];
            println!("Removing catalog #{n}: {} ({})", e.name, e.location);
            e.location.clone()
        }
    };
    match remove_catalog_entry(&target) {
        Ok(true) => {
            println!("Removed: {target}");
            // Keep credentials.toml in step with the catalogs: drop any token
            // left with no configured catalog to authenticate.
            let pruned = crate::credentials::prune_orphan_credentials();
            if pruned > 0 {
                println!("Removed {pruned} now-orphaned credential(s).");
            }
            0
        }
        Ok(false) => { eprintln!("Not found: {target}"); 1 }
        Err(e) => { eprintln!("error: {e}"); 1 }
    }
}

/// The `  (disabled)` a catalog listing puts after a catalog the
/// `disabled_catalogs` setting names, or nothing.
fn disabled_mark(name: &str, disabled: &[String]) -> &'static str {
    if disabled.iter().any(|d| d == name) { "  (disabled)" } else { "" }
}

/// Whether [`set_catalog_disabled`] changed the setting.
#[derive(Debug, PartialEq, Eq)]
enum Toggle {
    /// The new `disabled_catalogs` set, to write.
    Changed(std::collections::HashSet<String>),
    /// It already was as asked; nothing to write.
    Already,
}

/// Pure core of `config catalog disable`/`enable`: `disabled` with
/// `name` added (`disable`) or taken out. `known` is every catalog
/// name the setting can name; a name outside it is refused naming
/// them, except that `enable` takes out a name the setting lists
/// though no catalog has it any more.
fn toggle_disabled(known: &[String], disabled: &[String], name: &str, disable: bool) -> Result<Toggle, String> {
    let listed = disabled.iter().any(|d| d == name);
    if !known.iter().any(|k| k == name) && !(listed && !disable) {
        return Err(format!(
            "no catalog named '{name}'; the catalogs are: {}",
            if known.is_empty() { "(none)".to_string() } else { known.join(", ") }
        ));
    }
    if listed == disable {
        return Ok(Toggle::Already);
    }
    let mut set: std::collections::HashSet<String> = disabled.iter().cloned().collect();
    if disable {
        set.insert(name.to_string());
    } else {
        set.remove(name);
    }
    Ok(Toggle::Changed(set))
}

/// Disable (`disable == true`) or enable the catalog `name`:
/// `config catalog disable <name>` / `enable <name>`. A disabled
/// catalog is not assembled by any command or host program; one named
/// for the run (`--at <name>`, `--catalog <name>`) is read all the
/// same. Edits the `disabled_catalogs` line of `settings.yaml` and
/// keeps every other byte, as `config set` does; like `config set`
/// (and unlike a `cache_dir` overwrite) it is not held back by
/// `protect_settings`.
///
/// The names it takes are those of `catalogs.yaml` (the nested names a
/// directory entry contributes included) and of `program`'s catalogs; an
/// unknown name is refused naming them (status 1). Asking for what
/// already holds says so and succeeds.
pub fn set_catalog_disabled(name: &str, disable: bool, program: &CatalogSources) -> i32 {
    let config_dir = crate::catalog::sources::config_dir();
    let mut known: Vec<String> = Vec::new();
    let assembled = CatalogSources::new().configure_optional(&config_dir).extend(program.clone()).including_disabled();
    let written = crate::catalog::sources::named_catalog_entries(&config_dir);
    for n in written.into_iter().map(|e| e.name).chain(assembled.iter().map(|(s, _)| s.name().to_string())) {
        if !known.contains(&n) {
            known.push(n);
        }
    }
    let (done, already) = if disable { ("Disabled", "already disabled") } else { ("Enabled", "not disabled") };
    match toggle_disabled(&known, &settings::disabled_catalogs(), name, disable) {
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
        Ok(Toggle::Already) => {
            println!("Catalog '{name}' is {already}; settings.yaml unchanged.");
            0
        }
        Ok(Toggle::Changed(set)) => match settings::write_disabled_catalogs(&set) {
            Ok(path) => {
                println!("{done} catalog '{name}'.\nSaved to {}", path.display());
                0
            }
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
    }
}

/// List the configured catalog sources with their symbolic names, in
/// `catalogs.yaml` order: the numbers `--at <n>` takes. A catalog the
/// `disabled_catalogs` setting names is listed, marked `(disabled)`.
pub fn list_catalogs() -> i32 {
    let path = catalogs_path();
    let config_dir = crate::catalog::sources::config_dir();
    let entries = crate::catalog::sources::named_catalog_entries(&config_dir);
    let disabled = settings::disabled_catalogs();
    if entries.is_empty() {
        println!("No catalog sources configured.");
        println!();
        println!("Add one with:");
        println!("  vectordata config catalog add <URL-or-path> [--name <name>]");
    } else {
        println!("Configured catalog sources ({}):", entries.len());
        let name_w = entries.iter().map(|e| e.name.len()).max().unwrap_or(8);
        for (i, e) in entries.iter().enumerate() {
            println!("  {:>3}. {:<name_w$}  {}{}", i + 1, e.name, e.location, disabled_mark(&e.name, &disabled));
        }
        println!();
        println!("Catalogs file: {}", path.display());
    }
    0
}

// ─── helpers ─────────────────────────────────────────────────────────

fn fmt_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;
    const TIB: u64 = 1024 * GIB;
    if bytes >= TIB { format!("{:.1} TiB", bytes as f64 / TIB as f64) }
    else if bytes >= GIB { format!("{:.1} GiB", bytes as f64 / GIB as f64) }
    else if bytes >= MIB { format!("{:.1} MiB", bytes as f64 / MIB as f64) }
    else if bytes >= KIB { format!("{:.1} KiB", bytes as f64 / KIB as f64) }
    else { format!("{} B", bytes) }
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) { Ok(e) => e, Err(_) => continue };
        for e in entries.flatten() {
            let p = e.path();
            match e.file_type() {
                Ok(ft) if ft.is_dir() => stack.push(p),
                Ok(_) => {
                    if let Ok(m) = e.metadata() { total += m.len(); }
                }
                _ => {}
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    /// **`config set pc_clusters` saves a count e-means can train**:
    /// a whole number of at least 2, and nothing else.
    #[cfg(feature = "explore")]
    #[test]
    fn pc_clusters_is_a_whole_number_of_at_least_two() {
        assert_eq!(super::pc_clusters_value(" 256 "), Ok(256));
        assert_eq!(super::pc_clusters_value("2"), Ok(2));
        for wrong in ["1", "0", "-4", "2.5", "many", ""] {
            let err = super::pc_clusters_value(wrong).unwrap_err();
            assert!(err.contains("not a whole number of at least 2"), "{wrong}: {err}");
        }
        assert_eq!(super::ui_pc_method_names(), ["power", "emeans"]);
    }

    use super::*;

    /// **`disable`/`enable` change the set only when asked for a
    /// change, and refuse a name no catalog has**, naming the ones
    /// there are; `enable` still takes out a stale name the setting
    /// lists.
    #[test]
    fn toggle_disabled_rules() {
        let v = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let set = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<std::collections::HashSet<_>>();
        let known = v(&["c1", "c2"]);
        assert_eq!(toggle_disabled(&known, &[], "c2", true), Ok(Toggle::Changed(set(&["c2"]))));
        assert_eq!(toggle_disabled(&known, &v(&["c2"]), "c2", true), Ok(Toggle::Already));
        assert_eq!(toggle_disabled(&known, &v(&["c2"]), "c1", true), Ok(Toggle::Changed(set(&["c1", "c2"]))));
        assert_eq!(toggle_disabled(&known, &v(&["c1", "c2"]), "c2", false), Ok(Toggle::Changed(set(&["c1"]))));
        assert_eq!(toggle_disabled(&known, &[], "c2", false), Ok(Toggle::Already));
        let err = toggle_disabled(&known, &[], "c3", true).unwrap_err();
        assert!(err.contains("'c3'") && err.contains("c1, c2"), "{err}");
        assert!(toggle_disabled(&known, &[], "c3", false).is_err());
        assert_eq!(toggle_disabled(&known, &v(&["c3"]), "c3", false), Ok(Toggle::Changed(set(&[]))), "a stale name");
        assert!(toggle_disabled(&[], &[], "c1", true).unwrap_err().contains("(none)"));
    }

    /// **Every `catalogs.yaml` edit replaces the file whole**: a reader
    /// that already has it open keeps reading the old file, never a
    /// truncated one. The explorer's convert-then-add wrote the file in
    /// place twice, and a reader between the two found it empty.
    #[cfg(unix)]
    #[test]
    fn catalogs_yaml_edits_replace_the_file_whole() {
        use std::io::Read;
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("catalogs.yaml");
        let reads_old = |edit: &dyn Fn(&Path)| {
            let before = std::fs::read_to_string(&path).unwrap();
            let mut reader = std::fs::File::open(&path).unwrap();
            edit(&path);
            let mut seen = String::new();
            reader.read_to_string(&mut seen).unwrap();
            assert_eq!(seen, before, "the open file was rewritten in place");
            assert_ne!(std::fs::read_to_string(&path).unwrap(), before, "the edit took effect");
        };
        std::fs::write(&path, "- /a/catalog\n").unwrap();
        reads_old(&|p| assert_eq!(convert_catalogs_to_map_at(p).unwrap(), 1));
        reads_old(&|p| { append_catalog_entry_at(p, "b", "/b/catalog").unwrap(); });
        reads_old(&|p| assert!(remove_catalog_entry_at(p, "/b/catalog", "/b/catalog").unwrap()));
    }

    /// `config get offline` names the environment variable only when it
    /// is what decided: a recognized value, either way; an empty or
    /// unrecognized one leaves the setting in charge and goes unnamed.
    #[test]
    fn offline_state_names_the_variable_only_when_it_decided() {
        assert_eq!(offline_state_line(None, None), "off");
        assert_eq!(offline_state_line(Some("on"), None), "on");
        assert_eq!(offline_state_line(Some("off"), Some("1")), "on (from VECTORDATA_OFFLINE=1)");
        assert_eq!(offline_state_line(Some("on"), Some("off")), "off (from VECTORDATA_OFFLINE=off)");
        assert_eq!(offline_state_line(Some("on"), Some("")), "on");
        assert_eq!(offline_state_line(Some("on"), Some("maybe")), "on", "an unrecognized value decides nothing");
    }

    const HAND_EDITED: &str = "\
# my catalogs — keep sorted
- https://a.example/cat/
# temporarily disabled:
# - https://b.example/cat/

- https://c.example/cat/
";

    /// `config catalog add` must never disturb existing bytes —
    /// comments and commented-out entries are a normal hand-edit
    /// workflow and were previously destroyed by a serde round-trip.
    #[test]
    fn append_preserves_comments_and_formatting() {
        // Legacy list file → stays a list (a map line would break the
        // YAML document); comments untouched.
        let out = append_entry_text(HAND_EDITED, "dx", "https://d.example/cat/").unwrap();
        assert!(out.starts_with(HAND_EDITED),
            "existing content must be byte-identical:\n{out}");
        assert!(out.ends_with("- https://d.example/cat/\n"));
    }

    #[test]
    fn append_uses_map_form_going_forward() {
        // Empty file → map form (the default going forward).
        assert_eq!(append_entry_text("", "prot", "https://x/").unwrap(),
            "prot: https://x/\n");
        // Existing map file → map form, comments preserved.
        let existing = "# main\nprot: https://a/\n";
        let out = append_entry_text(existing, "lab", "https://b/").unwrap();
        assert_eq!(out, "# main\nprot: https://a/\nlab: https://b/\n");
        // Existing list file → list line for document validity.
        let out = append_entry_text("- https://a/", "x", "https://x/").unwrap();
        assert_eq!(out, "- https://a/\n- https://x/\n");
    }

    #[test]
    fn list_converts_to_map_preserving_comments() {
        // A legacy list file with comments + an inline comment.
        let content = "# my catalogs\n- https://h/glove/   # the big one\n- /data/local-lab\n";
        let (out, n) = list_to_map_text(content).unwrap();
        assert_eq!(n, 2);
        // List entries become `name: url` (name derived from the URL);
        // comments are kept (inline-comment spacing normalizes to one space).
        assert_eq!(
            out,
            "# my catalogs\nglove: https://h/glove/ # the big one\nlocal-lab: /data/local-lab\n"
        );
        // Already map form → no conversion, bytes unchanged in count terms.
        let (_, n2) = list_to_map_text("prot: https://a/\n").unwrap();
        assert_eq!(n2, 0);
        // Empty → nothing.
        assert_eq!(list_to_map_text("").unwrap(), (String::new(), 0));
        // Mixed → refused.
        assert!(list_to_map_text("- https://a/\nx: https://b/\n").is_err());
    }

    #[test]
    fn classify_detects_shape() {
        assert_eq!(classify_catalogs(""), CatalogsFormat::Empty);
        assert_eq!(classify_catalogs("# only comments\n"), CatalogsFormat::Empty);
        assert_eq!(classify_catalogs("- https://a/\n"), CatalogsFormat::List);
        assert_eq!(classify_catalogs("x: https://a/\n"), CatalogsFormat::Map);
        assert_eq!(classify_catalogs("- https://a/\nx: https://b/\n"), CatalogsFormat::Mixed);
    }

    #[test]
    fn remove_matches_map_name_or_location() {
        let content = "# keep\nprot: https://a/\nlab: https://b/\n";
        let (out, removed) = remove_entry_text(content, "prot");
        assert!(removed);
        assert!(out.contains("# keep") && out.contains("lab:") && !out.contains("prot"));
        let (out2, removed2) = remove_entry_text(content, "https://b/");
        assert!(removed2);
        assert!(out2.contains("prot:") && !out2.contains("lab"));
    }

    #[test]
    fn saved_location_makes_a_path_absolute_and_keeps_a_url() {
        // An absolute root for this platform, and the path it gives.
        let root = if cfg!(windows) { r"C:\" } else { "/" };
        let path = |parts: &[&str]| -> String {
            parts.iter().fold(PathBuf::from(root), |p, part| p.join(part)).to_string_lossy().into_owned()
        };
        let cwd = PathBuf::from(path(&["data", "stage"]));
        assert_eq!(saved_location(".", &cwd), path(&["data", "stage"]));
        assert_eq!(saved_location("./", &cwd), path(&["data", "stage"]));
        assert_eq!(saved_location("..", &cwd), path(&["data"]));
        assert_eq!(saved_location("sub/../cat.yaml", &cwd), path(&["data", "stage", "cat.yaml"]));
        assert_eq!(saved_location(&format!("{}/./x/", path(&["abs"])), &cwd), path(&["abs", "x"]));
        assert_eq!(saved_location("https://h/x/../catalog.json", &cwd), "https://h/x/../catalog.json");
        // The name follows from the saved form.
        assert_eq!(derive_catalog_name(&saved_location(".", &cwd), &[]), "stage");
    }

    /// **`.` is saved as the directory the user is in, by its name**:
    /// the shell's `$PWD` when it is the same directory as the OS's
    /// resolved one, else the resolved one.
    #[cfg(unix)]
    #[test]
    fn the_working_directory_keeps_the_name_it_was_entered_by() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let physical = std::fs::canonicalize(&real).unwrap();
        assert_eq!(logical_cwd(Some(&link), physical.clone()), link);
        assert_eq!(logical_cwd(None, physical.clone()), physical);
        // A $PWD naming another directory is stale, and not used.
        assert_eq!(logical_cwd(Some(tmp.path()), physical.clone()), physical);
        assert_eq!(logical_cwd(Some(Path::new("relative")), physical.clone()), physical);
    }

    #[test]
    fn remove_matches_the_saved_spelling_when_the_given_one_is_absent() {
        let text = "stage: /data/stage\nother: /x\n";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("catalogs.yaml");
        std::fs::write(&path, text).unwrap();
        assert!(remove_catalog_entry_at(&path, ".", "/data/stage").unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "other: /x\n");
        assert!(!remove_catalog_entry_at(&path, ".", "/data/stage").unwrap());
    }

    #[test]
    fn derive_catalog_name_slugs_and_enumerates() {
        assert_eq!(derive_catalog_name("https://h/x/protected-catalog.yaml", &[]),
            "protected-catalog");
        assert_eq!(derive_catalog_name("/data/catalogs/lab/", &[]), "lab");
        // Collision → numbered suffix.
        assert_eq!(derive_catalog_name("/x/lab", &["lab".to_string()]), "lab-2");
        // Nothing usable → stringified index (the promotion rule).
        assert_eq!(derive_catalog_name("///", &["a".to_string()]), "1");
    }

    #[test]
    fn append_refuses_unrecognized_structure() {
        let err = append_entry_text("catalogs:\n  - https://a/\n", "x", "https://x/")
            .unwrap_err();
        assert!(err.contains("mixes") || err.contains("refusing"), "{err}");
    }

    /// Removal drops exactly the matching entry line; comments —
    /// including a commented-out copy of the same URL — survive.
    #[test]
    fn remove_preserves_comments_including_commented_twin() {
        let content = "\
# header comment
- https://a.example/cat/
# - https://a.example/cat/   (disabled mirror)
- \"https://b.example/cat/\"
";
        let (out, removed) = remove_entry_text(content, "https://a.example/cat/");
        assert!(removed);
        assert!(out.contains("# header comment"));
        assert!(out.contains("# - https://a.example/cat/"),
            "commented twin must survive: {out}");
        assert!(!out.lines().any(|l| l == "- https://a.example/cat/"));
        // Quoted entries compare by parsed value.
        let (out2, removed2) = remove_entry_text(&out, "https://b.example/cat/");
        assert!(removed2, "quoted entry must match by value");
        assert!(!out2.contains("b.example"));
    }

    #[test]
    fn remove_of_absent_entry_changes_nothing() {
        let (out, removed) = remove_entry_text(HAND_EDITED, "https://nope/");
        assert!(!removed);
        assert_eq!(out, HAND_EDITED);
    }
}
