# 5. Commands

All commands are available both as pipeline steps (`run: command path`)
and directly via the CLI (`veks pipeline command path --option=value`).

For working examples with real output, see the
[Command Reference](./commands/README.md) — one page per command,
each run against the synthetic-1k test fixture.

---

## 5.1 Analyze

| Command | Description |
|---------|-------------|
| `analyze describe` | File format, dimensions, record count, structure (uniform/variable) |
| `analyze stats` | Per-dimension statistics (mean, stddev, min, max) |
| `analyze display-histogram` | Value distribution histogram |
| `analyze select` | Display specific records by ordinal |
| `analyze find-zeros` | Scan for near-zero vectors (L2 norm threshold) |
| `analyze find-duplicates` | Scan for duplicate vectors (bitwise equality) |
| `analyze explain-predicates` | Trace predicate → matching metadata with selectivity |
| `analyze predicate-forms` | Enumerate the predicate forms a facet holds and the indexes each needs |
| `analyze explain-filtered-knn` | Full query trace through all pipeline stages |
| `analyze compare-files` | Byte-level comparison of two files |
| `analyze check-endian` | Verify endianness of a vector file |
| `analyze file` | Low-level file metadata |
| `analyze survey` | Survey slab field distributions |
| `analyze codebook-recall` | Train k-means codebooks (e-means, Lloyd) on the base and report each one's inverted-file recall and scanned fraction against the ground truth |

---

## 5.2 Compute

| Command | Description |
|---------|-------------|
| `compute knn` | Brute-force exact KNN ground truth (G facet) |
| `compute knn-distances` | Recover `neighbor_distances.fvecs` from pre-existing `neighbor_indices.ivecs` + base + query (used when the source ships indices but no distances) |
| `compute prefiltered-knn` | Pre-filter KNN ground truth (F facet) — ACORN `G_K`, perfect recall, top-K of `X_p`. Legacy command name `compute filtered-knn` aliases here. |
| `compute postfiltered-knn` | Post-filter KNN ground truth (E facet) — `G ∩ R`, sparse possible, cheap O(K) derivation |
| `compute evaluate-predicates` | Evaluate predicates against metadata → vvec results |
| `compute sort` | Sort vectors for deduplication |
| `compute partition-profiles` | Extract per-label base vectors and register partition profiles |
| `compute topics` | Hierarchical spherical k-means: centroids per level, one code per level per base vector, leaf margin |
| `compute topic-labels` | Class TF-IDF slugs for every cluster of a topic model, from a seeded subset of the passage table |

---

## 5.3 Generate

| Command | Description |
|---------|-------------|
| `generate vectors` | Random vector generation (gaussian, uniform) |
| `generate metadata` | Random integer metadata labels |
| `generate metadata-layout` | The field layout (names and types) of a converted or imported metadata slab, as the standalone slab behind the `metadata_layout` facet |
| `generate predicates` | Predicates: random equality (simple-int-eq), survey-driven, or `stratified` — four families covering every selectivity decade from the survey census |
| `generate vvec-index` | Write the `IDXFOR__` offset index of every variable-length file |
| `generate shuffle` | Random permutation of vector ordinals |
| `generate dataset-json` | Produce dataset.json from dataset.yaml |
| `generate variables-json` | Produce variables.json from variables.yaml |
| `generate dataset-log-jsonl` | Convert dataset.log to JSONL |
| `generate sketch` | Dimension-reduction sketch |
| `generate derive` | Derive new facets from existing data |

---

## 5.4 Verify

| Command | Description |
|---------|-------------|
| `verify knn-consolidated` | Multi-threaded brute-force KNN verification |
| `verify predicates-sqlite` | SQLite oracle verification for predicate results |
| `verify filtered-knn-consolidated` | Verify filtered KNN with tie-break handling |
| `verify predicate-results` | Consolidated predicate verification (slab mode) |
| `verify predicate-strata` | Hold a stratified predicate set's recorded counts, bands and query_in_filter labels against its answer keys at every profile |
| `verify partition-profiles` | The label audit: every partition profile's counts, vectors and ground truth against the default profile, with boundary ties verified by distance |

---

## 5.5 Transform

| Command | Description |
|---------|-------------|
| `transform extract` | Extract vector subsets by ordinal range |
| `transform convert` | Convert between vector formats |
| `transform ordinals` | Apply ordinal permutation |
| `transform enrich-metadata` | Add topic, section-class, citation-percentile, position, word-count and hash-bucket columns to a passage metadata table |

---

## 5.6 Interact

Interactive TUI tools for poking at vector data. These live under
`veks interact` rather than the pipeline command registry because
they're one-shot user-facing surfaces, not composable steps.

| Command | Description |
|---------|-------------|
| `interact explore` | Unified vector-space explorer (norms, distances, eigenvalues, PCA in one TUI) |
| `interact shell`   | REPL for vector files (`info`, `get`, `range`, `dist`, `norm`, `stats`, …) |
| `interact values`  | Scrollable raw-values grid: ordinals × dimensions, decimal-aligned, with sig-digit control, palette/curve cycling, optional L2-normalized view, and walls every 8 dims |

The `values` command exposes vim-style navigation (`hjkl`/arrows
single-step, `HJKL`/PgUp/PgDn page, `[`/`]` first/last row, `0`/`$`
first/last dim), `+`/`-` to adjust significant digits 1–6, `n` to
cycle the heatmap normalization scope (per-vector / per-column /
global / off), `p` to cycle palette, `c` to cycle intensity curve
(linear / sqrt / square / sigmoid), `N` to toggle "show as
L2-normalized", `g` to jump-to-ordinal, `Esc` to back, `q` to quit.
Palettes include color-blind-safe diverging variants
(blue-orange, blue-yellow), Cividis, and the perceptually-uniform
Turbo + Spectrum scatter palettes.

The PCA scatter inside `interact explore` exposes the same `p` /
`c` / palette / curve cycling — defaults to Turbo since the 4D
view's PC4-driven hue benefits most from a high-contrast multi-stop
palette.

## 5.7 Other

| Command | Description |
|---------|-------------|
| `merkle create` | Generate merkle hash trees for data files |
| `merkle verify` | Verify merkle hashes |
| `merkle compare` | Compare two directory hierarchies by their merkle trees (`.mref` or `.mrkl`), file for file by relative path; `generate` builds the trees that are missing |
| `catalog generate` | Write `catalog.json`, `catalog.yaml` and `knn_entries.yaml` at each directory level, listing the `.publish` datasets below; nothing below a `.do_not_catalog` directory is listed. The same generator as `veks prepare catalog generate` |
| `state set` / `state clear` | Pipeline variable management; `state set` with `attribute: true` writes a dataset attribute instead |
| `download huggingface` | Download from Hugging Face Hub |
| `download bulk` | Parallel bulk download (see config below) |
| `veks prepare downgrade --to N` | Downgrade `dataset.yaml` to a lower format version: succeeds exactly when nothing needs the higher one, by textual edit with a backup |
| `veks prepare predicate-sets --form F --levels L` | Declare the grid of uniform predicate sets under each size layer, one shared slab and generator step per level, floored by the census, by textual edit |
| `veks prepare tags --profile SEL --set k=v` | Edit the tags of the profiles a selector names as a change of plan: textual, recorded in the step records, no compute step turns stale |
| `veks prepare readme [PATH]` | Write the README.md scaffold: the standard sections, the definition's facts filled in, a marker wherever a person must write |
| `veks generate docs-html` | Render every Markdown document to a self-contained HTML mirror under `docs/html/`, links rewritten relative to each page; a finalize step, the Markdown being the source of truth |
| `veks prepare cleanup-profiles` | Housekeeping: drop sized profiles no stratum names and profile directories no entry names, without touching the cache |
| `vectordata datasets precache SPEC...` | Bring the facets of the profiles each `<head>[:<selector>]` spec selects into the cache, as one run: every spec resolved first, then one plan, one progress display and one report; `--profile`, `--facet`, `--window`, `--plan`, `--cache-dir`, `--allow-whole-facet` and the `--configdir`/`--catalog`/`--at` catalogs apply to all of them. Command-line only: no `dataset.yaml` key names a precache |
| `veks prepare cache-gc` | Housekeeping: remove cache files nothing in the definition can use — not named by a step, not recorded by a defined step, not claimed by an engine's cache, not a twin of those |

### Bulkdl configuration

The `download bulk` command uses a YAML config file for parallel
downloads with token-expanded URLs:

```yaml
datasets:
 - name: base
   baseurl: 'https://example.com/data/emb_${number}.npy'
   tokens:
    number: [0..409]
   savedir: embeddings/
   tries: 5
   concurrency: 5
```

| Field | Description |
|-------|-------------|
| `name` | Identifier for this download set |
| `baseurl` | URL template with `${token}` placeholders |
| `tokens` | Token ranges; `[0..409]` = 0 through 409 inclusive |
| `savedir` | Local save directory (created automatically) |
| `tries` | Max retry attempts per file |
| `concurrency` | Concurrent download threads |

Existing files are skipped if remote Content-Length matches local size.
