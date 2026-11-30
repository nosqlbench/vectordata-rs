# 3. Catalogs and Publishing

---

## 3.1 Catalog Configuration

Catalogs are lists of locations (HTTP URLs or local paths) where
datasets can be discovered. Configured in
`~/.config/vectordata/catalogs.yaml`:

```yaml
production: https://example.com/datasets/production/
staging: https://internal.example.com/datasets/staging/
local: /mnt/data/local-datasets/
shipped: shipped-catalog.yaml
```

Each key names its catalog; the name is what an ambiguous-dataset
error shows beside each match. The legacy list form (`- <location>`)
is still read, and its entries are named by 0-based index.

Each location must contain (or serve) a `catalog.json` that indexes
the datasets under it, or be a catalog file itself.

- **Relative paths** resolve against the directory holding that
  `catalogs.yaml`, never the process's working directory, so a
  `catalogs.yaml` vendored with a program means the same thing
  wherever it is run from. `~` expands to the home directory.
- **Nesting:** a location that is a directory with its own
  `catalogs.yaml` contributes that file's sources, under that file's
  names. The same holds for a directory passed by path
  (`CatalogSources::add_catalogs`, `--catalogs <dir>`). Any other ad-hoc
  location is named by the next free index.

- **Catalogs a program supplies** join the same set as the configured
  ones, built from entries or content it holds, and behave the same:
  see [§2.2, Registering catalogs at runtime](02-api.md#registering-catalogs-at-runtime).

### When a catalog fails to load

A catalog that cannot be read (the URL does not answer, the file is
gone, it does not parse) never stops a command; the others still load.
Every command says what went wrong on stderr, except shell completion,
whose output would land in the completion list. The explorer shows it
on its status line and marks the catalog with `✗` on the catalogs screen
(Ctrl-G). A catalog named for the run (`--at`, `--catalog`) that fails
is an error: the command exits with status 1.

### CLI management

```bash
veks datasets config catalog add https://example.com/datasets/
veks datasets config catalog list
veks datasets config catalog remove --index 2
```

A URL is saved as written. A path is saved absolute, resolved against
the working directory with `.` and `..` removed and symlinks kept as
named. It is named after the directory it ends in, unless `--name` is
given: `config catalog add .` in `/data/stage` saves `stage:
/data/stage`. `remove` finds a path by the spelling it was added by as
well as the one it was saved as. Entries saved relative by an earlier
release are left as written.

### Disabling a catalog

```bash
vectordata config catalog disable c2
vectordata config catalog enable c2
```

A disabled catalog stays in `catalogs.yaml` but is not read with the
others: no command (`datasets`, `cache`, `explore --dataset`) and no
program running the command line (`shell::run_with_catalogs`,
`shell::Host`) or reading `CatalogSources::configure*` assembles it, so
its datasets are not listed, do not open by name, and do not make a
name they share with an enabled catalog ambiguous. The setting is the
`disabled_catalogs` key of the `settings.yaml` beside that
`catalogs.yaml` (`$VECTORDATA_HOME`, else `~/.config/vectordata`; with
`--configdir <dir>`, `<dir>/settings.yaml`):

```yaml
disabled_catalogs: c2, c3
```

- **Naming it reads it.** `--at c2` reads `c2` in place of the others;
  `--catalog c2` reads it with the enabled ones, where it stands. A
  `--catalog` value that is the name of a configured or program catalog
  names that catalog; a URL or an existing path is a location.
- **Numbers do not shift.** `--at <n>` and `config catalog list`
  count every entry `catalogs.yaml` writes, disabled ones included.
  `config catalog list` marks a disabled catalog `(disabled)`.
- **It names catalogs, not entries.** A program's own catalog
  (`CatalogSources::with`) of a listed name is disabled too; one it
  does not list is not affected. A location given directly
  (`CatalogSources::add_catalogs`, `--catalog <path>`) is never
  disabled.
- **The explorer's picker** reads every catalog, disabled ones
  included, and hides a disabled catalog's rows; its catalogs screen
  (Ctrl-G) turns one on and off and writes the same key.
  `CatalogSources::including_disabled` is that set for a program.

`disable` and `enable` edit that one line of `settings.yaml` and keep
every other byte, comments included. They take a name `catalogs.yaml`
gives (or a nested `catalogs.yaml` it points at, or the host program's
catalogs); any other is refused naming the catalogs there are.
Disabling a disabled catalog, or enabling an enabled one, says so and
succeeds. Like `config set`, they are not held back by
`protect_settings`, which guards only `cache_dir` against an
overwrite.

### Programmatic access

```rust
use vectordata::catalog::sources::CatalogSources;
use vectordata::catalog::resolver::Catalog;

let sources = CatalogSources::new().configure_default();
let catalog = Catalog::of(&sources);
// Each problem met loading is a value naming its catalog; print or log it.
for problem in catalog.diagnostics() {
    eprintln!("{problem}");
}

for entry in catalog.datasets() {
    println!("{} (profiles: {})", entry.name(), entry.profile_names().join(", "));
}

if let Some(entry) = catalog.find_exact("my-dataset") {
    println!("found at: {}", entry.location());
}

// Glob matching
let matches = catalog.match_glob("my-vectors*");
```

---

## 3.1a Attribute overlays

A host states or corrects a dataset's attributes in an overlay, and
every reader of the dataset sees the result: the catalog entry
(`entry.attributes()`, `entry.attribute(key)`), the opened group and
its views (`view.distance()`), `datasets describe`, `list` and
`explore`. `describe` prints each value with its source.

```yaml
# <config_dir>/overlays.yaml
datasets:
  ada002-100k:                  # any dataset of this name
    distance_function: DOT_PRODUCT
    is_normalized: true
    fvec.ncentroids: 300        # a consumer's own key: namespaced, opaque
catalogs:
  bench:                        # only the entry in catalog `bench`
    ada002-100k:
      base_count: 99287
```

A key is a dataset attribute (`distance_function`, `is_normalized`,
`model`, `license`, …), a stated count (`base_count`, `dimension`,
`maxk`), or a consumer's key holding a `.`; any other key is warned
about and ignored. Lowest to highest: the dataset's own attributes,
those inferred from loose files' names, program overlays
(`CatalogSources::with_overlay(Overlay::program(name, yaml)?)?`, in
order — two setting one key for one dataset are refused), and the
user's `overlays.yaml`, read from each configured directory. A
`catalogs.<c>.<name>` block wins over `datasets.<name>` for catalog
`c`. `--at` changes which catalogs are read, not the overlays.

An overlay is believed and checked: a `base_count`, `dimension` or
`maxk` the opened base or ground truth contradicts, and a
`distance_function` the dataset declares otherwise, are each a warning
once per process, naming the file, the key and both values; the
overlay's value stays in force. `describe` marks such a value
`(contradicted: …)` where the listing shows it, and `view.verify()`
reports a contradicted count as V7.

```bash
vectordata config overlay set ada002-100k distance_function DOT_PRODUCT
vectordata config overlay set ada002-100k base_count 99287 --catalog bench
vectordata config overlay unset ada002-100k base_count --catalog bench
vectordata config overlay show [ada002-100k]
```

Edits are line edits that keep every comment. `TestDataGroup::load` on
a path reads no configuration; a program opening by path applies
overlays with `group.with_overlays(&overlays)`, as a `Catalog` does for
every dataset it opens.

## 3.2 Dataset Publishing

Publishing uploads a prepared dataset to a static HTTP server (S3 or
any server supporting Range requests).

### Publish URL binding

A `.publish_url` file in any parent directory sets the publish target:

```
s3://my-bucket/datasets/
```

The URL's scheme selects the transport: `s3://`, `https://`, `http://`
or `file://`. Blank lines and lines starting with `#` are ignored.

A `file://` binding publishes to a local directory:

```
file:///srv/published/datasets/
```

### Rehearsing a publish against a local copy

`veks publish --dry-run` plans against whatever the binding names, so a
publish can be rehearsed with no remote involved: bind the publish root
to a local directory that holds what the remote holds, and run the dry
run. The file selection, the pre-flight checks and the plan are the
ones a run against the remote makes; only the transport differs. The
plan reads the destination's `.publish_url` and `pushlog.jsonl`, one
listing of the publish root, and each directory's `SHA256SUMS`, so the
local copy stands in for the remote exactly when it holds the same
objects, bookkeeping files included. A dry run writes nothing to the
source or the destination, and does not create a destination directory
that is absent.

### Publish workflow

```bash
# Preflight check — verifies everything is ready
veks check

# Publish to the destination the .publish_url names
veks publish
```

### Nested publish roots

When multiple `.publish_url` files exist in the directory hierarchy,
the most interior (closest to the dataset) root wins. Outer roots
are noted as warnings but do not block publishing.

---

## 3.3 Preflight Checks

`veks check` validates dataset readiness:

| Check | What it verifies |
|-------|-----------------|
| `pipeline-execution` | All pipeline steps completed successfully |
| `pipeline-coverage` | Every publishable file is produced by a pipeline step |
| `dataset-attributes` | Required attributes present (distance_function, zero/dup flags) |
| `publish` | .publish_url is valid with supported transport |
| `merkle` | Every data file has a current .mref hash |
| `integrity` | File geometry is correct (stride, dimensions) |
| `catalogs` | catalog.json exists and is current |
| `extraneous-files` | No unaccounted files in the publish tree |

```bash
veks check                    # run all checks
veks check --check-integrity  # run only integrity
veks check --json             # machine-readable output
veks check --clean            # list extraneous files
veks check --clean-files      # remove extraneous files
```

---

## 3.4 Merkle Integrity

Every published data file has a companion `.mref` file containing a
Merkle hash tree. Consumers verify data integrity chunk-by-chunk
during download.

The pipeline generates merkle trees automatically (`generate-merkle`
step). The `veks check --check-merkle` verifier confirms coverage.

---

## 3.5 Prebuffering and Caching

### Cache location

The cache directory must be configured before any HTTP-backed read.
There is no silent fallback — an unconfigured cache produces an
error with paste-ready setup commands.

Configure via the CLI:

```bash
veks datasets config set cache /mnt/fast-storage/vd-cache
```

Or manually in `~/.config/vectordata/settings.yaml`:

```yaml
cache_dir: /mnt/fast-storage/vd-cache
protect_settings: true
```

Other `settings.yaml` keys: `offline` (`config set offline`),
`update_check` (`config set update_check`), `palette` and `curve`
(`config set palette|curve`), `pc_method` and `pc_clusters` (`config
set pc_method|pc_clusters`: how the explorer computes principal
components, `power` or `emeans`, and the clusters `emeans` trains;
`explore --pc-method` and `--pc-clusters` override them),
`disabled_catalogs` (`config catalog
disable|enable`, §3.1), and the TLS-trust lists `trusted_ca_certs` and
`trust_self_signed` (which `config catalog add --trust-self-signed`
adds to).

Resolution order: `--cache-dir` flag (per-command override) >
`cache_dir:` from `settings.yaml`. If neither is set, every API
that needs the cache (`Storage::open_url`, `veks datasets prebuffer`,
…) fails with a `SettingsError::NotConfigured` whose `Display` impl
prints both the `veks` CLI command and the manual `mkdir`+`echo`
sequence the user can paste.

### Prebuffering

Downloads the facets of the selected profiles for offline access,
verified against merkle hashes. The spec names the profiles with a
selector (see 02-api §2.9): a name, `profile=*` for every profile, or an
expression; a spec with no selector is refused naming the spellings.

```bash
vectordata datasets precache my-dataset:default
vectordata datasets precache my-dataset:profile=*
vectordata datasets precache "tessera:size=10m,predicates=uniform*" --plan
vectordata datasets precache my-dataset:default other-dataset:10m
veks datasets precache --dataset my-dataset:default --at https://example.com/datasets/
```

`vectordata datasets precache` takes one or more specs. Several are
fetched as one run: every spec is resolved before anything is fetched,
then one plan, one progress display and one report cover them all, each
facet named `<dataset>:<profile>/<facet>`, and a profile two specs both
select is fetched once. `--profile` applies to every spec, and
`--facet`/`--window`/`--plan` need the specs to select one profile
between them. The library form is `datasets::precache::run_specs`.

### Cache inspection

```bash
veks datasets cache
```

Shows cached datasets with file counts and sizes.
