# Command Reference

Every command with a working example run against the
[synthetic-1k](../../../crates/veks/tests/fixtures/synthetic-1k/) test fixture.

## Analyze

| Command | Description |
|---------|-------------|
| [analyze describe](./analyze-describe.md) | File format, dimensions, record count, structure |
| [analyze stats](./analyze-stats.md) | Per-dimension statistics |
| [analyze select](./analyze-select.md) | Display specific records by ordinal |
| [analyze find-zeros](./analyze-find-zeros.md) | Scan for near-zero vectors |
| [analyze find-duplicates](./analyze-find-duplicates.md) | Scan for duplicate vectors |
| [analyze explain-predicates](./analyze-explain-predicates.md) | Trace predicate → matching metadata |
| [analyze predicate-forms](./analyze-predicate-forms.md) | Enumerate predicate forms and the indexes each needs |
| [config tag-profiles](./config-tag-profiles.md) | Tag every profile of an existing dataset the way its generators would today |
| [analyze explain-filtered-knn](./analyze-explain-filtered-knn.md) | Full query trace through all pipeline stages |
| [analyze file](./analyze-file.md) | Low-level file metadata |
| [analyze explain-partitions](./analyze-explain-partitions.md) | Trace query through partition oracle creation |
| [analyze check-endian](./analyze-check-endian.md) | Verify byte order |
| [analyze codebook-recall](./analyze-codebook-recall.md) | Inverted-file recall of k-means codebooks, by trainer (e-means, Lloyd) |

## Compute

| Command | Description |
|---------|-------------|
| [compute knn](./compute-knn.md) | Brute-force exact KNN ground truth (G facet) |
| [compute knn-distances](./compute-knn-distances.md) | Recover `neighbor_distances.fvecs` from existing indices + base + query (used when the source ships indices but no distances) |
| [compute prefiltered-knn](./compute-prefiltered-knn.md) | Pre-filter KNN ground truth (F facet) — ACORN `G_K`, perfect recall, top-K of `X_p`. Legacy name `compute filtered-knn` aliases here. |
| [compute postfiltered-knn](./compute-postfiltered-knn.md) | Post-filter KNN ground truth (E facet) — `G ∩ R`, sparse possible, cheap O(K) derivation |
| [compute evaluate-predicates](./compute-evaluate-predicates.md) | Evaluate predicates against metadata |
| [compute partition-profiles](./compute-partition-profiles.md) | Per-label partition profiles with partitioned KNN |
| [compute topics](./compute-topics.md) | Hierarchical spherical k-means topic model: centroids, per-level codes, leaf margin |
| [compute topic-labels](./compute-topic-labels.md) | Readable slugs for every topic cluster (class TF-IDF over sampled passages) |

## Generate

| Command | Description |
|---------|-------------|
| [generate vectors](./generate-vectors.md) | Random vector generation |
| [generate metadata](./generate-metadata.md) | Random integer metadata labels |
| [generate metadata-layout](./generate-metadata-layout.md) | Derive a metadata slab's field layout as the standalone `metadata_layout` slab |
| [generate predicates](./generate-predicates.md) | Predicates: random equality, survey-driven, or stratified families over the survey census |
| [generate vvec-index](./generate-vvec-index.md) | Write the offset index of every variable-length file |
| [generate passages](./generate-passages.md) | Chunk an s2orc-format text corpus into passages.parquet (+ parent manifest) |
| [generate embed](./generate-embed.md) | Embed a parquet text column into npy vectors (candle, Qwen3-Embedding; `embed`/`embed-cuda` features) |

## Transform

| Command | Description |
|---------|-------------|
| [transform enrich-metadata](./transform-enrich-metadata.md) | Derived predicate columns (topics, section class, citation percentile, position, word count, hash bucket) on a passage metadata table |

## Download

| Command | Description |
|---------|-------------|
| [download s2ag](./download-s2ag.md) | S2AG Datasets API bulk files (signed URLs, `S2_API_KEY`, resume) |

## Verify

| Command | Description |
|---------|-------------|
| [verify knn-consolidated](./verify-knn-consolidated.md) | Multi-threaded KNN verification |
| [verify predicates-sqlite](./verify-predicates-sqlite.md) | SQLite oracle verification |
| [verify alignment](./verify-alignment.md) | Row-count/ordinal alignment between artifacts (embed-contract gate) |
| [verify predicate-strata](./verify-predicate-strata.md) | A stratified predicate set's claims against its answer keys, per profile |
| [verify partition-profiles](./verify-partition-profiles.md) | The label audit: every partition profile against the default profile it was cut from |

## Merkle

| Command | Description |
|---------|-------------|
| [merkle summary](./merkle-summary.md) | Merkle tree file summary |
| [merkle create](./merkle-create.md) | Generate merkle hash trees |
| [merkle compare](./merkle-compare.md) | Compare two directory hierarchies by their merkle trees |

## Pipeline Control

| Command | Description |
|---------|-------------|
| [state set](./state-set.md) | Set pipeline variable |
| [veks check](./veks-check.md) | Preflight checks |
| [veks run](./veks-run.md) | Execute pipeline |
| [veks prepare cleanup-profiles](./veks-prepare-cleanup-profiles.md) | Remove sized profiles no stratum names, and profile directories no entry names; the cache is left alone |
| [veks prepare cache-gc](./veks-prepare-cache-gc.md) | Remove cache files nothing in the definition can use; liveness from the manifest, recorded outputs and each command's cache claims |
