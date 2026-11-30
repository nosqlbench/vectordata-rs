# compute partition-profiles

Create one partition profile per label from an existing predicated
dataset.

A partition holds only the base vectors carrying one label, numbered
from zero within the partition, and the queries that select that
label. Its ground truth is exact nearest-neighbor search within the
partition — what an index holding only that label would return — which
makes it an oracle to compare a filtered search against.

## Usage (pipeline step)

```yaml
- id: partition-profiles
  run: compute partition-profiles
  after: [verify-prefiltered-knn]
  base: profiles/base/base_vectors.fvecs
  query: profiles/base/query_vectors.fvecs
  metadata: profiles/base/metadata_content.u8
  predicates: profiles/base/predicates.u8
  neighbors: 100
  metric: L2
```

`veks prepare import` adds this step, the per-partition ground truth
and its verification, and the [label audit](./verify-partition-profiles.md)
when oracle partitions are asked for.

## What it produces

For labels 0 to 11, twelve profiles named `<prefix>_<label>`, the
label zero-padded to the width of the largest:

```
profiles/
├── label_00/
│   ├── base_vectors.fvecs          # the base vectors labelled 0, in base order
│   └── query_vectors.fvecs         # the queries whose predicate is 0, in query order
├── label_01/
│   ├── ...
```

Each is registered in `dataset.yaml` as a partition, with the count of
its base vectors:

```yaml
profiles:
  label_00:
    partition: true
    base_count: 8312
    maxk: 100
    base_vectors: profiles/label_00/base_vectors.fvecs
    query_vectors: profiles/label_00/query_vectors.fvecs
```

The step only extracts and registers. The pipeline then re-expands its
per-profile templates for the new profiles, which is what computes each
partition's `neighbor_indices` and `neighbor_distances` and verifies
them.

## Which queries a partition holds

- With `predicates`: the queries whose predicate is the partition's
  label, in their original order. A partition's ground-truth row `m`
  belongs to the `m`-th such query.
- Without `predicates`, or for a label no query selects: the whole
  query set, as a link to the default profile's file. A row belongs to
  the query at the same ordinal.

When `predicates` is not given the step looks for the default
profile's `metadata_predicates` in `dataset.yaml` and uses it.

## Positions

A partition's base vectors are numbered from zero within the
partition, and its ground truth names those positions. Position `l` of
partition *N* is the `l`-th base vector, in ascending order, whose
label is *N*. No mapping file is written: the order is the mapping.

## Options

| Option | Required | Description |
|--------|----------|-------------|
| `--base` | yes | Base vectors file (the full profile's) |
| `--query` | yes | Query vectors file |
| `--metadata` | yes | The label of each base vector: a scalar file (`u8`, `i32`, …) or a slab, whose first field is the label |
| `--predicates` | no | The label each query selects; discovered from `dataset.yaml` when not given |
| `--neighbors` | yes | k: a partition with fewer base vectors than this is handled by `--on-undersized` |
| `--metric` | yes | Distance metric, passed to the per-partition ground truth |
| `--prefix` | no | Profile name prefix (default: `label`) |
| `--labels` | no | Comma-separated labels to partition (default: all) |
| `--allowed-partitions` | no | Most partitions to create (default: 50) |
| `--on-undersized` | no | For a partition smaller than k: `error` (default), `warn` to skip it, `include` to keep it with padded ground truth |
