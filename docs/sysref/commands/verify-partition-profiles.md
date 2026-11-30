# verify partition-profiles

Audit a label-partitioned dataset for internal consistency: every
partition profile against the default profile it was cut from.

Recall measured against such a dataset is only as good as the dataset.
A partition built from the wrong rows, or a ground truth computed
against another base, shows up later as a recall problem in whatever
is being measured, and no tuning fixes it. When this audit passes, a
partition's own ground truth and the default profile's filtered ground
truth name the same neighbors for every query, up to how a tie at the
depth boundary was broken.

## Usage

Audit a whole dataset:

```bash
veks pipeline verify partition-profiles --directory path/to/dataset
```

It stops at the first inconsistency, exits non-zero, and names the
check, the profile and the row:

```
label_gt_matches_filtered_gt: profile 'label_1' row 0: position 1 names base vector 7 of the
default profile, which the filtered ground truth of query 0 does not name and which is not tied
at the depth boundary: its distance is 32.5525 and the boundary is 7.3525004
```

`--all` runs every check and reports each one's first failure on each
profile. `veks check` runs the audit that way for any dataset that
declares partition profiles.

As a pipeline step it runs once per partition, after that partition's
ground truth is computed (`veks prepare import` adds it):

```yaml
- id: verify-partition-audit
  run: verify partition-profiles
  per_profile: true
  after: [verify-knn-partition]
  profile: ${profile_name}
  indices: ${profile_dir}neighbor_indices.ivecs
```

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
| `label_gt_depth_matches_filtered_gt` | for each query carrying the label, its partition truth names as many neighbors as its filtered truth |
| `label_gt_matches_filtered_gt` | and, in the default profile's positions, names the same base vectors but for a boundary tie |
| `label_base_payload_matches` | each partition base vector is the base vector it stands for, bit for bit |
| `label_query_payload_matches` | and likewise each partition query |

The check names are stable.

## How a partition is read

The audit reads a partition by the rule
[`compute partition-profiles`](./compute-partition-profiles.md) writes
one by. A partition holding as many queries as carry its label is
*partitioned*: its row `m` is the `m`-th such query. One holding as
many queries as the default profile is *shared*: its row `q` is query
`q`. Any other count fails `label_query_rows_match_predicates`.

A partition's position `l` is the `l`-th base vector, ascending, that
carries its label. Translating a partition's ground truth through that
order gives positions in the default profile, which is what is
compared with the filtered ground truth.

A label no query selects is not an inconsistency: the writer gives
such a partition the whole query set. The summary names such labels.

## Ties

Base vectors equidistant with a query's k-th neighbor are each a valid
k-th neighbor, so two correct ground truths may differ there. The
audit allows exactly that, and verifies it in both directions:

- an entry the partition names and the filtered truth does not must be
  **at** the boundary distance, **recomputed** from the vectors in the
  published convention of the dataset's metric (squared Euclidean, the
  inner product, the cosine similarity, or the Manhattan distance);
- an entry the filtered truth names and the partition does not must be
  at the boundary by its stored distance, so a partition that swapped
  a strictly nearer neighbor for a tie is caught.

The partition's entry is recomputed because a stored distance would
not do: a mistranslated entry in a row's last slot keeps that slot's
stored distance, which is the boundary.

`--tie-tolerance` (default `1e-4`) is relative: a distance `d` ties a
boundary `b` when `|d - b| <= t * (|b| + 1)`. Stored distances are
32-bit sums in the kernel's accumulation order and the recomputation
is a 64-bit sum.

## Options

| Option | Required | Description |
|--------|----------|-------------|
| `--directory` | no | Dataset directory (default: the workspace) |
| `--profile` | no | Audit this one partition against the default profile |
| `--indices` | no | With `--profile`: that partition's ground truth, when its profile does not declare it yet |
| `--all` | no | Run every check and report each one's first failure per profile |
| `--tie-tolerance` | no | Relative tolerance for a boundary tie (default: `1e-4`) |

Audited for one partition whose ground truth is not there, the command
fails: an audit that compared no ground truth would pass having
checked nothing.
