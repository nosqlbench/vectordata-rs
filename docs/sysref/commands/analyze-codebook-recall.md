# analyze codebook-recall

Report what a k-means codebook is worth to a vector search, by trainer.

A codebook — `clusters` centroids standing for the base vectors — is
what an inverted-file index is built on. This command trains one with
each trainer, from the same initial centroids, and measures the recall
each gives against the dataset's exact ground truth:

1. **Train** on the base vectors: `emeans` (mini-batch k-means with a
   moving average, `--epochs` passes) and `lloyd` (full-batch,
   `--lloyd-iterations` passes).
2. **File** every base vector under its nearest centroid.
3. **Search**: for each query, scan only the lists of the `probes`
   centroids nearest it, keeping the `neighbors` nearest vectors found.
4. **Score** against `--indices`: the fraction of each query's true
   nearest neighbours returned, and the fraction of the base scanned.

## Usage

```bash
veks analyze codebook-recall --base <file> --query <file> --indices <file>
    [--range '[0..N)'] [--clusters N] [--neighbors K] [--probes 1,2,4,...]
    [--trainers emeans,lloyd] [--epochs 2] [--lloyd-iterations 25]
    [--seed 1234] [--output report.json]
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--base` | required | Base vectors, of any element type that reads exactly as f32 (f32, f16, bf16, 8- and 16-bit integers). May carry a window: `base.fvecs[0..10M)` |
| `--query` | required | Query vectors, of the base's dimension; may carry a window |
| `--range` | none | Window of the base to measure, intersected with a window the base path carries |
| `--indices` | required | Ground-truth neighbour ordinals into the base, one record per query, nearest first |
| `--clusters` | 4·√n | Centroids per codebook: 2 to one per 8 base vectors |
| `--neighbors` | 10, or what the ground truth holds if fewer | Neighbours scored per query |
| `--probes` | `1,2,4,8,16,32,64` | Lists scanned per query; a count above `clusters` scans every list |
| `--trainers` | `emeans,lloyd` | Trainers to measure |
| `--epochs` | 2 | e-means epoch budget; fractions are honoured |
| `--lloyd-iterations` | 25 | Lloyd full passes |
| `--seed` | 1234 | Seed of the initial centroids (shared by the trainers) and of e-means' row orders |
| `--output` | none | Also write the report as JSON |

## Example

200,000 uniform random vectors of 64 dimensions, 1,000 queries, exact
L2 ground truth:

```bash
veks generate vectors --output base.fvecs  --dimension 64 --count 200000 --seed 1
veks generate vectors --output query.fvecs --dimension 64 --count 1000   --seed 2
veks compute knn --base base.fvecs --query query.fvecs \
    --indices indices.ivecs --distances distances.fvecs --neighbors 100 --metric L2
veks analyze codebook-recall --base base.fvecs --query query.fvecs --indices indices.ivecs
```

```
codebook-recall: 200000 base x 64, 1000 queries, recall@10, 1789 lists, L2, 128 threads

  trainer  passes     train            mse  imbalance  empty  splits
  emeans        2     0.41s      17.033958      1.014      0     842
  lloyd        25     1.54s      16.963778      1.013      0       0

  probes emeans recall@10   scanned  lloyd recall@10   scanned
       1           0.0341    0.056%           0.0351    0.056%
       2           0.0569    0.112%           0.0592    0.113%
       4           0.0922    0.225%           0.0938    0.226%
       8           0.1478    0.449%           0.1481    0.452%
      16           0.2249    0.899%           0.2213    0.902%
      32           0.3262    1.800%           0.3277    1.804%
      64           0.4589    3.600%           0.4564    3.606%

recall@10 at 64 of 1789 lists: emeans 0.4589 (trained in 0.41s), lloyd 0.4564 (trained in 1.54s)
```

Uniform random vectors have no clusters to find, so recall is low for
both; what the report shows is that the two codebooks are worth the
same to a search here and one took a quarter of the time to train.

## Reading the report

- **Equal recall at equal scanned fraction in less training time** is
  the better trainer. Compare rows at the same `scanned`, not only the
  same probe count: a codebook with uneven lists scans more per probe.
- **mse** is the mean squared distance from a base vector to its
  centroid, the k-means objective per vector. Lower fits the data
  tighter, which usually, not always, means better recall.
- **imbalance** is `k · Σ size² / n²` over the lists: 1 when they are
  equal. It is also the mean list scanned per probe as a multiple of the
  even share.
- **splits** counts clusters e-means revived by splitting a well-used
  one; Lloyd has none and can leave lists **empty**.
- The summary line reports the largest probe count that scans under a
  tenth of the base.

## Limits

- **Distance is squared L2**, for training and for search. The ground
  truth must rank by L2 too: indices computed with L2, or with cosine or
  dot product over normalized vectors, which rank the same. Ground truth
  from another ranking measures the disagreement between the metrics,
  not the codebook.
- **The whole base is held in memory as f32.** Give it a profile sized
  to the machine.
- **Inverted-file recall only.** Product-quantization codebooks are not
  measured.
- The ground truth must be for this base: an ordinal past its end is
  refused, naming the query. For a windowed base — a sized profile's
  first N vectors of a shared file — ordinals count from the window's
  start, which is how a sized profile's ground truth is written.
