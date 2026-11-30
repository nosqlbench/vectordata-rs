# veks-cluster

K-means codebook trainers over the [`veks-simd`](https://crates.io/crates/veks-simd)
kernels, in pure Rust.

- **e-means** (`emeans`): mini-batch k-means with an exponential moving
  average of each cluster's mass and position, a cosine-annealed step,
  and a batch size and initial step chosen by fitted power laws in the
  row count, the cluster count and the epoch budget. Under-used clusters
  are revived by splitting well-used ones. Implements Algorithm 1 of
  "E-Means: Scaling Laws for Mini-Batch K-Means"
  (<https://arxiv.org/abs/2611.09501>), following the constants of the
  reference implementation in Faiss `contrib/e_means` (MIT).
- **Lloyd's algorithm** (`lloyd`): the full-batch baseline, from the same
  initial centroids, so the two are compared like for like.
- **Assignment** (`assign`, `objective`): nearest centroid by squared L2
  for every row, across cores.

Both trainers return the same `Clustering` — centroids, last-pass labels
and counts, and per-pass objective, time, imbalance and split counts —
and both report progress through a callback that can cancel the run.

```rust
use veks_cluster::{EmeansConfig, emeans};

// two well-separated groups of 2-d points
let rows: Vec<f32> = (0..64).flat_map(|i| if i % 2 == 0 { [0.0, i as f32 * 1e-3] } else { [9.0, i as f32 * 1e-3] }).collect();
let found = emeans(&rows, 2, &EmeansConfig::new(2), &mut |_| true).unwrap();
assert_eq!(found.counts, [32, 32]);
```

Only Euclidean clustering of `f32` rows is implemented; the reference
implementation's spherical and quantized variants are not.
