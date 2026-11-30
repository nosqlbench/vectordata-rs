// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! CLI support. The principal components of the explorer's sample, by a
//! selectable method.
//!
//! Every method ends in the same place — deflated power iteration on a
//! centred, weighted set of points, one pass across cores per iteration
//! — and differs in what the points are:
//!
//! - [`PcMethod::Power`]: the sample itself, every vector at weight 1.
//!   The components are those of the sample's covariance.
//! - [`PcMethod::Emeans`]: the sample is first clustered with e-means
//!   ([`veks_cluster::emeans`]); the points are the centroids, each at
//!   the weight of the vectors it stands for. The components are those
//!   of the *between-cluster* covariance: the variance inside a cluster
//!   is not in them, so their eigenvalues are at most the sample's and
//!   there are at most `clusters − 1` of them.
//!
//! The second is a test bed as much as a method: it runs the codebook
//! trainer a vector-search index would use over the vectors on screen,
//! and reports what it cost.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use super::shared::{dot64, normalize};

/// Clusters the e-means method trains when none are asked for: the low
/// end of the range its batch and step laws were fitted on.
pub(crate) const DEFAULT_PC_CLUSTERS: usize = 256;

/// The fewest clusters worth asking for: one centroid has no spread.
pub(crate) const MIN_PC_CLUSTERS: usize = 2;

/// Epochs the e-means method trains for: the budget at which the
/// trainer's authors report matching a 25-iteration Lloyd run.
const EMEANS_EPOCHS: f64 = 2.0;

/// Vectors per cluster the e-means method keeps at least, so a small
/// sample is not clustered into nearly as many clusters as it has
/// vectors: the lower bound of the trainer's fitted range.
const MIN_ROWS_PER_CLUSTER: usize = 8;

/// Points scored per parallel task in one power-iteration pass.
const POINTS_PER_TASK: usize = 1024;

/// How the explorer computes principal components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum PcMethod {
    /// Power iteration on the sample.
    #[default]
    Power,
    /// e-means on the sample, then power iteration on its centroids.
    Emeans,
}

/// Every method, in the order the explorer cycles through them.
pub(crate) const ALL_PC_METHODS: &[PcMethod] = &[PcMethod::Power, PcMethod::Emeans];

impl PcMethod {
    /// The method's name on the command line and in `settings.yaml`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Power => "power",
            Self::Emeans => "emeans",
        }
    }

    /// The method `name` spells, case-insensitively; `e-means` is read
    /// as `emeans`.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_lowercase().replace('-', "");
        ALL_PC_METHODS.iter().copied().find(|m| m.name() == name)
    }

    /// The method after this one, wrapping.
    pub(super) fn next(self) -> Self {
        let at = ALL_PC_METHODS.iter().position(|&m| m == self).unwrap_or(0);
        ALL_PC_METHODS[(at + 1) % ALL_PC_METHODS.len()]
    }
}

/// What one principal-component computation is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PcPlan {
    /// The method.
    pub(crate) method: PcMethod,
    /// Clusters the e-means method trains, before the sample's size
    /// caps them ([`clusters_for`]).
    pub(crate) clusters: usize,
    /// The seed of the e-means run.
    pub(crate) seed: u64,
}

/// What a computation reports as it goes.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum PcEvent {
    /// What the computation is doing, or a one-line account of a stage
    /// it finished: shown on the status line.
    Stage(String),
    /// The next principal component, largest eigenvalue first.
    Component {
        /// The variance along the component.
        eigenvalue: f64,
        /// The component: a unit vector of the sample's dimension.
        eigenvector: Vec<f64>,
        /// Milliseconds this component took.
        elapsed_ms: f64,
    },
}

/// The clusters the e-means method trains on a sample of `n` vectors
/// when `wanted` are asked for: `wanted`, but no more than leaves
/// [`MIN_ROWS_PER_CLUSTER`] vectors a cluster. Under
/// [`MIN_PC_CLUSTERS`] there is nothing to cluster.
pub(super) fn clusters_for(n: usize, wanted: usize) -> usize {
    wanted.min(n / MIN_ROWS_PER_CLUSTER)
}

/// Compute the principal components of `sample` — vectors of `dim`
/// `f32` elements, row-major — under `plan`, emitting them largest
/// first until `target` components are out or the points run out of
/// rank. `target` is re-read before each component, so raising it while
/// this runs deepens the result. `emit` returning `false` stops the
/// computation.
pub(super) fn compute(
    sample: &[f32],
    dim: usize,
    plan: &PcPlan,
    target: &AtomicUsize,
    emit: &mut dyn FnMut(PcEvent) -> bool,
) {
    let n = sample.len() / dim;
    match plan.method {
        PcMethod::Power => components(sample, None, dim, target, emit),
        PcMethod::Emeans => {
            let k = clusters_for(n, plan.clusters);
            if k < MIN_PC_CLUSTERS {
                if emit(PcEvent::Stage(format!("{n} vectors are too few to cluster; power iteration"))) {
                    components(sample, None, dim, target, emit);
                }
                return;
            }
            let config =
                veks_cluster::EmeansConfig { epochs: EMEANS_EPOCHS, seed: plan.seed, ..veks_cluster::EmeansConfig::new(k) };
            let started = Instant::now();
            let trained = veks_cluster::emeans(sample, dim, &config, &mut |p| {
                emit(PcEvent::Stage(format!("e-means k={k}: update {}/{}", p.step, p.total_steps)))
            });
            let found = match trained {
                Ok(found) => found,
                Err(veks_cluster::ClusterError::Cancelled) => return,
                Err(e) => {
                    emit(PcEvent::Stage(format!("e-means: {e}")));
                    return;
                }
            };
            let objective = found.passes.last().map_or(0.0, |p| p.objective);
            let splits: usize = found.passes.iter().map(|p| p.splits).sum();
            let summary = format!(
                "e-means k={k} {:.2}s mse={:.4} splits={splits}; between-cluster PCs",
                started.elapsed().as_secs_f64(),
                objective / n as f64,
            );
            if !emit(PcEvent::Stage(summary)) {
                return;
            }
            let weights: Vec<f64> = found.counts.iter().map(|&c| c as f64).collect();
            components(&found.centroids, Some(&weights), dim, target, emit);
        }
    }
}

/// The principal components of `points` — rows of `dim` elements, each
/// at its weight (1 when `weights` is `None`) — by deflated power
/// iteration on the weighted covariance: for component `i`, iterate
/// `v ← Σ w (c·v) c / Σ w` over the centred points `c`, orthogonal to
/// the components before it. 15 iterations for the first three
/// components, 5 for the rest. A pass is summed in a fixed order of
/// fixed-size tasks, so the result does not depend on the thread count.
fn components(
    points: &[f32],
    weights: Option<&[f64]>,
    dim: usize,
    target: &AtomicUsize,
    emit: &mut dyn FnMut(PcEvent) -> bool,
) {
    let n = points.len() / dim;
    let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
    let total: f64 = (0..n).map(weight).sum();
    let weighted = (0..n).filter(|&i| weight(i) > 0.0).count();
    if total <= 0.0 || weighted < 2 {
        return;
    }

    let mut mean = vec![0.0f64; dim];
    for (i, point) in points.chunks_exact(dim).enumerate() {
        let w = weight(i);
        for (m, &x) in mean.iter_mut().zip(point) {
            *m += w * x as f64;
        }
    }
    for m in mean.iter_mut() {
        *m /= total;
    }
    let mut centred = points.to_vec();
    for point in centred.chunks_exact_mut(dim) {
        for (x, &m) in point.iter_mut().zip(&mean) {
            *x = (*x as f64 - m) as f32;
        }
    }

    // Centred points span at most one dimension fewer than there are
    // points: past that a component is noise around a zero eigenvalue.
    let rank = (weighted - 1).min(dim);
    let mut found: Vec<Vec<f64>> = Vec::new();
    while found.len() < target.load(Ordering::Relaxed).min(rank) {
        let index = found.len();
        let started = Instant::now();
        let mut v: Vec<f64> = (0..dim).map(|d| ((d * 7 + index * 31 + 13) % 97) as f64 - 48.0).collect();
        normalize(&mut v);
        for _ in 0..if index < 3 { 15 } else { 5 } {
            let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            let partials: Vec<Vec<f64>> = centred
                .par_chunks(POINTS_PER_TASK * dim)
                .enumerate()
                .map(|(task, chunk)| {
                    let mut partial = vec![0.0f64; dim];
                    for (i, c) in chunk.chunks_exact(dim).enumerate() {
                        let scale = weight(task * POINTS_PER_TASK + i) * dot64(c, &v32);
                        for (p, &x) in partial.iter_mut().zip(c) {
                            *p += x as f64 * scale;
                        }
                    }
                    partial
                })
                .collect();
            let mut next = vec![0.0f64; dim];
            for partial in &partials {
                for (a, &p) in next.iter_mut().zip(partial) {
                    *a += p;
                }
            }
            for a in next.iter_mut() {
                *a /= total;
            }
            for prev in &found {
                let along: f64 = next.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (a, &b) in next.iter_mut().zip(prev) {
                    *a -= along * b;
                }
            }
            normalize(&mut next);
            v = next;
        }

        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let squares: Vec<f64> = centred
            .par_chunks(POINTS_PER_TASK * dim)
            .enumerate()
            .map(|(task, chunk)| {
                chunk
                    .chunks_exact(dim)
                    .enumerate()
                    .map(|(i, c)| {
                        let along = dot64(c, &v32);
                        weight(task * POINTS_PER_TASK + i) * along * along
                    })
                    .sum()
            })
            .collect();
        let eigenvalue = squares.iter().sum::<f64>() / total;
        found.push(v.clone());
        let component =
            PcEvent::Component { eigenvalue, eigenvector: v, elapsed_ms: started.elapsed().as_secs_f64() * 1000.0 };
        if !emit(component) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The components `compute` emits under `plan`, with the stages.
    fn run(sample: &[f32], dim: usize, plan: PcPlan, target: usize) -> (Vec<(f64, Vec<f64>)>, Vec<String>) {
        let (mut found, mut stages) = (Vec::new(), Vec::new());
        compute(sample, dim, &plan, &AtomicUsize::new(target), &mut |event| {
            match event {
                PcEvent::Stage(s) => stages.push(s),
                PcEvent::Component { eigenvalue, eigenvector, .. } => found.push((eigenvalue, eigenvector)),
            }
            true
        });
        (found, stages)
    }

    fn power() -> PcPlan {
        PcPlan { method: PcMethod::Power, clusters: DEFAULT_PC_CLUSTERS, seed: 1 }
    }

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>().abs()
    }

    /// Every point of the grid {−1, 0, 1}³ stretched by (3, 2, 1) and
    /// moved off the origin: the covariance is diag(6, 8⁄3, 2⁄3).
    fn stretched_grid() -> Vec<f32> {
        let mut points = Vec::new();
        for a in [-1.0f32, 0.0, 1.0] {
            for b in [-1.0f32, 0.0, 1.0] {
                for c in [-1.0f32, 0.0, 1.0] {
                    points.extend_from_slice(&[3.0 * a + 100.0, 2.0 * b - 7.0, c + 0.5]);
                }
            }
        }
        points
    }

    #[test]
    fn power_iteration_finds_the_axes_of_a_known_covariance() {
        let (found, stages) = run(&stretched_grid(), 3, power(), 3);
        assert!(stages.is_empty(), "power iteration has no stages: {stages:?}");
        assert_eq!(found.len(), 3);
        for (i, want) in [6.0, 8.0 / 3.0, 2.0 / 3.0].into_iter().enumerate() {
            let (eigenvalue, eigenvector) = &found[i];
            assert!((eigenvalue - want).abs() < 1e-3, "PC{}: {eigenvalue} for {want}", i + 1);
            let mut axis = [0.0f64; 3];
            axis[i] = 1.0;
            assert!(cosine(eigenvector, &axis) > 0.999, "PC{} is axis {i}: {eigenvector:?}", i + 1);
        }
    }

    #[test]
    fn components_stop_at_the_target_and_at_the_rank_of_the_points() {
        assert_eq!(run(&stretched_grid(), 3, power(), 2).0.len(), 2);
        assert_eq!(run(&stretched_grid(), 3, power(), 30).0.len(), 3, "three dimensions hold three components");
        // three points in five dimensions span a plane
        let three = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0];
        assert_eq!(run(&three, 5, power(), 5).0.len(), 2);
        assert!(run(&three[..5], 5, power(), 5).0.is_empty(), "one point has no spread");
    }

    #[test]
    fn a_weight_is_that_many_copies_of_the_point() {
        let points = [0.0f32, 0.0, 4.0, 1.0, 1.0, 5.0, 9.0, 2.0];
        let copies = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 1.0, 1.0, 5.0, 1.0, 5.0, 9.0, 2.0];
        let collect = |points: &[f32], weights: Option<&[f64]>| {
            let mut found = Vec::new();
            components(points, weights, 2, &AtomicUsize::new(2), &mut |event| {
                if let PcEvent::Component { eigenvalue, eigenvector, .. } = event {
                    found.push((eigenvalue, eigenvector));
                }
                true
            });
            found
        };
        let (weighted, copied) = (collect(&points, Some(&[3.0, 1.0, 2.0, 1.0])), collect(&copies, None));
        assert_eq!(weighted.len(), 2);
        for (w, c) in weighted.iter().zip(&copied) {
            assert!((w.0 - c.0).abs() < 1e-9 * c.0.max(1.0), "{} against {}", w.0, c.0);
            assert!(cosine(&w.1, &c.1) > 1.0 - 1e-9);
        }
        // a point of weight 0 is not there
        let (with_ghost, without) = (collect(&[0.0, 0.0, 4.0, 1.0, 50.0, 50.0], Some(&[1.0, 1.0, 0.0])), collect(&[0.0, 0.0, 4.0, 1.0], None));
        assert_eq!((with_ghost.len(), without.len()), (1, 1), "two weighted points span a line");
        assert!((with_ghost[0].0 - without[0].0).abs() < 1e-9);
    }

    /// 16 well-separated groups of 40 vectors in 12 dimensions, the
    /// groups spread widest along dimension 0, then 1, then 2.
    fn grouped() -> Vec<f32> {
        let mut rows = Vec::new();
        for i in 0..640usize {
            let g = i % 16;
            let jitter = |salt: usize| ((i * 31 + salt * 17) % 13) as f32 * 0.01;
            for d in 0..12 {
                let centre = match d {
                    0 => (g % 4) as f32 * 30.0,
                    1 => (g / 4) as f32 * 12.0,
                    2 => (g % 2) as f32 * 4.0,
                    _ => 0.0,
                };
                rows.push(centre + jitter(d));
            }
        }
        rows
    }

    #[test]
    fn emeans_components_are_the_between_cluster_ones() {
        let rows = grouped();
        let (exact, _) = run(&rows, 12, power(), 3);
        let plan = PcPlan { method: PcMethod::Emeans, clusters: 16, seed: 3 };
        let (between, stages) = run(&rows, 12, plan, 3);
        assert_eq!(between.len(), 3);
        // the groups carry nearly all the variance here, so the two agree
        for i in 0..2 {
            assert!(cosine(&between[i].1, &exact[i].1) > 0.99, "PC{}: {:?} against {:?}", i + 1, between[i].1, exact[i].1);
            assert!(between[i].0 <= exact[i].0 * (1.0 + 1e-6), "between-cluster variance is at most the sample's");
            assert!(between[i].0 > exact[i].0 * 0.8, "PC{}: {} against {}", i + 1, between[i].0, exact[i].0);
        }
        // progress per update, then one summary before the components
        let summary = stages.last().unwrap();
        assert!(summary.starts_with("e-means k=16 ") && summary.ends_with("between-cluster PCs"), "{summary}");
        assert!(stages.len() > 2 && stages[0].starts_with("e-means k=16: update 1/"), "{stages:?}");
    }

    #[test]
    fn emeans_is_capped_by_the_sample_and_falls_back_when_it_is_tiny() {
        assert_eq!(clusters_for(50_000, 256), 256);
        assert_eq!(clusters_for(640, 256), 80);
        assert_eq!(clusters_for(15, 256), 1);
        // 640 vectors: 80 clusters, so at most 79 components, of 12 dimensions
        let plan = PcPlan { method: PcMethod::Emeans, clusters: 256, seed: 3 };
        let (found, stages) = run(&grouped(), 12, plan, 30);
        assert!(stages.last().unwrap().starts_with("e-means k=80 "), "{stages:?}");
        assert_eq!(found.len(), 12);
        // 9 vectors cannot be clustered: power iteration, and it says so
        let (found, stages) = run(&stretched_grid()[..27], 3, plan, 3);
        assert_eq!(stages, ["9 vectors are too few to cluster; power iteration"]);
        assert!((found[0].0 - 8.0 / 3.0).abs() < 1e-3, "the widest axis left: {}", found[0].0);
    }

    #[test]
    fn a_refused_event_stops_the_computation() {
        let rows = grouped();
        for plan in [power(), PcPlan { method: PcMethod::Emeans, clusters: 16, seed: 3 }] {
            let mut events = 0;
            compute(&rows, 12, &plan, &AtomicUsize::new(10), &mut |_| {
                events += 1;
                events < 2
            });
            assert_eq!(events, 2, "{:?}", plan.method);
        }
    }

    #[test]
    fn a_raised_target_deepens_a_running_computation() {
        let target = AtomicUsize::new(1);
        let mut found = 0;
        compute(&stretched_grid(), 3, &power(), &target, &mut |_| {
            found += 1;
            target.store(3, Ordering::Relaxed);
            true
        });
        assert_eq!(found, 3);
    }

    /// **A pass sums fixed-size tasks in a fixed order**, so one thread
    /// and many give the same bits. The sample spans several tasks.
    #[test]
    fn components_do_not_depend_on_the_thread_count() {
        let rows: Vec<f32> = (0..5 * POINTS_PER_TASK / 2 * 6).map(|i| ((i * 2654435761usize) % 1009) as f32 * 0.37 - 180.0).collect();
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| run(&rows, 6, power(), 4).0);
        let many = rayon::ThreadPoolBuilder::new().num_threads(7).build().unwrap().install(|| run(&rows, 6, power(), 4).0);
        assert_eq!(one.len(), 4);
        assert_eq!(one, many);
    }

    #[test]
    fn method_names_round_trip() {
        for &method in ALL_PC_METHODS {
            assert_eq!(PcMethod::parse(method.name()), Some(method));
            assert_eq!(PcMethod::parse(&method.name().to_uppercase()), Some(method));
        }
        assert_eq!(PcMethod::parse("e-means"), Some(PcMethod::Emeans));
        assert_eq!(PcMethod::parse("svd"), None);
        assert_eq!(PcMethod::default(), PcMethod::Power);
        assert_eq!(PcMethod::Power.next(), PcMethod::Emeans);
        assert_eq!(PcMethod::Emeans.next(), PcMethod::Power);
    }
}
