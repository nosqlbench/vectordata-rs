// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. The e-means recipe: the batch size, the step and the
//! passes a run makes, resolved from its row count, cluster count and
//! epoch budget.
//!
//! The constants are those of the reference implementation (Faiss
//! `contrib/e_means/base.py`), which notes that its shipped fits differ
//! from the coefficients printed in the paper's Table 2.

use crate::ClusterError;

/// The cosine schedule's last step as a fraction of its first
/// (Equation 5).
const ALPHA_MIN_FACTOR: f64 = 0.1;

/// The revival threshold τ: a cluster whose mass is below τ times the
/// mean mass is revived (Algorithm 1, line 9).
const UNUSED_THRESHOLD: f32 = 0.1;

/// At or below this dimension revival is off by default: on 2-d data it
/// costs held-out error.
const NO_REVIVAL_MAX_DIM: usize = 2;

/// At or below this dimension [`BatchLaw::Auto`] picks the quality law.
const AUTO_QUALITY_MAX_DIM: usize = 16;

/// `(C, k exponent, n exponent, T exponent)` of the throughput batch law
/// `B = C · k^a · n^b · T^c` (Equation 7).
const THROUGHPUT_LAW: (f64, f64, f64, f64) = (0.035134, 0.134749, 0.876473, 0.813344);

/// The quality batch law: one eighth of the throughput coefficient.
const QUALITY_LAW: (f64, f64, f64, f64) = (0.00439175, 0.134749, 0.876473, 0.813344);

/// `(C, k, B, n, T exponents)` of the step law
/// `α₀ = C · k^a · B^b · n^c · T^d` (Equation 6).
const ALPHA_LAW: (f64, f64, f64, f64, f64) = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057);

/// Which fitted law chooses the batch size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchLaw {
    /// [`Quality`](Self::Quality) at 16 dimensions or fewer,
    /// [`Throughput`](Self::Throughput) above.
    Auto,
    /// The larger batch: fewer, cheaper updates.
    Throughput,
    /// A batch about eight times smaller: more updates per pass.
    Quality,
}

/// What an e-means run is asked for. [`new`](Self::new) gives the
/// reference defaults; every field can then be set.
#[derive(Debug, Clone, PartialEq)]
pub struct EmeansConfig {
    /// The number of centroids.
    pub k: usize,
    /// The epoch budget T: passes over the data. Fractional budgets are
    /// honoured: 1.5 is a full pass, half a pass, then the closing pass.
    pub epochs: f64,
    /// The batch size B; `None` takes it from [`batch_law`](Self::batch_law).
    pub batch_size: Option<usize>,
    /// The initial step α₀; `None` takes it from the step law at the
    /// resolved batch size.
    pub alpha0: Option<f64>,
    /// The law that chooses B when [`batch_size`](Self::batch_size) is `None`.
    pub batch_law: BatchLaw,
    /// The revival threshold τ, 0 for no revival; `None` is 0.1, or 0 at
    /// 2 dimensions or fewer.
    pub unused_threshold: Option<f32>,
    /// The seed of the initial centroids, the epoch orders and the
    /// donor draws.
    pub seed: u64,
}

impl EmeansConfig {
    /// The reference defaults for `k` centroids: 5 epochs, the batch and
    /// step from the fitted laws, seed 1234.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            epochs: 5.0,
            batch_size: None,
            alpha0: None,
            batch_law: BatchLaw::Auto,
            unused_threshold: None,
            seed: 1234,
        }
    }
}

/// The resolved plan of one e-means run.
///
/// ```
/// use veks_cluster::{BatchLaw, EmeansConfig, Recipe};
///
/// // 50,000 rows of 384 dimensions into 256 clusters, in two epochs
/// let mut config = EmeansConfig::new(256);
/// config.epochs = 2.0;
/// let recipe = Recipe::resolve(50_000, 384, &config).unwrap();
/// assert_eq!(recipe.batch_law, Some(BatchLaw::Throughput)); // above 16 dimensions
/// assert_eq!(recipe.batch_size, 2048);                      // the law's 1712, to a power of two
/// assert!((recipe.alpha0 - 0.4365).abs() < 1e-3);
/// assert_eq!(recipe.pass_rows, [50_000, 50_000]);
/// assert_eq!(recipe.total_steps, 50);                       // 25 batches a pass, the last one short
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    /// Rows per update, B.
    pub batch_size: usize,
    /// The first update's step, α₀.
    pub alpha0: f64,
    /// The law that chose B; `None` when the batch size was given.
    pub batch_law: Option<BatchLaw>,
    /// The revival threshold τ in force; 0 is no revival.
    pub unused_threshold: f32,
    /// Rows read in each pass: whole passes, then a fractional one when
    /// the budget has a fraction, then the closing pass.
    pub pass_rows: Vec<usize>,
    /// Updates the run applies in all.
    pub total_steps: usize,
}

impl Recipe {
    /// The plan for `n` rows of `dim` elements under `config`.
    pub fn resolve(n: usize, dim: usize, config: &EmeansConfig) -> Result<Self, ClusterError> {
        let invalid = |why: String| Err(ClusterError::Invalid(why));
        if n == 0 || config.k == 0 {
            return invalid(format!("{n} rows into {} clusters is not a clustering", config.k));
        }
        if !(config.epochs.is_finite() && config.epochs > 0.0) {
            return invalid(format!("an epoch budget of {} reads nothing", config.epochs));
        }
        if config.batch_size == Some(0) {
            return invalid("a batch of 0 rows updates nothing".into());
        }
        if let Some(a) = config.alpha0
            && !(a > 0.0 && a <= 1.0)
        {
            return invalid(format!("an initial step of {a} is outside (0, 1]"));
        }
        let unused_threshold = match config.unused_threshold {
            None if dim <= NO_REVIVAL_MAX_DIM => 0.0,
            None => UNUSED_THRESHOLD,
            Some(t) if t >= 0.0 => t,
            Some(t) => return invalid(format!("a revival threshold of {t} is negative")),
        };

        let pass_rows = pass_rows(n, config.epochs);
        if pass_rows.iter().sum::<usize>() == 0 {
            return invalid(format!("an epoch budget of {} reads none of {n} rows", config.epochs));
        }
        let (batch_size, batch_law) = match config.batch_size {
            Some(b) => (b.min(n), None),
            None => {
                let law = match config.batch_law {
                    BatchLaw::Auto if dim <= AUTO_QUALITY_MAX_DIM => BatchLaw::Quality,
                    BatchLaw::Auto => BatchLaw::Throughput,
                    given => given,
                };
                (law_batch(n, config.k, config.epochs, law), Some(law))
            }
        };
        let alpha0 = config.alpha0.unwrap_or_else(|| step_law(n, config.k, config.epochs, batch_size));
        let total_steps = pass_rows.iter().map(|rows| rows.div_ceil(batch_size)).sum();
        Ok(Self { batch_size, alpha0, batch_law, unused_threshold, pass_rows, total_steps })
    }

    /// The step of update `step` (from 0): α₀ annealed by a cosine to a
    /// tenth of itself over the run (Equation 5).
    pub fn alpha(&self, step: usize) -> f64 {
        let fraction = step.min(self.total_steps) as f64 / self.total_steps.max(1) as f64;
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * fraction).cos());
        self.alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)
    }
}

/// The batch a fitted law gives: its power law, rounded to a power of
/// two and capped at about half the rows.
fn law_batch(n: usize, k: usize, epochs: f64, law: BatchLaw) -> usize {
    let (c, k_exp, n_exp, t_exp) = if law == BatchLaw::Quality { QUALITY_LAW } else { THROUGHPUT_LAW };
    let raw = c * (k as f64).powf(k_exp) * (n as f64).powf(n_exp) * epochs.powf(t_exp);
    let batch = round_power_of_two(raw);
    // The two caps differ on purpose: each reproduces its fitted recipe.
    let capped = if law == BatchLaw::Quality {
        batch.min(n / 2)
    } else {
        batch.min(round_power_of_two(n as f64 / 2.0))
    };
    capped.min(n).max(1)
}

/// The initial step the step law couples to a batch size, clamped to
/// `[1e-4, 1]`.
fn step_law(n: usize, k: usize, epochs: f64, batch_size: usize) -> f64 {
    let (c, k_exp, b_exp, n_exp, t_exp) = ALPHA_LAW;
    let alpha0 = c
        * (k as f64).powf(k_exp)
        * (batch_size as f64).powf(b_exp)
        * (n as f64).powf(n_exp)
        * epochs.powf(t_exp);
    alpha0.clamp(1e-4, 1.0)
}

/// `value` rounded to the nearer power of two by ratio; 1 at or below 1.
fn round_power_of_two(value: f64) -> usize {
    if value <= 1.0 {
        return 1;
    }
    let low = 2f64.powi(value.log2().floor() as i32);
    let high = 2.0 * low;
    (if value / low < high / value { low } else { high }) as usize
}

/// Rows per pass for a budget of `epochs`: every whole pass but the
/// last, then the fraction of a pass (rounded half to even), then the
/// closing whole pass. Under one epoch, only the fraction.
fn pass_rows(n: usize, epochs: f64) -> Vec<usize> {
    let whole = epochs.floor() as usize;
    let remainder = ((epochs - whole as f64) * n as f64).round_ties_even() as usize;
    if whole == 0 {
        return vec![remainder];
    }
    let mut rows = vec![n; whole - 1];
    if remainder > 0 {
        rows.push(remainder);
    }
    rows.push(n);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(k: usize, epochs: f64, law: BatchLaw) -> EmeansConfig {
        EmeansConfig { epochs, batch_law: law, ..EmeansConfig::new(k) }
    }

    /// The laws at four points, against values computed from the
    /// reference formulas.
    #[test]
    fn the_laws_give_the_reference_batch_and_step() {
        for (n, k, epochs, law, batch, alpha0) in [
            (50_000, 256, 2.0, BatchLaw::Throughput, 2048, 0.436_544_346_962_781_9),
            (1_000_000, 1024, 3.0, BatchLaw::Throughput, 32_768, 0.695_521_169_252_025_8),
            (100_000, 64, 5.0, BatchLaw::Quality, 512, 0.157_942_608_210_299_73),
            (100, 8, 1.0, BatchLaw::Throughput, 2, 0.074_233_278_447_319_36),
        ] {
            let recipe = Recipe::resolve(n, 64, &config(k, epochs, law)).unwrap();
            assert_eq!(recipe.batch_size, batch, "n={n} k={k}");
            assert!((recipe.alpha0 - alpha0).abs() < 1e-12, "n={n} k={k}: {}", recipe.alpha0);
            assert_eq!(recipe.batch_law, Some(law));
        }
    }

    #[test]
    fn auto_picks_the_law_and_the_revival_threshold_by_dimension() {
        let auto = config(64, 5.0, BatchLaw::Auto);
        let low = Recipe::resolve(100_000, 16, &auto).unwrap();
        assert_eq!((low.batch_law, low.unused_threshold), (Some(BatchLaw::Quality), 0.1));
        let high = Recipe::resolve(100_000, 17, &auto).unwrap();
        assert_eq!(high.batch_law, Some(BatchLaw::Throughput));
        assert_eq!(high.batch_size, low.batch_size * 8);
        assert_eq!(Recipe::resolve(100_000, 2, &auto).unwrap().unused_threshold, 0.0);
        let stated = EmeansConfig { unused_threshold: Some(0.25), ..auto };
        assert_eq!(Recipe::resolve(100_000, 2, &stated).unwrap().unused_threshold, 0.25);
    }

    #[test]
    fn a_given_batch_keeps_the_step_law_and_a_given_step_overrides_it() {
        let mut given = EmeansConfig { batch_size: Some(1000), ..EmeansConfig::new(16) };
        let recipe = Recipe::resolve(10_000, 32, &given).unwrap();
        assert_eq!((recipe.batch_size, recipe.batch_law), (1000, None));
        assert_eq!(recipe.alpha0, step_law(10_000, 16, 5.0, 1000));
        given.alpha0 = Some(0.5);
        given.batch_size = Some(1_000_000);
        let recipe = Recipe::resolve(10_000, 32, &given).unwrap();
        assert_eq!((recipe.batch_size, recipe.alpha0), (10_000, 0.5), "a batch is at most every row");
    }

    #[test]
    fn rounding_to_a_power_of_two_is_by_ratio() {
        for (value, want) in [(0.3, 1), (1.0, 1), (1.4, 1), (1.5, 2), (2.9, 4), (2.8, 2), (1712.4, 2048), (1448.0, 1024), (1449.0, 2048)] {
            assert_eq!(round_power_of_two(value), want, "{value}");
        }
    }

    #[test]
    fn a_fractional_budget_is_a_short_pass_before_the_closing_one() {
        assert_eq!(pass_rows(1000, 1.0), [1000]);
        assert_eq!(pass_rows(1000, 3.0), [1000, 1000, 1000]);
        assert_eq!(pass_rows(1000, 2.5), [1000, 500, 1000]);
        assert_eq!(pass_rows(1000, 1.4), [400, 1000]);
        assert_eq!(pass_rows(1000, 0.25), [250]);
        assert_eq!(pass_rows(3, 1.5), [2, 3], "1.5 rows rounds half to even");
        let recipe = Recipe::resolve(1000, 32, &EmeansConfig { epochs: 2.5, batch_size: Some(300), ..EmeansConfig::new(4) }).unwrap();
        assert_eq!(recipe.total_steps, 4 + 2 + 4);
    }

    #[test]
    fn the_step_anneals_from_alpha0_to_a_tenth_of_it() {
        let recipe = Recipe::resolve(1000, 32, &EmeansConfig { alpha0: Some(0.8), batch_size: Some(10), ..EmeansConfig::new(4) }).unwrap();
        assert_eq!(recipe.alpha(0), 0.8);
        assert!((recipe.alpha(recipe.total_steps / 2) - 0.8 * 0.55).abs() < 1e-12);
        assert!((recipe.alpha(recipe.total_steps) - 0.08).abs() < 1e-12);
        assert_eq!(recipe.alpha(recipe.total_steps + 7), recipe.alpha(recipe.total_steps));
        for step in 1..recipe.total_steps {
            assert!(recipe.alpha(step) < recipe.alpha(step - 1), "step {step}");
        }
    }

    #[test]
    fn a_malformed_request_says_what_is_wrong() {
        let wrong = |config: EmeansConfig| Recipe::resolve(100, 8, &config).unwrap_err().to_string();
        assert!(wrong(EmeansConfig { epochs: 0.0, ..EmeansConfig::new(4) }).contains("reads nothing"));
        assert!(wrong(EmeansConfig { epochs: f64::NAN, ..EmeansConfig::new(4) }).contains("reads nothing"));
        assert!(wrong(EmeansConfig { epochs: 0.001, ..EmeansConfig::new(4) }).contains("reads none"));
        assert!(wrong(EmeansConfig { batch_size: Some(0), ..EmeansConfig::new(4) }).contains("batch of 0"));
        assert!(wrong(EmeansConfig { alpha0: Some(1.5), ..EmeansConfig::new(4) }).contains("outside (0, 1]"));
        assert!(wrong(EmeansConfig { unused_threshold: Some(-1.0), ..EmeansConfig::new(4) }).contains("negative"));
        assert!(wrong(EmeansConfig::new(0)).contains("not a clustering"));
    }
}
