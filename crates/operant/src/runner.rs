//! Thin, reusable PPO training loop over [`Ppo`] with explicit step-budget rounding,
//! bounded async enqueue batches, adaptive or fixed stats sampling, and cancellation draining.

use std::time::{Duration, Instant};

use crate::Result;
use crate::env::Env;
use crate::metrics::PpoStats;
use crate::policy::Policy;
use crate::ppo::{Ppo, PpoConfig};

/// How a target environment-step budget is converted into an integer iteration count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BudgetRounding {
    /// Round up (`div_ceil`, at least 1 iteration) so training meets or exceeds the step budget.
    #[default]
    Ceil,
    /// Round down (`/` floored, at least 1 iteration) so training stays within the step budget.
    Floor,
}

/// Converts a `step_budget` into a positive iteration count for `steps_per_iter`.
#[must_use]
pub const fn iters_for_budget(
    step_budget: u64,
    steps_per_iter: u64,
    rounding: BudgetRounding,
) -> usize {
    if steps_per_iter == 0 {
        return 1;
    }
    let raw = match rounding {
        BudgetRounding::Ceil => step_budget.div_ceil(steps_per_iter),
        BudgetRounding::Floor => step_budget / steps_per_iter,
    };
    if raw == 0 { 1 } else { raw as usize }
}

/// Controls how often [`run_ppo`] drains the CUDA stream to read [`PpoStats`] and invoke the callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleCadence {
    /// Read stats every `N` iterations (`N >= 1`).
    FixedIters(usize),
    /// Automatically tune the iteration stride (clamped to `[min_iters, max_iters]`) to match a
    /// target wall-clock sampling interval (e.g. `500 ms` for smooth 2 Hz live dashboards).
    /// Bounds are raised to at least one, and the upper bound is raised to the lower bound if needed.
    Adaptive {
        /// Target wall-clock duration between stats samples.
        target: Duration,
        /// Minimum iterations queued between syncs (keeps async GPU pipelines fed).
        min_iters: usize,
        /// Maximum iterations queued between syncs (bounds cancellation latency).
        max_iters: usize,
    },
}

impl Default for SampleCadence {
    fn default() -> Self {
        Self::Adaptive {
            target: Duration::from_millis(500),
            min_iters: 4,
            max_iters: 50,
        }
    }
}

/// Control flow signal returned by the per-sample callback in [`run_ppo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunControl {
    /// Continue training.
    Continue,
    /// Stop cleanly after this sample (e.g. target score reached).
    Stop,
}

/// Why [`run_ppo`] terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Reached `planned_iters`.
    BudgetReached,
    /// The sample callback returned [`RunControl::Stop`].
    CallbackStopped,
    /// The `should_stop` predicate returned `true`.
    Cancelled,
}

/// Configuration for [`run_ppo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunnerConfig {
    /// Total iterations to execute.
    pub total_iters: usize,
    /// Stats sampling & async batching cadence.
    pub cadence: SampleCadence,
    /// Optional exact iteration interval (e.g. periodic checkpointing) at which `run_ppo` always
    /// drains and invokes `on_sample`, even between normal cadence boundaries.
    pub align_every: Option<usize>,
}

impl RunnerConfig {
    /// Runs an explicit number of iterations with default adaptive (~500 ms) cadence.
    #[must_use]
    pub fn from_iters(total_iters: usize) -> Self {
        Self {
            total_iters: total_iters.max(1),
            cadence: SampleCadence::default(),
            align_every: None,
        }
    }

    /// Computes iterations from `step_budget` and `steps_per_iter` with explicit [`BudgetRounding`].
    #[must_use]
    pub fn from_budget(step_budget: u64, steps_per_iter: u64, rounding: BudgetRounding) -> Self {
        Self::from_iters(iters_for_budget(step_budget, steps_per_iter, rounding))
    }

    /// Sets the sampling cadence.
    #[must_use]
    pub const fn with_cadence(mut self, cadence: SampleCadence) -> Self {
        self.cadence = cadence;
        self
    }

    /// Ensures `on_sample` always fires on exact multiples of `n` (`Some(n)` with `n > 0`),
    /// independent of [`Self::cadence`] (for exact periodic checkpoint or evaluation schedules).
    #[must_use]
    pub const fn with_align_every(mut self, every: Option<usize>) -> Self {
        self.align_every = every;
        self
    }
}

impl From<&PpoConfig> for RunnerConfig {
    /// Derives the runner's iteration budget directly from [`PpoConfig::total_timesteps`] (`Ceil`)
    /// so the training length and cosine learning-rate schedule always agree.
    fn from(cfg: &PpoConfig) -> Self {
        Self::from_budget(
            cfg.total_timesteps,
            cfg.steps_per_iteration(),
            BudgetRounding::Ceil,
        )
    }
}

/// Summary returned when [`run_ppo`] finishes or is stopped early.
#[derive(Clone, Copy, Debug)]
pub struct RunSummary {
    /// Iterations actually completed.
    pub completed_iters: usize,
    /// Iterations originally scheduled.
    pub planned_iters: usize,
    /// Total environment steps completed (`completed_iters * steps_per_iteration`).
    pub total_steps: u64,
    /// Wall-clock duration of the training loop in seconds.
    pub elapsed_secs: f64,
    /// Overall throughput in environment steps per second.
    pub mean_sps: f64,
    /// Reason the loop ended.
    pub stop_reason: StopReason,
}

/// Executes a bounded-async PPO training loop, draining the GPU and reporting any unsampled
/// iterations on completion or cancellation.
pub fn run_ppo<E, M, FStop, FSample>(
    ppo: &mut Ppo<E, M>,
    cfg: RunnerConfig,
    mut should_stop: FStop,
    mut on_sample: FSample,
) -> Result<RunSummary>
where
    E: Env,
    M: Policy,
    FStop: FnMut() -> bool,
    FSample: FnMut(&mut Ppo<E, M>, &PpoStats) -> Result<RunControl>,
{
    let planned_iters = cfg.total_iters.max(1);
    let (mut stride, adaptive) = match cfg.cadence {
        SampleCadence::FixedIters(n) => (n.max(1), None),
        SampleCadence::Adaptive {
            target,
            min_iters,
            max_iters,
        } => {
            let min = min_iters.max(1);
            let max = max_iters.max(min);
            (
                10_usize.clamp(min, max),
                Some((target.as_secs_f64(), min, max)),
            )
        }
    };
    let mut next_sample_iter = stride;
    let mut last_sampled_iter = 0usize;
    let mut completed_iters = 0usize;
    let mut stop_reason = StopReason::BudgetReached;

    let t_start = Instant::now();
    let mut last_sample_t = t_start;

    for it in 0..planned_iters {
        if should_stop() {
            stop_reason = StopReason::Cancelled;
            break;
        }
        ppo.enqueue_iterate()?;
        completed_iters = it + 1;

        let cadence_due = completed_iters >= next_sample_iter;
        let aligned_due = cfg
            .align_every
            .is_some_and(|n| n > 0 && completed_iters.is_multiple_of(n));
        if cadence_due || aligned_due || completed_iters == planned_iters {
            let stats = ppo.read_stats()?;
            let dt = last_sample_t.elapsed().as_secs_f64();
            let d_iters = completed_iters.saturating_sub(last_sampled_iter).max(1);
            last_sample_t = Instant::now();
            last_sampled_iter = completed_iters;

            if cadence_due {
                if let Some((target_secs, min, max)) = adaptive {
                    let secs_per_iter = dt / d_iters as f64;
                    if secs_per_iter.is_finite() && secs_per_iter > 1e-5 {
                        stride = ((target_secs / secs_per_iter).round() as usize).clamp(min, max);
                    }
                }
                next_sample_iter = completed_iters.saturating_add(stride);
            }

            if on_sample(ppo, &stats)? == RunControl::Stop {
                stop_reason = StopReason::CallbackStopped;
                break;
            }
        }
    }

    ppo.synchronize()?;
    if completed_iters > last_sampled_iter {
        let stats = ppo.read_stats()?;
        let _ = on_sample(ppo, &stats)?;
    }

    let elapsed_secs = t_start.elapsed().as_secs_f64();
    let total_steps = completed_iters as u64 * ppo.steps_per_iteration();
    let mean_sps = total_steps as f64 / elapsed_secs.max(1e-6);

    Ok(RunSummary {
        completed_iters,
        planned_iters,
        total_steps,
        elapsed_secs,
        mean_sps,
        stop_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_rounding_is_explicit_and_positive() {
        assert_eq!(iters_for_budget(100, 64, BudgetRounding::Ceil), 2);
        assert_eq!(iters_for_budget(100, 64, BudgetRounding::Floor), 1);
        assert_eq!(iters_for_budget(10, 64, BudgetRounding::Floor), 1);
        assert_eq!(iters_for_budget(128, 64, BudgetRounding::Ceil), 2);
        assert_eq!(iters_for_budget(128, 64, BudgetRounding::Floor), 2);
    }
}
