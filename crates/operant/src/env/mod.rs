//! GPU-resident environment contract ([`Env`]), declarative [`EnvSpec`], per-step [`StepIo`],
//! and reusable [`EnvHarness`].
//!
//! The trainer owns the step I/O tensors ([`StepIo`]) and records, per rollout step, its policy kernel followed
//! by [`Env::record_step`] into one CUDA graph. Envs own their simulation state as device tensors.

mod harness;
mod spec;

use std::sync::Arc;

pub use cuda_async::cuda_graph::Scope;
pub use cuda_async::error::DeviceError;
use cutile::prelude::*;

pub use crate::metrics::{MAX_METRICS, MetricAgg, MetricSpec, SlotTag, metric_stride};
use crate::{CudaStream, Error, GpuTensor, Result};

pub use harness::{EnvHarness, StepSnapshot};
pub(crate) use spec::RewardWeightTable;
pub use spec::{EnvLayout, EnvSpec, MAX_OBS_DIM, ROW, RoleRange, SlotGrid};

/// Safely copies a contiguous 2D `[rows, cols]` `f32` device tensor (`cols` power of two) on `stream`.
///
/// Intended for [`Env::reset`] implementations so custom environments can reset device state and
/// initial observations without writing raw `unsafe` kernel launches.
pub fn copy_tensor_2d(
    stream: &Arc<CudaStream>,
    dst: &mut GpuTensor<f32>,
    src: &GpuTensor<f32>,
) -> Result<()> {
    let shape = dst.shape();
    if shape.len() != 2 || shape != src.shape() {
        return Err(Error::Config(format!(
            "copy_tensor_2d requires matching 2D shapes, got dst={shape:?} src={:?}",
            src.shape()
        )));
    }
    let rows = shape[0] as usize;
    let cols = shape[1] as usize;
    if rows == 0 || cols == 0 || !cols.is_power_of_two() {
        return Err(Error::Config(format!(
            "copy_tensor_2d requires non-empty rows and power-of-two cols, got [{rows}, {cols}]"
        )));
    }
    let expected_strides = [cols as i32, 1];
    if dst.strides() != expected_strides || src.strides() != expected_strides {
        return Err(Error::Config(
            "copy_tensor_2d requires contiguous row-major tensors".into(),
        ));
    }
    let bm = 1usize << rows.trailing_zeros().min(4);
    // SAFETY: `rows` is a non-zero multiple of `bm`, `cols` is a power of two, and both tensors
    // are validated contiguous `[rows, cols]` `f32` buffers.
    unsafe {
        crate::kernels::copy_row(dst.partition([bm, cols]), src)
            .generics(crate::generics!["f32", bm, cols])
            .sync_on(stream)?;
    }
    Ok(())
}

pub(crate) fn into_device_err(err: Error) -> DeviceError {
    match err {
        Error::Device(d) => d,
        other => DeviceError::Launch(other.to_string()),
    }
}

/// Records `rew_out[i] = sum_k step_m[i, k] * weights[i, k]` into `scope` (`stride in {1,2,4,8,16}`).
pub(crate) fn record_combine_rewards(
    scope: &Scope,
    rew_out: &mut GpuTensor<f32>,
    step_m: &GpuTensor<f32>,
    weights: &GpuTensor<f32>,
    bm: usize,
    stride: usize,
) -> core::result::Result<(), DeviceError> {
    if stride == 1 {
        // SAFETY: `num_envs % bm == 0` and all three tensors are validated contiguous `[num_envs, 1]`.
        unsafe {
            scope.record(
                crate::kernels::combine_rewards_1(rew_out.partition([bm, 1]), step_m, weights)
                    .generics(crate::generics![bm]),
            )?;
        }
    } else {
        // SAFETY: `num_envs % bm == 0`, `stride` is a power of two in `2..=16`, `rew_out` is
        // `[num_envs, 1]`, and `step_m`/`weights` are validated contiguous `[num_envs, stride]`.
        unsafe {
            scope.record(
                crate::kernels::combine_rewards(rew_out.partition([bm, 1]), step_m, weights)
                    .generics(crate::generics![bm, stride]),
            )?;
        }
    }
    Ok(())
}

/// Trainer-owned per-step I/O for all `N` env slots.
#[derive(Debug)]
pub struct StepIo<'a> {
    /// Validated device layout for this environment (`num_envs`, `obs_dim`, `obs_stride`, `n_actions`, metrics).
    pub layout: EnvLayout,
    /// `[N, obs_stride]` (`obs_stride = obs_dim.next_power_of_two().max(16)`); columns `obs_dim..obs_stride` stay `0.0`.
    pub obs: &'a mut GpuTensor<f32>,
    /// Optional `[N, layout.critic_obs_stride()]` centralized observations, in actor slot order.
    /// Write these alongside `obs` during reset and step. Keep padding zero.
    pub critic_obs: Option<&'a mut GpuTensor<f32>>,
    /// Pre-reset actor observations on timeout. Shape and padding match `obs`.
    /// Present for exact time-limit bootstrapping with a local critic.
    pub final_obs: Option<&'a mut GpuTensor<f32>>,
    /// Pre-reset centralized critic observations on timeout. Shape and padding match `critic_obs`.
    pub final_critic_obs: Option<&'a mut GpuTensor<f32>>,
    /// `[N, layout.action_stride()]`. For discrete actions, the only column is the sampled index.
    /// Multi-discrete rows contain one zero-based index per branch. Continuous components are
    /// in `[-1, 1]`. Unused columns are zero padding.
    pub actions: &'a GpuTensor<f32>,
    /// `[N, 1]`; reward for the step just taken.
    pub rewards: &'a mut GpuTensor<f32>,
    /// `[N, 1]`; `1.0` on true terminal (resets recurrent state + episode), `0.0` otherwise.
    pub terminated: &'a mut GpuTensor<f32>,
    /// `[N, 1]`; `1.0` on time-limit cutoff (resets recurrent state and episode), `0.0` otherwise.
    pub truncated: &'a mut GpuTensor<f32>,
    /// `[N, ROW]`; `1.0` = legal action, `0.0` = illegal (columns `0..n_actions`, at least one `1.0` per row).
    /// Multi-discrete masks concatenate the branch masks in logit order. Keep at least one choice
    /// legal in each branch. Preset to all-ones by the trainer; unmasked envs can ignore it.
    pub mask: &'a mut GpuTensor<f32>,
    /// Optional `[N, metric_stride]` per-step custom GPU metrics (`Some` iff `spec.metric_specs` is non-empty).
    pub metrics: Option<&'a mut GpuTensor<f32>>,
}

impl StepIo<'_> {
    /// Checks every tensor's shape and contiguous row-major strides against `self.layout` before GPU kernel launch.
    pub fn validate(&self) -> core::result::Result<(), DeviceError> {
        let slots = self.layout.num_envs as i32;
        let obs_stride = self.layout.obs_stride as i32;
        let action_stride = self.layout.action_stride() as i32;
        let checks = [
            (
                "obs",
                self.obs.shape(),
                self.obs.strides(),
                [slots, obs_stride],
                [obs_stride, 1],
            ),
            (
                "actions",
                self.actions.shape(),
                self.actions.strides(),
                [slots, action_stride],
                [action_stride, 1],
            ),
            (
                "rewards",
                self.rewards.shape(),
                self.rewards.strides(),
                [slots, 1],
                [1, 1],
            ),
            (
                "terminated",
                self.terminated.shape(),
                self.terminated.strides(),
                [slots, 1],
                [1, 1],
            ),
            (
                "truncated",
                self.truncated.shape(),
                self.truncated.strides(),
                [slots, 1],
                [1, 1],
            ),
            (
                "mask",
                self.mask.shape(),
                self.mask.strides(),
                [slots, ROW as i32],
                [ROW as i32, 1],
            ),
        ];
        for (name, shape, strides, exp_shape, exp_strides) in checks {
            if shape != exp_shape || strides != exp_strides {
                return Err(DeviceError::Launch(format!(
                    "environment {name} must be contiguous with shape {exp_shape:?} and strides {exp_strides:?}, got shape {shape:?} and strides {strides:?}"
                )));
            }
        }
        let critic_stride = self.layout.critic_obs_stride() as i32;
        match self.critic_obs.as_ref() {
            None if critic_stride == 0 => {}
            Some(obs)
                if critic_stride != 0
                    && obs.shape() == [slots, critic_stride]
                    && obs.strides() == [critic_stride, 1] => {}
            _ => {
                return Err(DeviceError::Launch(format!(
                    "critic_obs must be absent or match the declared contiguous layout [{slots}, {critic_stride}]"
                )));
            }
        }
        for (name, buffer, stride) in [
            (
                "final_obs",
                self.final_obs.as_deref(),
                if self.layout.uses_final_observations && critic_stride == 0 {
                    obs_stride
                } else {
                    0
                },
            ),
            (
                "final_critic_obs",
                self.final_critic_obs.as_deref(),
                if self.layout.uses_final_observations {
                    critic_stride
                } else {
                    0
                },
            ),
        ] {
            match buffer {
                None if stride == 0 => {}
                Some(obs)
                    if stride != 0
                        && obs.shape() == [slots, stride]
                        && obs.strides() == [stride, 1] => {}
                _ => {
                    return Err(DeviceError::Launch(format!(
                        "{name} must match the declared final observation layout [{slots}, {stride}]"
                    )));
                }
            }
        }
        if let Some(metrics) = &self.metrics {
            let s = metrics.shape();
            let valid_cols = s.len() == 2
                && s[0] == slots
                && s[1] >= 1
                && (s[1] as usize) <= MAX_METRICS
                && (s[1] as usize).is_power_of_two();
            if !valid_cols || metrics.strides() != [s[1], 1] {
                return Err(DeviceError::Launch(format!(
                    "environment metrics must be contiguous with shape [{slots}, M] (M in {{1,2,4,8,16}}), got shape {s:?} and strides {:?}",
                    metrics.strides()
                )));
            }
        }
        Ok(())
    }
}

/// Batched GPU-native environment.
///
/// Implement three methods:
/// 1. [`Self::spec`] — declarative description of slot count, observation/action widths, masks, metrics, tags, and roles.
/// 2. [`Self::reset`] — writes initial observations (and masks, if used) into `io` before graph capture.
/// 3. [`Self::record_step`] — records one simulation step into `scope` (no host sync, no allocation).
///
/// # Termination vs. Truncation Semantics
///
/// - **True terminal (`terminated = 1.0`)**: the episode ended due to environment dynamics (e.g. crash, pole fell).
///   PPO resets recurrent state, cuts the GAE trace, and bootstraps value with `0.0`.
/// - **Time-limit / external truncation (`truncated = 1.0`, `terminated = 0.0`)**: the episode was cut off cleanly
///   (e.g. step limit or sibling-agent finish). Because auto-reset overwrites `io.obs` with the *next* episode's
///   initial observation, PPO resets recurrent state, cuts the GAE trace, and bootstraps the truncated transition
///   from the final successor. Opt in with [`EnvSpec::final_observations`] and write the successor
///   before resetting the simulator. Without this opt-in, PPO uses the pre-action estimate `V(s_t)`.
pub trait Env {
    /// Declarative specification of this environment's slots, observation/action space, metrics, tags, and roles.
    /// Called once during trainer / harness construction.
    fn spec(&self) -> EnvSpec;
    /// Writes every slot's initial observation (and mask, if used) into `io`. Called once, before any graph capture.
    /// Write into the given tensors; never replace them, and don't drop device tensors here: cuda-core frees them
    /// on a background thread with `cuMemFreeAsync`, which invalidates a graph capture it races with.
    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()>;
    /// Records one step for all slots: read `io.actions`, write the other `io` tensors.
    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()>;
}
