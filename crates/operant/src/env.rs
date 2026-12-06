//! GPU-resident environment contract ([`Env`]) and per-step tensor I/O ([`StepIo`]).
//!
//! The trainer owns the step I/O tensors ([`StepIo`]) and records, per rollout step, its policy kernel followed
//! by [`Env::record_step`] into one CUDA graph. Envs own their simulation state as device tensors.
//!
//! Built-in reference environments (`CartPole`, `LunarLander`) live in the companion `operant-envs` crate so
//! users who bring their own simulator do not need to compile any bundled games.

use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;

pub use crate::metrics::{MAX_METRICS, MetricAgg, MetricSpec, SlotTag, metric_stride};
use crate::{CudaStream, GpuTensor, Result};

/// Alignment width for padded observation tiles and decoder/action-mask rows (`16`).
pub const ROW: usize = 16;

/// Trainer-owned per-step I/O for all `N` env slots.
#[derive(Debug)]
pub struct StepIo<'a> {
    /// `[N, obs_stride]` observations (`obs_stride = obs_dim.next_power_of_two().max(ROW)`);
    /// columns past `obs_dim` must stay `0`.
    pub obs: &'a mut GpuTensor<f32>,
    /// `[N, 1]` sampled action indices (as `f32`), written by the policy before each step.
    pub actions: &'a GpuTensor<f32>,
    /// `[N, 1]` reward of the step just taken.
    pub rewards: &'a mut GpuTensor<f32>,
    /// `[N, 1]` `1.0` if the slot reached a true terminal state this step (then auto-reset).
    pub terminated: &'a mut GpuTensor<f32>,
    /// `[N, 1]` `1.0` if the slot hit a time limit this step (then auto-reset).
    pub truncated: &'a mut GpuTensor<f32>,
    /// `[N, ROW]` `1.0` = legal action; preset to all-ones, so envs without masks can ignore it.
    pub mask: &'a mut GpuTensor<f32>,
    /// Optional `[N, metric_stride]` per-step custom environment metrics buffer.
    ///
    /// `Some` when [`Env::metric_specs`] is non-empty (`metric_stride = metric_specs().len().next_power_of_two()`);
    /// `None` otherwise (zero allocation and zero kernel overhead).
    pub metrics: Option<&'a mut GpuTensor<f32>>,
}

impl StepIo<'_> {
    /// Validates contiguous tensor shapes for `slots` environments with padded observation width `obs_stride`.
    pub fn validate(
        &self,
        slots: usize,
        obs_stride: usize,
    ) -> core::result::Result<(), DeviceError> {
        let obs_shape = [slots as i32, obs_stride as i32];
        let mask_shape = [slots as i32, ROW as i32];
        let scalar = [slots as i32, 1];
        for (name, tensor, shape) in [
            ("obs", &*self.obs, obs_shape),
            ("actions", self.actions, scalar),
            ("rewards", &*self.rewards, scalar),
            ("terminated", &*self.terminated, scalar),
            ("truncated", &*self.truncated, scalar),
            ("mask", &*self.mask, mask_shape),
        ] {
            if tensor.shape() != shape || tensor.strides() != [shape[1], 1] {
                return Err(DeviceError::Launch(format!(
                    "environment {name} must be contiguous with shape {shape:?}, got shape {:?} and strides {:?}",
                    tensor.shape(),
                    tensor.strides()
                )));
            }
        }
        if let Some(metrics) = self.metrics.as_deref() {
            let s = metrics.shape();
            let valid_cols = s.len() == 2
                && s[0] == slots as i32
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
/// [`Self::record_step`] is recorded into a CUDA graph and replayed every rollout step: it must only enqueue
/// kernels on `scope` (no host synchronization, no allocation). Finished slots auto-reset in place and write the new
/// episode's first observation.
pub trait Env {
    /// Observation values per slot (`1..=128`; padded on device to a power-of-two multiple of [`ROW`]).
    fn obs_dim(&self) -> usize;
    /// Discrete actions per slot (`2..=15`: the decoder row also holds the value at column `n_actions`).
    fn n_actions(&self) -> usize;
    /// Number of parallel slots.
    fn num_envs(&self) -> usize;
    /// Whether `record_step` / `reset` writes dynamic legal-action masks to `io.mask`.
    /// Defaults to `false` (all `0..n_actions` always legal), letting the trainer skip recording
    /// per-step masks on unmasked environments.
    fn uses_action_mask(&self) -> bool {
        false
    }
    /// Optional custom GPU metrics (`0..=16`) written per step into `io.metrics`.
    ///
    /// When non-empty, the trainer allocates a `[num_envs, metric_stride]` tensor (where
    /// `metric_stride = metric_specs().len().next_power_of_two()`), accumulates per-episode totals
    /// on the GPU, and exposes aggregated global and per-tag means in [`crate::metrics::PpoStats`].
    fn metric_specs(&self) -> &[MetricSpec] {
        &[]
    }
    /// Optional static grouping axes over slots `0..num_envs()` (e.g. map, agent role, difficulty).
    ///
    /// Aggregated on CPU inside [`crate::ppo::Ppo::read_stats`] with zero GPU hot-path overhead.
    fn slot_tags(&self) -> Vec<SlotTag> {
        Vec::new()
    }
    /// Optional human-readable names for discrete actions `0..n_actions()`.
    fn action_names(&self) -> &[&str] {
        &[]
    }
    /// Writes every slot's initial observation (and mask, if used) into `io`. Called once, before any graph capture.
    /// Write into the given tensors; never replace them, and don't drop device tensors here: cuda-core frees them
    /// on a background thread with `cuMemFreeAsync`, which invalidates a graph capture it races with.
    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()>;
    /// Records one step for all slots: read `io.actions`, write the other `io` tensors.
    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError>;
}
