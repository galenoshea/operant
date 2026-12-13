//! Reusable GPU test harness for validating custom [`Env`] implementations.

mod check;

use std::sync::Arc;

use cutile::prelude::*;

use super::{
    Env, EnvLayout, ROW, RewardWeightTable, StepIo, copy_tensor_2d, into_device_err,
    record_combine_rewards,
};
use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host, tensor_to_host, zeros};

/// Host snapshot of one environment step returned by [`EnvHarness::step`].
#[derive(Clone, Debug)]
pub struct StepSnapshot {
    /// Environment layout (use [`Self::obs_row`] / [`Self::metric_row`] for per-slot views).
    pub layout: EnvLayout,
    /// Flattened observations `[num_envs * obs_stride]`.
    pub obs: Vec<f32>,
    /// Optional flattened centralized observations, aligned with the actor slots.
    pub critic_obs: Option<Vec<f32>>,
    /// Pre-reset observations for truncated slots, in the actor or centralized critic layout.
    pub final_obs: Option<Vec<f32>>,
    /// Per-slot rewards `[num_envs]`.
    pub rewards: Vec<f32>,
    /// Per-slot true terminal flags `[num_envs]` (`0.0` or `1.0`).
    pub terminated: Vec<f32>,
    /// Per-slot truncation flags `[num_envs]` (`0.0` or `1.0`).
    pub truncated: Vec<f32>,
    /// Flattened legal-action masks `[num_envs * ROW]`.
    pub mask: Vec<f32>,
    /// Optional flattened custom metrics `[num_envs * metric_stride]`.
    pub metrics: Option<Vec<f32>>,
}

impl StepSnapshot {
    /// Active observation slice (`obs_dim` values) for `slot`.
    #[must_use]
    pub fn obs_row(&self, slot: usize) -> &[f32] {
        &self.obs[slot * self.layout.obs_stride..][..self.layout.obs_dim]
    }

    /// Unused observation padding columns (`obs_dim..obs_stride`) for `slot`.
    #[must_use]
    pub fn obs_padding(&self, slot: usize) -> &[f32] {
        &self.obs[slot * self.layout.obs_stride + self.layout.obs_dim
            ..(slot + 1) * self.layout.obs_stride]
    }

    /// Legal-action mask slice (`n_actions` values) for `slot`.
    #[must_use]
    pub fn mask_row(&self, slot: usize) -> &[f32] {
        &self.mask[slot * ROW..][..self.layout.n_actions]
    }

    /// Active custom metric slice (`metric_count` values) for `slot`, if the env declares metrics.
    #[must_use]
    pub fn metric_row(&self, slot: usize) -> Option<&[f32]> {
        self.metrics
            .as_deref()
            .map(|m| &m[slot * self.layout.metric_stride..][..self.layout.metric_count])
    }
}

/// Reusable GPU test harness for validating custom [`Env`] implementations.
///
/// Allocates validated [`StepIo`] tensors from [`EnvLayout`], runs [`Env::reset`], captures
/// [`Env::record_step`] once into a [`CudaGraph`], and lets tests replay scripted actions to verify
/// reset behavior, observation padding, action masks, custom metrics, and CPU/GPU physics parity.
pub struct EnvHarness<E: Env> {
    stream: Arc<CudaStream>,
    layout: EnvLayout,
    env: E,
    obs: GpuTensor<f32>,
    critic_obs: Option<GpuTensor<f32>>,
    final_obs: Option<GpuTensor<f32>>,
    actions: GpuTensor<f32>,
    rewards: GpuTensor<f32>,
    terminated: GpuTensor<f32>,
    truncated: GpuTensor<f32>,
    mask: GpuTensor<f32>,
    metrics: Option<GpuTensor<f32>>,
    reward_table: Option<RewardWeightTable>,
    reward_weights: Option<GpuTensor<f32>>,
    step_graph: CudaGraph<()>,
}

impl<E: Env> EnvHarness<E> {
    /// Validates `env`, allocates [`StepIo`] buffers, calls [`Env::reset`], and captures one
    /// reusable single-step CUDA graph.
    pub fn new(stream: Arc<CudaStream>, mut env: E) -> Result<Self> {
        let env_spec = env.spec();
        let layout = EnvLayout::from_spec(&env_spec)?;
        let reward_table = RewardWeightTable::from_spec(&env_spec, layout)?;
        let n = layout.num_envs;
        let mut obs = zeros::<f32>(&stream, &[n, layout.obs_stride])?;
        let mut critic_obs = (layout.critic_obs_dim != 0)
            .then(|| zeros::<f32>(&stream, &[n, layout.critic_obs_stride()]))
            .transpose()?;
        let mut final_obs = layout
            .uses_final_observations
            .then(|| {
                zeros::<f32>(
                    &stream,
                    &[
                        n,
                        if layout.critic_obs_dim == 0 {
                            layout.obs_stride
                        } else {
                            layout.critic_obs_stride()
                        },
                    ],
                )
            })
            .transpose()?;
        let actions = zeros::<f32>(&stream, &[n, layout.action_stride()])?;
        let mut rewards = zeros::<f32>(&stream, &[n, 1])?;
        let mut terminated = zeros::<f32>(&stream, &[n, 1])?;
        let mut truncated = zeros::<f32>(&stream, &[n, 1])?;
        let mut mask = tensor_from_host(&stream, &vec![1.0_f32; n * ROW], &[n, ROW])?;
        let mut metrics = if layout.metric_stride > 0 {
            Some(zeros::<f32>(&stream, &[n, layout.metric_stride])?)
        } else {
            None
        };
        let reward_weights = match &reward_table {
            Some(t) => Some(tensor_from_host(
                &stream,
                t.as_slice(),
                &[n, t.metric_stride()],
            )?),
            None => None,
        };

        {
            let (final_obs, final_critic_obs) = if layout.critic_obs_dim == 0 {
                (final_obs.as_mut(), None)
            } else {
                (None, final_obs.as_mut())
            };
            let mut io = StepIo {
                layout,
                obs: &mut obs,
                critic_obs: critic_obs.as_mut(),
                final_obs,
                final_critic_obs,
                actions: &actions,
                rewards: &mut rewards,
                terminated: &mut terminated,
                truncated: &mut truncated,
                mask: &mut mask,
                metrics: None,
            };
            io.validate()?;
            env.reset(&stream, &mut io)?;
            io.validate()?;
        }
        stream.synchronize()?;

        let bm = 1usize << n.trailing_zeros().min(4);
        let step_graph = CudaGraph::scope(&stream, |scope| {
            let (final_obs, final_critic_obs) = if layout.critic_obs_dim == 0 {
                (final_obs.as_mut(), None)
            } else {
                (None, final_obs.as_mut())
            };
            let mut io = StepIo {
                layout,
                obs: &mut obs,
                critic_obs: critic_obs.as_mut(),
                final_obs,
                final_critic_obs,
                actions: &actions,
                rewards: &mut rewards,
                terminated: &mut terminated,
                truncated: &mut truncated,
                mask: &mut mask,
                metrics: metrics.as_mut(),
            };
            io.validate()?;
            env.record_step(scope, &mut io).map_err(into_device_err)?;
            if let (Some(step_m), Some(rw)) = (metrics.as_ref(), reward_weights.as_ref()) {
                record_combine_rewards(scope, &mut rewards, step_m, rw, bm, layout.metric_stride)?;
            }
            Ok(())
        })?;

        Ok(Self {
            stream,
            layout,
            env,
            obs,
            critic_obs,
            final_obs,
            actions,
            rewards,
            terminated,
            truncated,
            mask,
            metrics,
            reward_table,
            reward_weights,
            step_graph,
        })
    }

    /// Validated device layout for the wrapped environment.
    #[must_use]
    pub const fn layout(&self) -> EnvLayout {
        self.layout
    }

    /// Shared reference to the wrapped environment.
    #[must_use]
    pub const fn env(&self) -> &E {
        &self.env
    }

    /// Mutable reference to the wrapped environment.
    #[must_use]
    pub fn env_mut(&mut self) -> &mut E {
        &mut self.env
    }

    /// Reads the current device observation buffer (`[num_envs * obs_stride]`) to host.
    pub fn obs(&self) -> Result<Vec<f32>> {
        tensor_to_host(&self.obs, &self.stream)
    }

    /// Reads the current device legal-action mask buffer (`[num_envs * ROW]`) to host.
    pub fn mask(&self) -> Result<Vec<f32>> {
        tensor_to_host(&self.mask, &self.stream)
    }

    /// Updates reward-term weights across all slots on the GPU without recapturing the step graph.
    pub fn set_reward_weights(&mut self, weights: &[(&str, f32)]) -> Result<()> {
        let table = self.reward_table.as_mut().ok_or_else(|| {
            Error::Config(
                "environment declares no MetricSpec::reward or MetricSpec::reward_mean channels"
                    .into(),
            )
        })?;
        table.set_all(weights)?;
        self.upload_reward_weights()
    }

    /// Updates reward-term weights for one named role on the GPU without recapturing the step graph.
    pub fn set_role_reward_weights(&mut self, role: &str, weights: &[(&str, f32)]) -> Result<()> {
        let table = self.reward_table.as_mut().ok_or_else(|| {
            Error::Config(
                "environment declares no MetricSpec::reward or MetricSpec::reward_mean channels"
                    .into(),
            )
        })?;
        table.set_role(role, weights)?;
        self.upload_reward_weights()
    }

    fn upload_reward_weights(&mut self) -> Result<()> {
        if let (Some(table), Some(gpu_w)) = (&self.reward_table, &mut self.reward_weights) {
            let stage = tensor_from_host(
                &self.stream,
                table.as_slice(),
                &[self.layout.num_envs, table.metric_stride()],
            )?;
            copy_tensor_2d(&self.stream, gpu_w, &stage)?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// Replays one step for tightly packed actions (one index or one vector per slot),
    /// synchronizes, and returns all outputs on host.
    pub fn step(&mut self, actions: &[f32]) -> Result<StepSnapshot> {
        let n = self.layout.num_envs;
        let dims = self.layout.action_components();
        let stride = self.layout.action_stride();
        let expected = n * dims;
        if actions.len() != expected {
            return Err(Error::Config(format!(
                "EnvHarness::step expected {expected} action values, got {}",
                actions.len()
            )));
        }
        if self.layout.continuous_dims != 0 && actions.iter().any(|a| !(-1.0..=1.0).contains(a)) {
            return Err(Error::Config(
                "continuous actions must be in [-1, 1]".into(),
            ));
        }
        if self.layout.continuous_dims == 0
            && self.layout.action_branches.is_empty()
            && actions.iter().any(|action| {
                action.fract() != 0.0 || !(0.0..self.layout.n_actions as f32).contains(action)
            })
        {
            return Err(Error::Config(
                "discrete action index outside its action space".into(),
            ));
        }
        let branches = self.layout.action_branches;
        if !branches.is_empty() {
            for row in actions.chunks_exact(dims) {
                if row.iter().zip(branches.sizes()).any(|(&action, size)| {
                    action.fract() != 0.0 || !(0.0..size as f32).contains(&action)
                }) {
                    return Err(Error::Config(
                        "multi-discrete action index outside its branch".into(),
                    ));
                }
            }
        }
        let padded;
        let actions = if dims == stride {
            actions
        } else {
            let mut rows = vec![0.0; n * stride];
            for (src, row) in actions
                .chunks_exact(dims)
                .zip(rows.chunks_exact_mut(stride))
            {
                row[..dims].copy_from_slice(src);
            }
            padded = rows;
            &padded
        };
        let act_stage = tensor_from_host(&self.stream, actions, &[n, stride])?;
        copy_tensor_2d(&self.stream, &mut self.actions, &act_stage)?;
        self.step_graph.launch().sync_on(&self.stream)?;
        let obs = tensor_to_host(&self.obs, &self.stream)?;
        let critic_obs = self
            .critic_obs
            .as_ref()
            .map(|obs| tensor_to_host(obs, &self.stream))
            .transpose()?;
        let final_obs = self
            .final_obs
            .as_ref()
            .map(|obs| tensor_to_host(obs, &self.stream))
            .transpose()?;
        let rewards = tensor_to_host(&self.rewards, &self.stream)?;
        let terminated = tensor_to_host(&self.terminated, &self.stream)?;
        let truncated = tensor_to_host(&self.truncated, &self.stream)?;
        let mask = tensor_to_host(&self.mask, &self.stream)?;
        let metrics = self
            .metrics
            .as_ref()
            .map(|m| tensor_to_host(m, &self.stream))
            .transpose()?;
        Ok(StepSnapshot {
            layout: self.layout,
            obs,
            critic_obs,
            final_obs,
            rewards,
            terminated,
            truncated,
            mask,
            metrics,
        })
    }
}
