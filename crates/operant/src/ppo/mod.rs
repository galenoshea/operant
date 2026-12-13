//! GPU-resident PPO: the whole training loop (rollout, GAE, loss, backward, optimizer) runs on the GPU and replays
//! as CUDA graphs, generic over both [`Env`] and [`Policy`].
//!
//! Built-in policies: [`MinGru`] (2-layer recurrent MinGRU, default `hidden = 32`) and [`crate::policy::Mlp`] (2-layer feedforward
//! SiLU MLP), both trained with Muon and a cosine learning-rate schedule. Users can also implement [`Policy`] for
//! custom cuTile models while reusing rollout collection, action sampling, GAE, PPO loss, and sync/async
//! CUDA graph execution.
//!
//! Modes: strict on-policy execution ([`Execution::Sync`]) or a double-buffered rollout overlapped with the
//! learner on a second stream ([`Execution::Async`]); `f32` storage with Ampere `tf32` Tensor Core `mma`
//! ([`Precision::Fp32`]) or native `bf16` activations/shadow weights with `bf16` Tensor Core `mma` and `f32` master
//! weights/accumulators ([`Precision::Bf16`]).
//!
//! The defaults and the CartPole dynamics match PufferLib 5.0 so the two can be benchmarked like for like.

mod builder;
mod capture;
mod config;
mod critic;
mod stats;

use core::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;

use cuda_core::PinnedHostBuffer;
use cutile::core::bf16;
use cutile::prelude::*;

pub use self::builder::{PpoBuilder, RoleSelector};
use self::capture::{CaptureEnv, ExecMode, MetricAccum, Retained, StepTensors, capture};
use self::config::{B_BLK, Hyper, PolicySlice};
pub use self::config::{Execution, PpoConfig, Precision};
use self::stats::StatsReadback;
use crate::env::{Env, EnvLayout, EnvSpec, ROW, RewardWeightTable, RoleRange};
use crate::kernels::{ep_totals_f64, loss_sums};
pub use crate::metrics::{
    EpisodeStats, MetricAgg, MetricSpec, MetricValue, PpoStats, SlotTag, TagAxisStats,
    TagGroupStats,
};
use crate::policy::{MinGru, Policy, PolicyWeights};
use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host, zeros};

fn validate_policy_layout<M: Policy>(policy: &M, layout: &EnvLayout) -> Result<()> {
    if layout.continuous_dims != 0 && !policy.supports_continuous_actions() {
        return Err(Error::Config(
            "policy has not opted into the continuous action decoder".into(),
        ));
    }
    if !layout.action_branches.is_empty() && !policy.supports_multi_discrete_actions() {
        return Err(Error::Config(
            "policy has not opted into the multi-discrete action decoder".into(),
        ));
    }
    if layout.critic_obs_dim != 0 && !policy.supports_centralized_critic() {
        return Err(Error::Config(
            "centralized critic observations require Mlp or a policy that opts into MLP-compatible critic checkpoints".into(),
        ));
    }
    policy.validate_layout(layout)
}

/// GPU PPO trainer generic over an [`Env`] and [`Policy`] (defaults to [`MinGru`]).
///
/// The captured graphs hold raw device pointers into every retained device buffer; they live as long as the graphs.
pub struct Ppo<E: Env, M: Policy = MinGru> {
    cfg: PpoConfig,
    stream: Arc<CudaStream>,
    env: E,
    io: StepTensors,
    pst_list: Vec<GpuTensor<f32>>,
    metric_accum: Option<MetricAccum>,
    reward_table: Option<RewardWeightTable>,
    reward_weights: Option<GpuTensor<f32>>,
    reward_weights_pinned: Option<PinnedHostBuffer<f32>>,
    _stats_list: Vec<GpuTensor<f32>>,
    loss_m_list: Vec<GpuTensor<f32>>,
    ep_m: GpuTensor<f64>,
    stats_graph: CudaGraph<()>,
    readback: StatsReadback,
    bufs: Box<dyn Retained>,
    /// Episode length / count / return totals at the previous `read_stats` (fast path).
    prev: [f64; 3],
    /// Per-slot `[tot_len, tot_count, tot_ret]` at the previous `read_stats` (when tags or custom metrics are active).
    prev_slot_ep: Vec<[f64; 3]>,
    /// Per-slot `[tot_m_0, ..., tot_m_{K-1}]` at the previous `read_stats` (when custom metrics are active).
    prev_slot_m: Vec<f64>,
    metric_specs: Vec<MetricSpec>,
    slot_tags: Vec<SlotTag>,
    policy_names: Vec<String>,
    roles: Vec<RoleRange>,
    policy_slices: Vec<PolicySlice>,
    action_names: Vec<String>,
    n_actions: usize,
    total_epochs: f32,
    iter_count: usize,
    last_read_iter: usize,
    last_read_time: Instant,
    mode: ExecMode,
    _policy: PhantomData<M>,
}

impl<E: Env, M: Policy> core::fmt::Debug for Ppo<E, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ppo").field("cfg", &self.cfg).finish()
    }
}

impl<E: Env> Ppo<E, MinGru> {
    /// Builds a trainer using the default [`MinGru`] (`hidden = 32`) policy.
    ///
    /// `env` must have `cfg.agents` slots, `1..=32` obs values (for `hidden = 32`), and `2..=15` discrete actions.
    pub fn new(stream: &Arc<CudaStream>, cfg: PpoConfig, env: E) -> Result<Self> {
        Self::with_policy(stream, cfg, env, MinGru::default())
    }
}

impl<E: Env, M: Policy> Ppo<E, M> {
    /// Starts a [`PpoBuilder`] for binding named [`EnvSpec::roles`] to independent, shared, or frozen policies.
    pub fn builder(stream: &Arc<CudaStream>, cfg: PpoConfig, env: E) -> PpoBuilder<E, M> {
        PpoBuilder::new(stream, cfg, env)
    }

    /// Takes ownership of `env`, builds one shared `policy` for all slots, JIT-compiles every kernel,
    /// and captures the training graph(s).
    ///
    /// For multi-policy setups (independent roles, unequal groups, or frozen checkpoints), use [`Self::builder`].
    pub fn with_policy(
        stream: &Arc<CudaStream>,
        cfg: PpoConfig,
        env: E,
        policy: M,
    ) -> Result<Self> {
        let env_spec = env.spec();
        cfg.validate()?;
        let layout = EnvLayout::from_spec(&env_spec)?;
        if layout.num_envs != cfg.agents {
            return Err(Error::Config(format!(
                "env has {} slots, config wants {} agents",
                layout.num_envs, cfg.agents
            )));
        }
        validate_policy_layout(&policy, &layout)?;
        let slices = vec![PolicySlice {
            name: "policy".into(),
            offset: 0,
            count: cfg.agents,
            num_mb: cfg.agents / cfg.mb_agents(),
            frozen: false,
        }];
        Self::build_from_slices(stream, cfg, env, env_spec, layout, slices, &[policy])
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_slices(
        stream: &Arc<CudaStream>,
        cfg: PpoConfig,
        mut env: E,
        env_spec: EnvSpec,
        layout: EnvLayout,
        slices: Vec<PolicySlice>,
        policy_specs: &[M],
    ) -> Result<Self> {
        for (index, (slice, policy)) in slices.iter().zip(policy_specs).enumerate() {
            if !slice.frozen {
                critic::validate_warm_start(layout, policy.initial_critic_weights(index))?;
            }
        }
        let (obs_dim, obs_stride, n_act) = (layout.obs_dim, layout.obs_stride, layout.n_actions);
        let (a, mb, t) = (cfg.agents, cfg.mb_agents(), cfg.horizon);

        let reward_table = RewardWeightTable::from_spec(&env_spec, layout)?;
        let metric_specs = env_spec.metric_specs;
        let mut slot_tags = env_spec.slot_tags;
        let scalar_discrete = n_act != 0 && layout.action_branches.is_empty();
        let action_names = if scalar_discrete {
            env_spec.action_names
        } else {
            Vec::new()
        };
        let policy_names: Vec<String> = slices.iter().map(|s| s.name.clone()).collect();
        let num_policies = slices.len();
        let trainable_count = slices.iter().filter(|s| !s.frozen).count();

        // Only synthesize a `"policy"` axis when multiple policies are active and the env has no `"role"` tag.
        if num_policies > 1 && !slot_tags.iter().any(|t| t.axis == "role") {
            let mut slot_ids = vec![0u16; a];
            for (p, sl) in slices.iter().enumerate() {
                slot_ids[sl.offset..sl.offset + sl.count].fill(p as u16);
            }
            slot_tags.push(SlotTag::new("policy", policy_names.clone(), slot_ids));
        }

        let nb = mb / B_BLK;
        let uses_action_mask = layout.uses_action_mask;
        let total_epochs = (cfg.total_timesteps as f32 / (a * t) as f32).max(1.0);
        let hp = Hyper {
            cfg,
            slices,
            nb,
            ch: if nb.is_multiple_of(128) { 128 } else { 64 },
            tb: t * B_BLK,
            tc: t / 4,
            obs_dim,
            obs_stride,
            critic_obs_dim: layout.critic_obs_dim,
            critic_obs_stride: layout.critic_obs_stride(),
            n_actions: n_act,
            action_branches: layout.action_branches,
            continuous_dims: layout.continuous_dims,
            action_stride: layout.action_stride(),
            uses_action_mask,
            use_cat: n_act != 2 || uses_action_mask,
            total_epochs,
            inv_nt: 1.0 / (mb * t) as f32,
        };

        let m_stride = layout.metric_stride;
        let metrics_step = if m_stride > 0 {
            Some(zeros(stream, &[a, m_stride])?)
        } else {
            None
        };
        let mut metric_accum = if m_stride > 0 {
            Some(MetricAccum {
                m_cur: zeros(stream, &[a, m_stride])?,
                m_tot: zeros(stream, &[a, m_stride])?,
                stride: m_stride,
            })
        } else {
            None
        };

        let (reward_weights, reward_weights_pinned) = match &reward_table {
            Some(t) => (
                Some(tensor_from_host(
                    stream,
                    t.as_slice(),
                    &[a, t.metric_stride()],
                )?),
                Some(PinnedHostBuffer::from_slice(
                    stream.context(),
                    t.as_slice(),
                )?),
            ),
            None => (None, None),
        };

        // Env step I/O (no reward / terminal before the first step, all actions legal) and policy bookkeeping.
        let mut io = StepTensors {
            layout,
            obs: zeros(stream, &[a, obs_stride])?,
            critic_obs: (layout.critic_obs_dim != 0)
                .then(|| zeros(stream, &[a, layout.critic_obs_stride()]))
                .transpose()?,
            final_obs: layout
                .uses_final_observations
                .then(|| {
                    zeros(
                        stream,
                        &[
                            a,
                            if layout.critic_obs_dim == 0 {
                                obs_stride
                            } else {
                                layout.critic_obs_stride()
                            },
                        ],
                    )
                })
                .transpose()?,
            no_reset: layout
                .uses_final_observations
                .then(|| zeros(stream, &[a, 1]))
                .transpose()?,
            act: zeros(stream, &[a, layout.action_stride()])?,
            rew: zeros(stream, &[a, 1])?,
            term: zeros(stream, &[a, 1])?,
            trunc: zeros(stream, &[a, 1])?,
            mask: tensor_from_host(stream, &vec![1.0; a * ROW], &[a, ROW])?,
            metrics: metrics_step,
        };
        io.reset_io().validate()?;
        env.reset(stream, &mut io.reset_io())?;
        io.io().validate()?;
        let mut pst_list: Vec<GpuTensor<f32>> = hp
            .slices
            .iter()
            .map(|sl| zeros(stream, &[sl.count, 8]))
            .collect::<Result<_>>()?;
        let mut stats_list: Vec<GpuTensor<f32>> = (0..trainable_count)
            .map(|_| zeros(stream, &[mb, ROW]))
            .collect::<Result<_>>()?;
        let mut loss_m_list: Vec<GpuTensor<f32>> = (0..trainable_count)
            .map(|_| zeros(stream, &[ROW]))
            .collect::<Result<_>>()?;
        let mut ep_m = zeros(stream, &[4])?;

        let bs_mb = 1usize << mb.trailing_zeros().min(12);
        let bs_a = 1usize << a.trailing_zeros().min(12);
        stream.synchronize()?;
        let stats_graph = CudaGraph::scope(stream, |s| {
            for (loss_m, stats) in loss_m_list.iter_mut().zip(&stats_list) {
                s.record(
                    loss_sums(loss_m.partition([ROW]), stats).generics(crate::generics![bs_mb, mb]),
                )?;
            }
            if num_policies == 1 {
                // SAFETY: `a` is a multiple of `bs_a` and `pst_list[0]` has shape `[a, 8]`.
                let ep_op = unsafe { ep_totals_f64((&mut ep_m).partition([4]), &pst_list[0]) };
                s.record(ep_op.generics(crate::generics![bs_a, a]))?;
            }
            Ok(())
        })?;

        let mut cx = CaptureEnv {
            hp: &hp,
            env: &mut env,
            io: &mut io,
            pst_list: &mut pst_list,
            metric_accum: &mut metric_accum,
            reward_weights: reward_weights.as_ref(),
            stats_list: &mut stats_list,
        };
        let (mode, bufs) = match cfg.precision {
            Precision::Bf16 => capture::<E, M, bf16>(stream, policy_specs, &mut cx)?,
            Precision::Fp32 => capture::<E, M, f32>(stream, policy_specs, &mut cx)?,
        };

        let use_per_slot = !slot_tags.is_empty() || !metric_specs.is_empty() || num_policies > 1;
        let readback = StatsReadback::new(
            stream,
            trainable_count,
            a,
            use_per_slot,
            m_stride,
            scalar_discrete,
        )?;
        let prev_slot_ep = if use_per_slot {
            vec![[0.0; 3]; a]
        } else {
            Vec::new()
        };
        let prev_slot_m = if metric_specs.is_empty() {
            Vec::new()
        } else {
            vec![0.0; a * metric_specs.len()]
        };

        Ok(Self {
            cfg,
            stream: Arc::clone(stream),
            env,
            io,
            pst_list,
            metric_accum,
            reward_table,
            reward_weights,
            reward_weights_pinned,
            _stats_list: stats_list,
            loss_m_list,
            ep_m,
            stats_graph,
            readback,
            bufs,
            prev: [0.0; 3],
            prev_slot_ep,
            prev_slot_m,
            metric_specs,
            slot_tags,
            policy_names,
            roles: env_spec.roles,
            policy_slices: hp.slices,
            action_names,
            n_actions: if scalar_discrete { n_act } else { 0 },
            total_epochs,
            iter_count: 0,
            last_read_iter: 0,
            last_read_time: Instant::now(),
            mode,
            _policy: PhantomData,
        })
    }

    /// Returns the trainer's [`PpoConfig`].
    #[must_use]
    pub const fn config(&self) -> PpoConfig {
        self.cfg
    }

    /// Returns the validated environment layout used by the trainer.
    #[must_use]
    pub const fn env_layout(&self) -> EnvLayout {
        self.io.layout
    }

    /// Returns the declared role ranges in slot order as supplied in the environment specification.
    #[must_use]
    pub fn roles(&self) -> &[RoleRange] {
        &self.roles
    }

    /// Iterates over policy names, their slot ranges, and whether they are frozen.
    pub fn policy_assignments(
        &self,
    ) -> impl Iterator<Item = (&str, core::ops::Range<usize>, bool)> {
        self.policy_slices.iter().map(|policy| {
            (
                policy.name.as_str(),
                policy.offset..policy.offset + policy.count,
                policy.frozen,
            )
        })
    }

    /// Returns the current reward coefficients for one slot, in metric order.
    ///
    /// When reward terms are enabled, any declared metric can receive a weight at runtime.
    pub fn reward_terms(&self, slot: usize) -> impl Iterator<Item = (&str, f32)> {
        let row = self
            .reward_table
            .as_ref()
            .and_then(|table| table.row(slot))
            .unwrap_or(&[]);
        self.metric_specs
            .iter()
            .zip(row)
            .map(|(metric, &weight)| (metric.name, weight))
    }

    /// Borrows the owned environment.
    #[must_use]
    pub fn env(&self) -> &E {
        &self.env
    }

    /// Mutably borrows the owned environment (e.g. for curriculum or domain-randomization updates).
    ///
    /// Call [`Self::synchronize`] first, and mutate device buffers **in place only** — never replace
    /// or reallocate tensors already captured into the CUDA graph.
    pub fn env_mut(&mut self) -> &mut E {
        &mut self.env
    }

    /// Updates reward-term weights across all environment slots live on the GPU without
    /// recompiling kernels or recapturing CUDA graphs.
    ///
    /// Requires the environment's [`EnvSpec`] to declare at least one [`MetricSpec::reward`] or
    /// [`MetricSpec::reward_mean`] channel. Synchronizes active streams before writing in place.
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

    /// Updates reward-term weights for one named role live on the GPU without recompiling kernels
    /// or recapturing CUDA graphs.
    ///
    /// Requires the environment's [`EnvSpec`] to declare `role` and at least one
    /// [`MetricSpec::reward`] or [`MetricSpec::reward_mean`] channel.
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
        if self.reward_weights.is_none() {
            return Ok(());
        }
        self.synchronize()?;
        if let (Some(table), Some(gpu_w), Some(pinned)) = (
            &self.reward_table,
            &self.reward_weights,
            &mut self.reward_weights_pinned,
        ) {
            let src = table.as_slice();
            pinned.as_mut_slice().copy_from_slice(src);
            self.stream.context().bind_to_thread()?;
            // SAFETY: `pinned` is page-locked memory in `self.stream`'s context with
            // `pinned.num_bytes() == gpu_w.size() * size_of::<f32>()`, `gpu_w` is a contiguous
            // device tensor, `self.stream` belongs to the bound context, and we synchronize
            // `self.stream` immediately below before returning or dropping `pinned`.
            let copy = unsafe {
                cuda_core::memory::memcpy_htod_async(
                    gpu_w.device_pointer().cu_deviceptr(),
                    pinned.as_ptr(),
                    pinned.num_bytes(),
                    self.stream.cu_stream(),
                )
            };
            let synced = self.stream.synchronize();
            copy?;
            synced?;
        }
        Ok(())
    }

    /// Debug: the last rollout's `[obs, aux, st1, st2]` buffers (`f32` sync `MinGru` only).
    #[doc(hidden)]
    pub fn debug_rollout(&self) -> Result<[Vec<f32>; 4]> {
        self.bufs.debug_rollout(&self.stream)
    }

    /// Copies independent policy `index`'s current weights to the host (`0..num_policies()`).
    pub fn policy_weights(&self, index: usize) -> Result<PolicyWeights> {
        self.bufs.export_weights_at(index, &self.stream)
    }

    /// Copies the named policy's current weights to the host (matching role / binding names in [`Self::policy_names`]).
    pub fn policy_weights_by_name(&self, name: &str) -> Result<PolicyWeights> {
        let idx = self
            .policy_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| {
                Error::Config(format!(
                    "unknown policy '{name}' (available: {:?})",
                    self.policy_names
                ))
            })?;
        self.policy_weights(idx)
    }

    /// Copies all `num_policies()` independent policies' current weights to the host in slice order.
    pub fn all_policy_weights(&self) -> Result<Vec<PolicyWeights>> {
        self.bufs.export_weights_all(&self.stream)
    }

    /// Names of all bound policies in slot-offset order (derived from [`EnvSpec::roles`] / [`PpoBuilder`]).
    #[must_use]
    pub fn policy_names(&self) -> &[String] {
        &self.policy_names
    }

    /// Number of independent policies bound in this trainer.
    #[must_use]
    pub fn num_policies(&self) -> usize {
        self.policy_names.len()
    }

    /// Environment steps per [`Ppo::iterate`] (`agents * horizon`).
    #[must_use]
    pub const fn steps_per_iteration(&self) -> u64 {
        self.cfg.steps_per_iteration()
    }

    /// Enqueues one training iteration onto the CUDA stream(s) without blocking the host.
    ///
    /// Call [`Self::synchronize`] (or [`Self::read_stats`] / [`Self::policy_weights`]) before observing
    /// device outputs or stopping a benchmark timer. Dropping `Ppo` automatically drains all streams.
    pub fn enqueue_iterate(&mut self) -> Result<()> {
        match &mut self.mode {
            ExecMode::Sync { graph } => {
                // SAFETY: `Ppo` retains `graph` and every buffer it points into, and synchronizes
                // `self.stream` in `Drop`, `synchronize`, `read_stats`, and `policy_weights`.
                unsafe { graph.launch().async_on(&self.stream) }?;
            }
            ExecMode::Async(ax) => {
                let read_slot = ax.ready_slot;
                let write_slot = 1 - read_slot;
                // SAFETY: GPU-side events enforce strict ordering:
                // 1) `sync_weights_graph` completes on `self.stream` before `rollout_graphs[write_slot]` starts.
                // 2) `rollout_graphs[write_slot]` (writing `write_slot`) and `train_graphs[read_slot]`
                //    (reading `read_slot`, updating learner weights) touch disjoint slots and run concurrently.
                // 3) `self.stream` waits on `ev_r` before the next iteration's `sync_weights_graph` /
                //    `train_graphs[write_slot]`. `Drop` synchronizes both streams before releasing buffers.
                unsafe {
                    ax.sync_weights_graph.launch().async_on(&self.stream)?;
                    ax.ev_w.record(&self.stream)?;
                    ax.rollout_stream.wait(&ax.ev_w)?;
                    ax.rollout_graphs[write_slot]
                        .launch()
                        .async_on(&ax.rollout_stream)?;
                    ax.train_graphs[read_slot].launch().async_on(&self.stream)?;
                    ax.ev_r.record(&ax.rollout_stream)?;
                    self.stream.wait(&ax.ev_r)?;
                }
                ax.ready_slot = write_slot;
            }
        }
        self.iter_count += 1;
        Ok(())
    }

    /// Blocks until all enqueued GPU iterations have finished.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        if let ExecMode::Async(ax) = &self.mode {
            ax.rollout_stream.synchronize()?;
        }
        Ok(())
    }

    /// Replays one whole training iteration and waits for completion.
    pub fn iterate(&mut self) -> Result<()> {
        self.enqueue_iterate()?;
        Ok(self.stream.synchronize()?)
    }
}

impl<E: Env, M: Policy> Drop for Ppo<E, M> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let ExecMode::Async(ax) = &self.mode {
            let _ = ax.rollout_stream.synchronize();
        }
    }
}
