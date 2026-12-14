//! CUDA graph capture and GPU device buffer ownership.

mod learner;
mod rollout;

use std::sync::Arc;

use cuda_async::error::DeviceError;
use cuda_core::Event as CudaEvent;
use cutile::prelude::*;

use self::learner::record_learner;
use self::rollout::record_rollout;
use super::config::{B_BLK, Execution, Hyper};
use super::critic::{CentralCritic, CriticScratch};
use crate::env::{Env, EnvLayout, ROW, StepIo};
use crate::policy::{Elem, Policy, PolicyBuildSpec, PolicyState, PolicyWeights};
use crate::{CudaStream, Error, GpuTensor, Result, tensor_to_host, zeros};

pub(super) type DevResult = core::result::Result<(), DeviceError>;

/// Trainer-owned env step I/O (`[N, obs_stride]` / `[N, 1]`), see [`StepIo`].
pub(super) struct StepTensors {
    pub(super) layout: EnvLayout,
    pub(super) obs: GpuTensor<f32>,
    pub(super) critic_obs: Option<GpuTensor<f32>>,
    pub(super) final_obs: Option<GpuTensor<f32>>,
    pub(super) no_reset: Option<GpuTensor<f32>>,
    pub(super) act: GpuTensor<f32>,
    pub(super) rew: GpuTensor<f32>,
    pub(super) term: GpuTensor<f32>,
    pub(super) trunc: GpuTensor<f32>,
    pub(super) mask: GpuTensor<f32>,
    pub(super) metrics: Option<GpuTensor<f32>>,
}

impl StepTensors {
    pub(super) fn io(&mut self) -> StepIo<'_> {
        let (final_obs, final_critic_obs) = if self.layout.critic_obs_dim == 0 {
            (self.final_obs.as_mut(), None)
        } else {
            (None, self.final_obs.as_mut())
        };
        StepIo {
            layout: self.layout,
            obs: &mut self.obs,
            critic_obs: self.critic_obs.as_mut(),
            final_obs,
            final_critic_obs,
            actions: &self.act,
            rewards: &mut self.rew,
            terminated: &mut self.term,
            truncated: &mut self.trunc,
            mask: &mut self.mask,
            metrics: self.metrics.as_mut(),
        }
    }

    /// Borrow for `Env::reset` with `metrics: None` so `metrics` remains zeroed before step 0.
    pub(super) fn reset_io(&mut self) -> StepIo<'_> {
        let mut io = self.io();
        io.metrics = None;
        io
    }
}

/// Optional GPU accumulator buffers for custom environment metrics (`K in 1..=16`).
pub(super) struct MetricAccum {
    pub(super) m_cur: GpuTensor<f32>,
    pub(super) m_tot: GpuTensor<f32>,
    pub(super) stride: usize,
}

/// One rollout's outputs in block-time-major layout (`[A_p/4, TB, F]`) for a single policy.
struct Slot<A: Elem> {
    obs: GpuTensor<A>,
    critic_obs: Option<GpuTensor<A>>,
    aux: GpuTensor<f32>,
    term: GpuTensor<A>,
    mask: GpuTensor<f32>,
    samples: Option<GpuTensor<f32>>,
    /// `[A_p, 4]` end-of-rollout bootstrap tuple `[v_H, r_{H-1}, term_{H-1}, trunc_{H-1}]`.
    tail: GpuTensor<f32>,
}

impl<A: Elem> Slot<A> {
    fn new(
        stream: &Arc<CudaStream>,
        hp: &Hyper,
        agents: usize,
        alloc_mask: bool,
        centralized: bool,
    ) -> Result<Self> {
        let groups = agents / B_BLK;
        let mask_shape = if alloc_mask {
            [groups, hp.tb, ROW]
        } else {
            // Unused on unmasked fast paths; minimal allocation keeps struct uniform.
            [1, 1, 1]
        };
        Ok(Self {
            obs: zeros(stream, &[groups, hp.tb, hp.obs_stride])?,
            critic_obs: centralized
                .then(|| zeros(stream, &[groups, hp.tb, hp.critic_obs_stride]))
                .transpose()?,
            aux: zeros(stream, &[groups, hp.tb, 8])?,
            term: zeros(stream, &[groups, hp.tb, 1])?,
            mask: zeros(stream, &mask_shape)?,
            samples: (hp.continuous_dims != 0)
                .then(|| zeros(stream, &[groups, hp.tb, 2 * hp.action_stride]))
                .transpose()?,
            tail: zeros(stream, &[agents, 4])?,
        })
    }
}

/// Shared learner buffers (loss I/O + LR schedule + per-policy inference outputs & exact step counters).
struct LearnerScratch<A: Elem> {
    dec: GpuTensor<f32>,
    gdec: GpuTensor<A>,
    step_decs: Vec<GpuTensor<f32>>,
    lr_t: GpuTensor<f32>,
    it_t: GpuTensor<f32>,
    step_ctrs: Vec<GpuTensor<i32>>,
    critic: Option<CriticScratch<A>>,
}

impl<A: Elem> LearnerScratch<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper) -> Result<Self> {
        let mut step_decs = Vec::with_capacity(hp.slices.len());
        let mut step_ctrs = Vec::with_capacity(hp.slices.len());
        for slice in &hp.slices {
            step_decs.push(zeros::<f32>(stream, &[slice.count, ROW])?);
            step_ctrs.push(zeros::<i32>(stream, &[slice.count, 1])?);
        }
        Ok(Self {
            dec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            gdec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            step_decs,
            lr_t: zeros(stream, &[1])?,
            it_t: zeros(stream, &[1])?,
            step_ctrs,
            critic: (hp.critic_obs_dim != 0 && hp.slices.iter().any(|s| !s.frozen))
                .then(|| CriticScratch::new(stream, hp))
                .transpose()?,
        })
    }
}

/// Shared trainer-owned device buffers borrowed during CUDA graph capture.
pub(super) struct CaptureEnv<'a, E: Env> {
    pub(super) hp: &'a Hyper,
    pub(super) env: &'a mut E,
    pub(super) io: &'a mut StepTensors,
    pub(super) pst_list: &'a mut [GpuTensor<f32>],
    pub(super) metric_accum: &'a mut Option<MetricAccum>,
    pub(super) reward_weights: Option<&'a GpuTensor<f32>>,
    pub(super) stats_list: &'a mut [GpuTensor<f32>],
}

struct CapturedPolicy<A: Elem, S: PolicyState<A>> {
    actor: S,
    critic: Option<CentralCritic<A>>,
    /// Retained for exact checkpoint export of a frozen actor without allocating a GPU critic.
    frozen_critic: Option<Box<PolicyWeights>>,
}

impl<A: Elem, S: PolicyState<A>> CapturedPolicy<A, S> {
    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
        let mut weights = self.actor.export_weights(stream)?;
        weights.critic = self
            .critic
            .as_ref()
            .map(|c| c.model.export_weights(stream).map(Box::new))
            .transpose()?
            .or_else(|| self.frozen_critic.clone());
        Ok(weights)
    }
}

/// Device buffers the captured graphs point into. Owned by `Ppo` and never touched from the host except for reads.
struct Bufs<A: Elem, S: PolicyState<A>> {
    policies: Vec<CapturedPolicy<A, S>>,
    /// `slots[slot_idx][policy_idx]`: 1 slot for `Sync`, 2 slots for `Async`.
    slots: Vec<Vec<Slot<A>>>,
    _scratch: LearnerScratch<A>,
}

pub(super) trait Retained {
    fn export_weights_at(&self, index: usize, stream: &Arc<CudaStream>) -> Result<PolicyWeights>;
    fn export_weights_all(&self, stream: &Arc<CudaStream>) -> Result<Vec<PolicyWeights>>;
    fn debug_rollout(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]>;
}

impl<A: Elem, S: PolicyState<A>> Retained for Bufs<A, S> {
    fn export_weights_at(&self, index: usize, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
        let policy = self.policies.get(index).ok_or_else(|| {
            Error::Config(format!(
                "policy index {index} out of bounds (num_policies = {})",
                self.policies.len()
            ))
        })?;
        policy.export_weights(stream)
    }

    fn export_weights_all(&self, stream: &Arc<CudaStream>) -> Result<Vec<PolicyWeights>> {
        self.policies
            .iter()
            .map(|p| p.export_weights(stream))
            .collect()
    }

    fn debug_rollout(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]> {
        let slot0 = &self.slots[0][0];
        let [st1, st2] = self.policies[0].actor.debug_slot0_states(stream)?;
        Ok([
            A::tensor_to_f32(&slot0.obs, stream)?,
            tensor_to_host(&slot0.aux, stream)?,
            st1,
            st2,
        ])
    }
}

pub(super) struct AsyncExec {
    pub(super) rollout_stream: Arc<CudaStream>,
    pub(super) ev_w: CudaEvent,
    pub(super) ev_r: CudaEvent,
    pub(super) sync_weights_graph: CudaGraph<()>,
    pub(super) rollout_graphs: [CudaGraph<()>; 2],
    pub(super) train_graphs: [CudaGraph<()>; 2],
    pub(super) ready_slot: usize,
}

pub(super) enum ExecMode {
    Sync { graph: CudaGraph<()> },
    Async(Box<AsyncExec>),
}

/// Allocates all `K` independent policies and rollout buffers for activation type `A` and captures the training graph(s).
pub(super) fn capture<E: Env, M: Policy, A: Elem>(
    stream: &Arc<CudaStream>,
    policy_specs: &[M],
    cx: &mut CaptureEnv<'_, E>,
) -> Result<(ExecMode, Box<dyn Retained>)> {
    let hp = cx.hp;
    let async_rollout = hp.cfg.execution == Execution::Async;
    let mut policies = Vec::with_capacity(hp.slices.len());
    for (p, (slice, policy_spec)) in hp.slices.iter().zip(policy_specs).enumerate() {
        let build_spec = PolicyBuildSpec {
            policy_index: p,
            agents: slice.count,
            horizon: hp.cfg.horizon,
            nb: hp.nb,
            ch: hp.ch,
            obs_dim: hp.obs_dim,
            obs_stride: hp.obs_stride,
            n_actions: hp.n_actions,
            action_branches: hp.action_branches,
            continuous_dims: hp.continuous_dims,
            uses_action_mask: hp.uses_action_mask,
            num_slots: if async_rollout && !slice.frozen { 2 } else { 1 },
            async_rollout: async_rollout && !slice.frozen,
            seed: hp.cfg.seed.wrapping_add((p as u64).wrapping_mul(1_000_003)),
            max_grad_norm: hp.cfg.max_grad_norm,
            momentum: hp.cfg.momentum,
        };
        let actor = if slice.frozen {
            policy_spec.build_frozen::<A>(stream, build_spec)?
        } else {
            policy_spec.build::<A>(stream, build_spec)?
        };
        let critic = (hp.critic_obs_dim != 0 && !slice.frozen)
            .then(|| {
                CentralCritic::build(
                    stream,
                    hp,
                    build_spec,
                    policy_spec.initial_critic_weights(p),
                )
            })
            .transpose()?;
        let frozen_critic = (slice.frozen)
            .then(|| policy_spec.initial_critic_weights(p).cloned().map(Box::new))
            .flatten();
        policies.push(CapturedPolicy {
            actor,
            critic,
            frozen_critic,
        });
    }
    // Only custom policies using separate final inference need an all-zero reset mask.
    if cx.io.final_obs.is_some()
        && policies.iter().zip(&hp.slices).any(|(policy, slice)| {
            !slice.frozen && policy.critic.is_none() && !policy.actor.fuses_timeout_values()
        })
    {
        cx.io.no_reset = Some(zeros(stream, &[hp.cfg.agents, 1])?);
    }
    let mut scratch = LearnerScratch::<A>::new(stream, hp)?;
    let alloc_slot_mask = hp.uses_action_mask;

    let alloc_slots = |stream: &Arc<CudaStream>| -> Result<Vec<Slot<A>>> {
        hp.slices
            .iter()
            .map(|slice| {
                Slot::<A>::new(
                    stream,
                    hp,
                    slice.count,
                    alloc_slot_mask,
                    hp.critic_obs_dim != 0 && !slice.frozen,
                )
            })
            .collect()
    };

    if !async_rollout {
        let mut slot0 = alloc_slots(stream)?;
        stream.synchronize()?;
        let graph = CudaGraph::scope(stream, |s| {
            record_rollout(s, cx, 0, &mut scratch, &mut slot0, &mut policies)?;
            record_learner(s, cx, 0, &slot0, &mut scratch, &mut policies)
        })?;
        let bufs = Bufs {
            policies,
            slots: vec![slot0],
            _scratch: scratch,
        };
        return Ok((ExecMode::Sync { graph }, Box::new(bufs)));
    }

    // Async: rollout reads each policy's weight snapshot, refreshed from the learner once per iteration.
    let ctx = stream.context();
    let rollout_stream = ctx.new_stream()?;
    let ev_w = ctx.new_event_with_flags(None)?;
    let ev_r = ctx.new_event_with_flags(None)?;
    let mut slots = [alloc_slots(stream)?, alloc_slots(stream)?];
    // Drain all setup allocations, weight uploads, and env.reset() on `stream` before capturing on `rollout_stream`.
    stream.synchronize()?;

    let sync_weights_graph = CudaGraph::scope(stream, |s| {
        for (policy, slice) in policies.iter_mut().zip(&hp.slices) {
            if !slice.frozen {
                policy.actor.record_sync_rollout_weights(s)?;
                if let Some(critic) = &mut policy.critic {
                    critic.model.record_sync_rollout_weights(s)?;
                }
            }
        }
        Ok(())
    })?;
    let [s0, s1] = &mut slots;
    let mut roll = |slot_idx: usize, slot_vec: &mut [Slot<A>]| -> Result<CudaGraph<()>> {
        Ok(CudaGraph::scope(&rollout_stream, |s| {
            record_rollout(s, cx, slot_idx, &mut scratch, slot_vec, &mut policies)
        })?)
    };
    let rollout_graphs = [roll(0, s0)?, roll(1, s1)?];
    let mut learn = |slot_idx: usize, slot_vec: &[Slot<A>]| -> Result<CudaGraph<()>> {
        Ok(CudaGraph::scope(stream, |s| {
            record_learner(s, cx, slot_idx, slot_vec, &mut scratch, &mut policies)
        })?)
    };
    let train_graphs = [learn(0, &slots[0])?, learn(1, &slots[1])?];

    // Prime slot 0 so the first iteration trains on a real rollout.
    sync_weights_graph.launch().sync_on(stream)?;
    rollout_graphs[0].launch().sync_on(&rollout_stream)?;

    let bufs = Bufs {
        policies,
        slots: slots.into(),
        _scratch: scratch,
    };
    let ax = AsyncExec {
        rollout_stream,
        ev_w,
        ev_r,
        sync_weights_graph,
        rollout_graphs,
        train_graphs,
        ready_slot: 0,
    };
    Ok((ExecMode::Async(Box::new(ax)), Box::new(bufs)))
}
