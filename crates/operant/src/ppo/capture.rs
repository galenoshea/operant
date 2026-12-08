//! CUDA graph capture, rollout/learner recording, and GPU device buffer ownership.

use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cuda_core::Event as CudaEvent;
use cutile::prelude::*;

use super::config::{B_BLK, Execution, Hyper, RBM};
use crate::env::{Env, EnvLayout, ROW, StepIo, into_device_err, record_combine_rewards};
use crate::kernels::{
    accum_metrics, lr_sched, pack_rollout_tail, ppo_seq, ppo_seq_cat, ppo_seq_cat_unmasked,
    sample_categorical, sample_categorical_unmasked,
};
use crate::policy::{
    BackwardCtx, Elem, ForwardCtx, FusedRolloutCtx, InferCtx, Policy, PolicyBuildSpec, PolicyState,
    PolicyWeights,
};
use crate::{CudaStream, Error, GpuTensor, Result, tensor_to_host, zeros};

pub(super) type DevResult = core::result::Result<(), DeviceError>;

/// Trainer-owned env step I/O (`[N, obs_stride]` / `[N, 1]`), see [`StepIo`].
pub(super) struct StepTensors {
    pub(super) layout: EnvLayout,
    pub(super) obs: GpuTensor<f32>,
    pub(super) act: GpuTensor<f32>,
    pub(super) rew: GpuTensor<f32>,
    pub(super) term: GpuTensor<f32>,
    pub(super) trunc: GpuTensor<f32>,
    pub(super) mask: GpuTensor<f32>,
    pub(super) metrics: Option<GpuTensor<f32>>,
}

impl StepTensors {
    pub(super) fn io(&mut self) -> StepIo<'_> {
        StepIo {
            layout: self.layout,
            obs: &mut self.obs,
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
        StepIo {
            layout: self.layout,
            obs: &mut self.obs,
            actions: &self.act,
            rewards: &mut self.rew,
            terminated: &mut self.term,
            truncated: &mut self.trunc,
            mask: &mut self.mask,
            metrics: None,
        }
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
    aux: GpuTensor<f32>,
    term: GpuTensor<A>,
    mask: GpuTensor<f32>,
    /// `[A_p, 4]` end-of-rollout bootstrap tuple `[v_H, r_{H-1}, term_{H-1}, trunc_{H-1}]`.
    tail: GpuTensor<f32>,
}

impl<A: Elem> Slot<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper, agents: usize, alloc_mask: bool) -> Result<Self> {
        let groups = agents / B_BLK;
        let mask_shape = if alloc_mask {
            [groups, hp.tb, ROW]
        } else {
            // Unused on unmasked fast paths; minimal allocation keeps struct uniform.
            [1, 1, 1]
        };
        Ok(Self {
            obs: zeros(stream, &[groups, hp.tb, hp.obs_stride])?,
            aux: zeros(stream, &[groups, hp.tb, 8])?,
            term: zeros(stream, &[groups, hp.tb, 1])?,
            mask: zeros(stream, &mask_shape)?,
            tail: zeros(stream, &[agents, 4])?,
        })
    }
}

/// Derives an independent 32-bit exploration RNG seed for policy `policy_index` from `seed`.
fn policy_rng_seed(seed: u64, policy_index: usize) -> i32 {
    let mut z = seed
        .wrapping_add((policy_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z as i32) ^ ((z >> 32) as i32)
}

/// Shared learner buffers (loss I/O + LR schedule + per-policy inference outputs & exact step counters).
struct LearnerScratch<A: Elem> {
    dec: GpuTensor<f32>,
    gdec: GpuTensor<A>,
    step_decs: Vec<GpuTensor<f32>>,
    lr_t: GpuTensor<f32>,
    it_t: GpuTensor<f32>,
    step_ctrs: Vec<GpuTensor<i32>>,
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

/// Helper: runs one policy's rollout inference + categorical sampling directly on its `[row_b0..]` slice.
fn record_policy_step<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    t: i32,
    p: usize,
    scratch: &mut LearnerScratch<A>,
    slot: &mut Slot<A>,
    policy: &mut S,
) -> DevResult {
    let hp = cx.hp;
    let row_b0 = (hp.slices[p].offset / RBM) as i32;
    let rng_seed = policy_rng_seed(hp.cfg.seed, p);
    let step_dec = &mut scratch.step_decs[p];
    let step_ctr = &mut scratch.step_ctrs[p];
    let pst = &mut cx.pst_list[p];
    let io = &mut *cx.io;
    let bg = RBM / B_BLK;
    let fused = policy.record_fused_rollout_step(
        s,
        FusedRolloutCtx {
            t,
            row_b0,
            rng_seed,
            slot_obs: &mut slot.obs,
            slot_aux: &mut slot.aux,
            slot_term: &mut slot.term,
            act: &mut io.act,
            pst,
            step_ctr,
            obs: &io.obs,
            rew: &io.rew,
            term: &io.term,
            trunc: &io.trunc,
            mask: &io.mask,
        },
    );
    match fused {
        Some(res) => res,
        None => {
            policy.record_infer(
                s,
                InferCtx {
                    row_b0,
                    obs: &io.obs,
                    term: &io.term,
                    trunc: &io.trunc,
                    dec_out: step_dec,
                    update_state: true,
                },
            )?;
            if hp.uses_action_mask {
                // SAFETY: `agents_per_policy % RBM == 0`, `row_b0` indexes this policy's disjoint
                // slice in `io.*`, `step_dec` is `[A_p, 16]`, and `slot` buffers match `[A_p/4, TB, F]`.
                unsafe {
                    s.record(
                        sample_categorical(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            (&mut slot.mask).partition([bg, hp.tb, ROW]),
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            &io.mask,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.n_actions,
                            true
                        ]),
                    )?;
                }
            } else {
                // SAFETY: `agents_per_policy % RBM == 0`, `row_b0` indexes this policy's disjoint
                // slice in `io.*`, `step_dec` is `[A_p, 16]`, and `slot` buffers match `[A_p/4, TB, F]`.
                unsafe {
                    s.record(
                        sample_categorical_unmasked(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.n_actions
                        ]),
                    )?;
                }
            }
            Ok(())
        }
    }
}

/// Records one `T`-step rollout across all `K` independent policies: per step, every policy runs
/// inference + sampling directly on its contiguous `[row_b0..]` slice (zero staging copies), optional
/// metric accumulation runs, then `Env::record_step` advances all `A` agents together, followed by a
/// read-only end-of-rollout bootstrap value pass.
fn record_rollout<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    slot_idx: usize,
    scratch: &mut LearnerScratch<A>,
    slots: &mut [Slot<A>],
    policies: &mut [S],
) -> DevResult {
    for (policy, slice) in policies.iter_mut().zip(&cx.hp.slices) {
        if !slice.frozen {
            policy.record_save_rollout_state(s, slot_idx)?;
        }
    }
    cx.io.io().validate()?;
    let horizon = cx.hp.cfg.horizon as i32;
    let num_policies = cx.hp.slices.len();
    for t in 0..horizon {
        for p in 0..num_policies {
            record_policy_step(s, cx, t, p, scratch, &mut slots[p], &mut policies[p])?;
        }
        if let (Some(ma), Some(step_m)) = (cx.metric_accum.as_mut(), cx.io.metrics.as_ref()) {
            // SAFETY: `agents % RBM == 0`, `m_cur`/`m_tot`/`step_m` have shape `[agents, ma.stride]`,
            // and `term`/`trunc` have shape `[agents, 1]`.
            unsafe {
                s.record(
                    accum_metrics(
                        (&mut ma.m_cur).partition([RBM, ma.stride]),
                        (&mut ma.m_tot).partition([RBM, ma.stride]),
                        step_m,
                        &cx.io.term,
                        &cx.io.trunc,
                    )
                    .generics(crate::generics![RBM, ma.stride]),
                )?;
            }
        }
        {
            let mut step_io = cx.io.io();
            cx.env
                .record_step(s, &mut step_io)
                .map_err(into_device_err)?;
        }
        if let (Some(rw), Some(step_m)) = (cx.reward_weights, cx.io.metrics.as_ref()) {
            record_combine_rewards(
                s,
                &mut cx.io.rew,
                step_m,
                rw,
                RBM,
                cx.io.layout.metric_stride,
            )?;
        }
    }

    // Bootstrap end-of-rollout value `V(s_H)` without advancing recurrent hidden state for each
    // trainable policy, then pack `[v_H, r_{H-1}, term_{H-1}, trunc_{H-1}]` into `slots[p].tail`.
    for (p, slice) in cx.hp.slices.iter().enumerate() {
        if slice.frozen {
            continue;
        }
        let b0 = (slice.offset / RBM) as i32;
        policies[p].record_infer(
            s,
            InferCtx {
                row_b0: b0,
                obs: &cx.io.obs,
                term: &cx.io.term,
                trunc: &cx.io.trunc,
                dec_out: &mut scratch.step_decs[p],
                update_state: false,
            },
        )?;
        // SAFETY: `slice.count % RBM == 0`, `b0` is in bounds for `io.*`,
        // `tail` is `[slice.count, 4]`, and `step_decs[p]` is `[slice.count, 16]`.
        unsafe {
            s.record(
                pack_rollout_tail(
                    (&mut slots[p].tail).partition([RBM, 4]),
                    &scratch.step_decs[p],
                    &cx.io.rew,
                    &cx.io.term,
                    &cx.io.trunc,
                    b0,
                )
                .generics(crate::generics![RBM, cx.hp.n_actions]),
            )?;
        }
    }
    Ok(())
}

/// Records `update_epochs` passes over all trainable policies (frozen policies are skipped completely).
fn record_learner<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    slot_idx: usize,
    slots: &[Slot<A>],
    scratch: &mut LearnerScratch<A>,
    policies: &mut [S],
) -> DevResult {
    let hp = cx.hp;
    let stats_slices = &mut *cx.stats_list;
    if !hp.slices.iter().any(|sl| !sl.frozen) {
        return Ok(());
    }
    let c = &hp.cfg;
    s.record(lr_sched(
        (&mut scratch.lr_t).partition([1]),
        (&mut scratch.it_t).partition([1]),
        c.lr,
        c.lr * c.min_lr_ratio,
        hp.total_epochs,
    ))?;
    let mut stat_idx = 0usize;
    for (p, slice) in hp.slices.iter().enumerate() {
        if slice.frozen {
            continue;
        }
        let slot = &slots[p];
        let policy = &mut policies[p];
        let stats = &mut stats_slices[stat_idx];
        stat_idx += 1;
        for _ in 0..c.update_epochs {
            for mi in 0..slice.num_mb {
                let a0b = (mi * hp.nb) as i32;
                policy.record_forward(
                    s,
                    ForwardCtx {
                        slot_idx,
                        a0b,
                        slot_obs: &slot.obs,
                        slot_term: &slot.term,
                        dec_out: &mut scratch.dec,
                    },
                )?;
                // SAFETY: all rollout/minibatch tensors match validated tiling contracts (`NB`, `TB`, `TC`).
                unsafe {
                    if hp.use_cat && hp.uses_action_mask {
                        s.record(
                            ppo_seq_cat(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.mask,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                c.horizon,
                                hp.tb,
                                hp.tc,
                                hp.n_actions
                            ]),
                        )?;
                    } else if hp.use_cat {
                        s.record(
                            ppo_seq_cat_unmasked(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                c.horizon,
                                hp.tb,
                                hp.tc,
                                hp.n_actions
                            ]),
                        )?;
                    } else {
                        s.record(
                            ppo_seq(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                c.horizon,
                                hp.tb,
                                hp.tc
                            ]),
                        )?;
                    }
                }
                policy.record_backward_and_step(
                    s,
                    BackwardCtx {
                        a0b,
                        slot_obs: &slot.obs,
                        slot_term: &slot.term,
                        gdec: &scratch.gdec,
                        lr: &scratch.lr_t,
                    },
                )?;
            }
        }
    }
    Ok(())
}

/// Device buffers the captured graphs point into. Owned by `Ppo` and never touched from the host except for reads.
struct Bufs<A: Elem, S: PolicyState<A>> {
    policies: Vec<S>,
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
        let [st1, st2] = self.policies[0].debug_slot0_states(stream)?;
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
            uses_action_mask: hp.uses_action_mask,
            num_slots: if async_rollout && !slice.frozen { 2 } else { 1 },
            async_rollout: async_rollout && !slice.frozen,
            seed: hp.cfg.seed.wrapping_add((p as u64).wrapping_mul(1_000_003)),
            max_grad_norm: hp.cfg.max_grad_norm,
            momentum: hp.cfg.momentum,
        };
        policies.push(policy_spec.build::<A>(stream, build_spec)?);
    }
    let mut scratch = LearnerScratch::<A>::new(stream, hp)?;
    let alloc_slot_mask = hp.uses_action_mask;

    let alloc_slots = |stream: &Arc<CudaStream>| -> Result<Vec<Slot<A>>> {
        hp.slices
            .iter()
            .map(|slice| Slot::<A>::new(stream, hp, slice.count, alloc_slot_mask))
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
                policy.record_sync_rollout_weights(s)?;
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
