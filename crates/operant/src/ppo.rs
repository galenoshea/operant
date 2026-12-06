//! GPU-resident PPO: the whole training loop (rollout, GAE, loss, backward, optimizer) runs on the GPU and replays
//! as CUDA graphs, generic over both [`Env`] and [`Policy`].
//!
//! Built-in policies: [`MinGru`] (2-layer recurrent MinGRU, default `hidden = 32`) and [`crate::policy::Mlp`] (2-layer feedforward
//! SiLU MLP), both trained with Muon and a cosine learning-rate schedule. Users can also implement [`Policy`] for
//! custom cuTile models while reusing rollout collection, masked categorical sampling, GAE, PPO loss, and sync/async
//! CUDA graph execution.
//!
//! Modes: strict on-policy execution ([`Execution::Sync`]) or a double-buffered rollout overlapped with the
//! learner on a second stream ([`Execution::Async`]); `f32` storage with Ampere `tf32` Tensor Core `mma`
//! ([`Precision::Fp32`]) or native `bf16` activations/shadow weights with `bf16` Tensor Core `mma` and `f32` master
//! weights/accumulators ([`Precision::Bf16`]).
//!
//! The defaults and the CartPole dynamics match PufferLib 5.0 so the two can be benchmarked like for like.

use core::any::Any;
use core::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cuda_core::Event as CudaEvent;
use cutile::core::bf16;
use cutile::prelude::*;

use crate::env::{Env, ROW, StepIo};
use crate::kernels::{
    accum_metrics, copy_rows_from, copy_rows_into, ep_totals_f64, loss_sums, lr_sched, ppo_seq,
    ppo_seq_cat, sample_categorical,
};
pub use crate::metrics::{
    EpisodeStats, MetricAgg, MetricSpec, MetricValue, PpoStats, SlotTag, TagAxisStats,
    TagGroupStats,
};
use crate::metrics::{MAX_METRICS, metric_stride};
use crate::policy::{
    BackwardCtx, Elem, ForwardCtx, FusedRolloutCtx, MinGru, Policy, PolicyBuildSpec, PolicyState,
    PolicyWeights,
};
use crate::{
    CudaStream, Error, GpuTensor, Result, map_cuda_err, tensor_from_host, tensor_to_host, zeros,
};

/// Minimum agent multiple for tiling validation (`4 * CH`).
const BM_VAL: usize = 4;
/// Minimum gradient partial blocks per minibatch.
const CH: usize = 64;
/// Agents per rollout block (`16` agents = `4` groups of `4` for full SM occupancy).
const RBM: usize = 16;
/// Agents per block-time-major group.
const B_BLK: usize = 4;
/// Required alignment on total agents (`32`).
const AGENT_ALIGN: usize = 32;
/// Maximum supported observation dimension (`128`; padded to power-of-two stride in `{16, 32, 64, 128}`).
const MAX_OBS_DIM: usize = 128;

/// Activation and Tensor Core precision for rollout and learner kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `f32` storage/accumulators with Ampere `tf32` Tensor Core `mma`.
    #[default]
    Fp32,
    /// Native `bf16` activations/shadow weights and `bf16` Tensor Core `mma` with `f32` master weights/accumulators.
    Bf16,
}

/// Rollout-to-learner execution schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Execution {
    /// Strict on-policy rollout and learner captured in one CUDA graph.
    #[default]
    Sync,
    /// Double-buffered rollout overlapped with the learner on a second CUDA stream via GPU events.
    Async,
}

/// PufferLib's CartPole defaults (`config/cartpole.ini`, 5.0) unless noted.
#[derive(Clone, Copy, Debug)]
pub struct PpoConfig {
    /// Total parallel agents (multiple of `num_policies * (minibatch_size / horizon)` and `num_policies * 32`).
    pub agents: usize,
    /// Number of independent policies partitioning `agents` into equal contiguous groups (`>= 1`, default `1`).
    ///
    /// When `num_policies == 1`, all `agents` share one policy. When `num_policies == K > 1`,
    /// `agents` is split into `K` equal contiguous slices of `agents / K` slots, each with its own
    /// independent policy weights, recurrent state, optimizer state, and init seed (`seed + p`),
    /// interacting simultaneously inside one batched [`Env`] and CUDA graph.
    pub num_policies: usize,
    /// Rows per minibatch per policy (`agents_in_minibatch * horizon`).
    pub minibatch_size: usize,
    /// Rollout horizon `T` (`16`, `32`, or `64`; default `32`).
    pub horizon: usize,
    /// PPO optimization passes over each rollout (`>= 1`; default `1`).
    pub update_epochs: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Final learning rate as a fraction of `lr` (cosine anneal).
    pub min_lr_ratio: f32,
    /// Nesterov momentum.
    pub momentum: f32,
    /// PPO policy clip.
    pub clip: f32,
    /// Value clip.
    pub vf_clip: f32,
    /// Value loss weight.
    pub vf_coef: f32,
    /// Entropy bonus.
    pub ent_coef: f32,
    /// Global gradient-norm clip.
    pub max_grad_norm: f32,
    /// Discount.
    pub gamma: f32,
    /// GAE lambda.
    pub gae_lambda: f32,
    /// Total environment steps the cosine schedule is stretched over.
    pub total_timesteps: u64,
    /// Weight-init seed.
    pub seed: u64,
    /// Activation and Tensor Core precision (`Fp32` or `Bf16`).
    pub precision: Precision,
    /// Rollout-to-learner schedule (`Sync` or `Async`).
    pub execution: Execution,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            agents: 4096,
            num_policies: 1,
            minibatch_size: 16384,
            horizon: 32,
            update_epochs: 1,
            lr: 0.05,
            min_lr_ratio: 0.0,
            momentum: 0.942_691,
            clip: 0.143_548,
            vf_clip: 3.908_33,
            vf_coef: 1.779_75,
            ent_coef: 0.01,
            max_grad_norm: 0.329_667,
            gamma: 0.99,
            gae_lambda: 0.95,
            total_timesteps: 15_000_000,
            seed: 73,
            precision: Precision::Fp32,
            execution: Execution::Sync,
        }
    }
}

impl PpoConfig {
    /// Agents per minibatch (`minibatch_size / horizon`).
    #[must_use]
    pub const fn mb_agents(&self) -> usize {
        match self.minibatch_size.checked_div(self.horizon) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Agents per independent policy (`agents / num_policies`).
    #[must_use]
    pub const fn agents_per_policy(&self) -> usize {
        match self.agents.checked_div(self.num_policies) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Checks the exact-tiling requirements before anything is allocated or compiled.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Config(m));
        if self.num_policies == 0 {
            return bad("num_policies must be >= 1".into());
        }
        if !matches!(self.horizon, 16 | 32 | 64) {
            return bad(format!(
                "horizon must be 16, 32, or 64, got {}",
                self.horizon
            ));
        }
        if self.update_epochs == 0 {
            return bad("update_epochs must be >= 1".into());
        }
        let t = self.horizon;
        let mb = self.mb_agents();
        if self.minibatch_size == 0 || !self.minibatch_size.is_multiple_of(t) {
            return bad(format!("minibatch_size must be a multiple of horizon {t}"));
        }
        if !mb.is_multiple_of(BM_VAL * CH) {
            return bad(format!(
                "minibatch agents ({mb}) must be a multiple of {}",
                BM_VAL * CH
            ));
        }
        if self.agents == 0 || !self.agents.is_multiple_of(self.num_policies) {
            return bad(format!(
                "agents ({}) must be a non-zero multiple of num_policies ({})",
                self.agents, self.num_policies
            ));
        }
        let a_p = self.agents_per_policy();
        if a_p == 0 || !a_p.is_multiple_of(mb) || !a_p.is_multiple_of(AGENT_ALIGN) {
            return bad(format!(
                "agents per policy ({a_p}) must be a multiple of {mb} and {AGENT_ALIGN}"
            ));
        }
        if !mb.is_power_of_two() && mb > 4096 {
            return bad("minibatch agents above 4096 must be a power of two".into());
        }
        let max_agents = i32::MAX as usize / (t * MAX_OBS_DIM);
        if self.agents > max_agents {
            return bad(format!(
                "agents ({}) exceeds CUDA tensor indexing limit ({max_agents})",
                self.agents
            ));
        }
        Ok(())
    }
}

fn g(v: &[usize]) -> Vec<String> {
    v.iter().map(ToString::to_string).collect()
}

fn ge(dtype: &str, v: &[usize]) -> Vec<String> {
    let mut out = Vec::with_capacity(v.len() + 1);
    out.push(dtype.to_string());
    out.extend(v.iter().map(ToString::to_string));
    out
}

type DevResult = core::result::Result<(), DeviceError>;

/// Capture-time constants shared by rollout and learner graphs.
struct Hyper {
    cfg: PpoConfig,
    num_policies: usize,
    agents_per_policy: usize,
    num_mb: usize,
    /// Block-time-major groups (`B_BLK` agents each) per minibatch.
    nb: usize,
    /// Weight-gradient partial blocks per minibatch.
    ch: usize,
    tb: usize,
    tc: usize,
    obs_dim: usize,
    obs_stride: usize,
    n_actions: usize,
    uses_action_mask: bool,
    /// Uses general masked categorical `ppo_seq_cat` (and saves `slot.mask`) whenever `n_actions > 2` or masked.
    use_cat: bool,
    total_epochs: f32,
    inv_nt: f32,
}

/// One rollout's outputs in block-time-major layout (`[A_p/4, TB, F]`) for a single policy.
struct Slot<A: Elem> {
    obs: GpuTensor<A>,
    aux: GpuTensor<f32>,
    term: GpuTensor<A>,
    mask: GpuTensor<f32>,
}

impl<A: Elem> Slot<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper, alloc_mask: bool) -> Result<Self> {
        let groups = hp.agents_per_policy / B_BLK;
        let mask_shape = if alloc_mask {
            [groups, hp.tb, ROW]
        } else {
            // Unused on fused binary fast path; minimal allocation keeps struct uniform.
            [1, 1, 1]
        };
        Ok(Self {
            obs: zeros(stream, &[groups, hp.tb, hp.obs_stride])?,
            aux: zeros(stream, &[groups, hp.tb, 8])?,
            term: zeros(stream, &[groups, hp.tb, 1])?,
            mask: zeros(stream, &mask_shape)?,
        })
    }
}

/// Dedicated per-policy staging buffers (`[A_p, F]`) used only when `num_policies > 1` so every
/// device tensor retains unique storage for cuTile mutable partitioning.
struct PolicyIoScratch {
    obs: GpuTensor<f32>,
    act: GpuTensor<f32>,
    rew: GpuTensor<f32>,
    term: GpuTensor<f32>,
    trunc: GpuTensor<f32>,
    mask: GpuTensor<f32>,
}

impl PolicyIoScratch {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper) -> Result<Self> {
        let a_p = hp.agents_per_policy;
        Ok(Self {
            obs: zeros(stream, &[a_p, hp.obs_stride])?,
            act: zeros(stream, &[a_p, 1])?,
            rew: zeros(stream, &[a_p, 1])?,
            term: zeros(stream, &[a_p, 1])?,
            trunc: zeros(stream, &[a_p, 1])?,
            mask: tensor_from_host(stream, &vec![1.0; a_p * ROW], &[a_p, ROW])?,
        })
    }
}

/// Shared learner buffers (loss I/O + LR schedule), reused sequentially across policies.
struct LearnerScratch<A: Elem> {
    dec: GpuTensor<f32>,
    gdec: GpuTensor<A>,
    step_dec: GpuTensor<f32>,
    lr_t: GpuTensor<f32>,
    it_t: GpuTensor<f32>,
    policy_io: Option<PolicyIoScratch>,
}

impl<A: Elem> LearnerScratch<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper) -> Result<Self> {
        let policy_io = if hp.num_policies > 1 {
            Some(PolicyIoScratch::new(stream, hp)?)
        } else {
            None
        };
        Ok(Self {
            dec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            gdec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            step_dec: zeros(stream, &[hp.agents_per_policy, ROW])?,
            lr_t: zeros(stream, &[1])?,
            it_t: zeros(stream, &[1])?,
            policy_io,
        })
    }
}

/// Helper: runs one policy's rollout inference + categorical sampling step on its `[A_p, ...]` buffers.
#[allow(clippy::too_many_arguments)]
fn record_policy_step<A: Elem, S: PolicyState<A>>(
    s: &Scope,
    hp: &Hyper,
    t: i32,
    policy: &mut S,
    slot: &mut Slot<A>,
    step_dec: &mut GpuTensor<f32>,
    act: &mut GpuTensor<f32>,
    pst: &mut GpuTensor<f32>,
    obs: &GpuTensor<f32>,
    rew: &GpuTensor<f32>,
    term: &GpuTensor<f32>,
    trunc: &GpuTensor<f32>,
    mask: &GpuTensor<f32>,
) -> DevResult {
    let bg = RBM / B_BLK;
    let fused = policy.record_fused_rollout_step(
        s,
        FusedRolloutCtx {
            t,
            slot_obs: &mut slot.obs,
            slot_aux: &mut slot.aux,
            slot_term: &mut slot.term,
            act,
            pst,
            obs,
            rew,
            term,
            trunc,
            mask,
        },
    );
    match fused {
        Some(res) => res,
        None => {
            policy.record_infer(s, obs, term, step_dec)?;
            let save_mask = if hp.use_cat { "true" } else { "false" };
            let mut generics = ge(
                A::TILE_NAME,
                &[RBM, bg, B_BLK, hp.tb, hp.obs_stride, hp.n_actions],
            );
            generics.push(save_mask.into());
            // SAFETY: `agents_per_policy % RBM == 0`, `step_dec` is `[A_p, 16]`,
            // `slot` buffers match `[A_p/4, TB, F]`, and when `SAVE_MASK = false` the mask store
            // branch is eliminated at compile time.
            unsafe {
                s.record(
                    sample_categorical(
                        (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                        (&mut slot.aux).partition([bg, hp.tb, 8]),
                        (&mut slot.term).partition([bg, hp.tb, 1]),
                        (&mut slot.mask).partition([bg, hp.tb, ROW]),
                        act.partition([RBM, 1]),
                        pst.partition([RBM, 8]),
                        &*step_dec,
                        obs,
                        rew,
                        term,
                        trunc,
                        mask,
                        t,
                    )
                    .generics(generics),
                )?;
            }
            Ok(())
        }
    }
}

/// Records one `T`-step rollout across all `K` independent policies: per step, every policy runs
/// inference + sampling on its contiguous slice, optional metric accumulation runs, then `Env::record_step`
/// advances all `A` agents together.
#[allow(clippy::too_many_arguments)]
fn record_rollout<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    hp: &Hyper,
    slot_idx: usize,
    env: &mut E,
    io: &mut StepTensors,
    pst_list: &mut [GpuTensor<f32>],
    metric_accum: &mut Option<MetricAccum>,
    scratch: &mut LearnerScratch<A>,
    slots: &mut [Slot<A>],
    policies: &mut [S],
) -> DevResult {
    for policy in policies.iter_mut() {
        policy.record_save_rollout_state(s, slot_idx)?;
    }
    let a = hp.cfg.agents;
    let blocks_per_policy = (hp.agents_per_policy / RBM) as i32;
    for t in 0..hp.cfg.horizon as i32 {
        if let Some(p_io) = scratch.policy_io.as_mut() {
            for p in 0..hp.num_policies {
                let b0 = (p as i32) * blocks_per_policy;
                let b1 = b0 + blocks_per_policy;
                // SAFETY: `agents_per_policy % RBM == 0` and `[b0, b1)` stays within `0..(a / RBM)`.
                unsafe {
                    s.record(
                        copy_rows_from(
                            (&mut p_io.obs).partition([RBM, hp.obs_stride]),
                            &io.obs,
                            b0,
                        )
                        .generics(g(&[RBM, hp.obs_stride])),
                    )?;
                    s.record(
                        copy_rows_from((&mut p_io.rew).partition([RBM, 1]), &io.rew, b0)
                            .generics(g(&[RBM, 1])),
                    )?;
                    s.record(
                        copy_rows_from((&mut p_io.term).partition([RBM, 1]), &io.term, b0)
                            .generics(g(&[RBM, 1])),
                    )?;
                    s.record(
                        copy_rows_from((&mut p_io.trunc).partition([RBM, 1]), &io.trunc, b0)
                            .generics(g(&[RBM, 1])),
                    )?;
                    if hp.uses_action_mask {
                        s.record(
                            copy_rows_from((&mut p_io.mask).partition([RBM, ROW]), &io.mask, b0)
                                .generics(g(&[RBM, ROW])),
                        )?;
                    }
                }
                record_policy_step(
                    s,
                    hp,
                    t,
                    &mut policies[p],
                    &mut slots[p],
                    &mut scratch.step_dec,
                    &mut p_io.act,
                    &mut pst_list[p],
                    &p_io.obs,
                    &p_io.rew,
                    &p_io.term,
                    &p_io.trunc,
                    &p_io.mask,
                )?;
                // SAFETY: `a % RBM == 0`, `p_io.act` has `blocks_per_policy * RBM` rows,
                // and `[b0, b1)` matches policy `p`'s exact range inside `io.act`.
                unsafe {
                    s.record(
                        copy_rows_into((&mut io.act).partition([RBM, 1]), &p_io.act, b0, b1)
                            .generics(g(&[RBM, 1])),
                    )?;
                }
            }
        } else {
            record_policy_step(
                s,
                hp,
                t,
                &mut policies[0],
                &mut slots[0],
                &mut scratch.step_dec,
                &mut io.act,
                &mut pst_list[0],
                &io.obs,
                &io.rew,
                &io.term,
                &io.trunc,
                &io.mask,
            )?;
        }
        if let (Some(ma), Some(step_m)) = (metric_accum.as_mut(), io.metrics.as_ref()) {
            // SAFETY: `agents % RBM == 0`, `m_cur`/`m_tot`/`step_m` have shape `[agents, ma.stride]`,
            // and `term`/`trunc` have shape `[agents, 1]`.
            unsafe {
                s.record(
                    accum_metrics(
                        (&mut ma.m_cur).partition([RBM, ma.stride]),
                        (&mut ma.m_tot).partition([RBM, ma.stride]),
                        step_m,
                        &io.term,
                        &io.trunc,
                    )
                    .generics(g(&[RBM, ma.stride])),
                )?;
            }
        }
        let mut step_io = io.io();
        step_io.validate(a, hp.obs_stride)?;
        env.record_step(s, &mut step_io)?;
    }
    Ok(())
}

/// Records `update_epochs` passes over `slots[0..K]`: one LR schedule tick, then every policy's minibatches.
#[allow(clippy::too_many_arguments)]
fn record_learner<A: Elem, S: PolicyState<A>>(
    s: &Scope,
    hp: &Hyper,
    slot_idx: usize,
    slots: &[Slot<A>],
    scratch: &mut LearnerScratch<A>,
    policies: &mut [S],
    stats_slices: &mut [GpuTensor<f32>],
) -> DevResult {
    let c = &hp.cfg;
    s.record(lr_sched(
        (&mut scratch.lr_t).partition([1]),
        (&mut scratch.it_t).partition([1]),
        c.lr,
        c.lr * c.min_lr_ratio,
        hp.total_epochs,
    ))?;
    for p in 0..hp.num_policies {
        let slot = &slots[p];
        let policy = &mut policies[p];
        let stats = &mut stats_slices[p];
        for _ in 0..c.update_epochs {
            for mi in 0..hp.num_mb {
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
                    if hp.use_cat {
                        s.record(
                            ppo_seq_cat(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.mask,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(ge(
                                A::TILE_NAME,
                                &[B_BLK, c.horizon, hp.tb, hp.tc, hp.n_actions],
                            )),
                        )?;
                    } else {
                        s.record(
                            ppo_seq(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(ge(A::TILE_NAME, &[B_BLK, c.horizon, hp.tb, hp.tc])),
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

trait Retained: Any {
    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights>;
    fn export_weights_at(&self, index: usize, stream: &Arc<CudaStream>) -> Result<PolicyWeights>;
    fn export_weights_all(&self, stream: &Arc<CudaStream>) -> Result<Vec<PolicyWeights>>;
    fn debug_rollout(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]>;
}

impl<A: Elem, S: PolicyState<A>> Retained for Bufs<A, S> {
    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
        self.export_weights_at(0, stream)
    }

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
        let obs_any: &dyn Any = &slot0.obs;
        let Some(obs_f32) = obs_any.downcast_ref::<GpuTensor<f32>>() else {
            return Err(Error::Config(
                "debug_rollout requires Precision::Fp32".into(),
            ));
        };
        let [st1, st2] = self.policies[0].debug_slot0_states(stream)?;
        Ok([
            tensor_to_host(obs_f32, stream)?,
            tensor_to_host(&slot0.aux, stream)?,
            st1,
            st2,
        ])
    }
}

/// Allocates all `K` independent policies and rollout buffers for activation type `A` and captures the training graph(s).
#[allow(clippy::too_many_arguments)]
fn capture<E: Env, M: Policy, A: Elem>(
    stream: &Arc<CudaStream>,
    hp: &Hyper,
    env: &mut E,
    policy_spec: &M,
    io: &mut StepTensors,
    pst_list: &mut [GpuTensor<f32>],
    metric_accum: &mut Option<MetricAccum>,
    stats_list: &mut [GpuTensor<f32>],
) -> Result<(ExecMode, Box<dyn Retained>)> {
    let async_rollout = hp.cfg.execution == Execution::Async;
    let mut policies = Vec::with_capacity(hp.num_policies);
    for p in 0..hp.num_policies {
        let build_spec = PolicyBuildSpec {
            policy_index: p,
            agents: hp.agents_per_policy,
            horizon: hp.cfg.horizon,
            nb: hp.nb,
            ch: hp.ch,
            obs_dim: hp.obs_dim,
            obs_stride: hp.obs_stride,
            n_actions: hp.n_actions,
            uses_action_mask: hp.uses_action_mask,
            num_slots: if async_rollout { 2 } else { 1 },
            async_rollout,
            seed: hp.cfg.seed.wrapping_add((p as u64).wrapping_mul(1_000_003)),
            max_grad_norm: hp.cfg.max_grad_norm,
            momentum: hp.cfg.momentum,
        };
        policies.push(policy_spec.build::<A>(stream, build_spec)?);
    }
    let mut scratch = LearnerScratch::<A>::new(stream, hp)?;
    let alloc_slot_mask = hp.use_cat || policies.iter().any(|p| !p.uses_fused_rollout());

    let alloc_slots = |stream: &Arc<CudaStream>| -> Result<Vec<Slot<A>>> {
        (0..hp.num_policies)
            .map(|_| Slot::<A>::new(stream, hp, alloc_slot_mask))
            .collect()
    };

    if !async_rollout {
        let mut slot0 = alloc_slots(stream)?;
        let graph = CudaGraph::scope(stream, |s| {
            record_rollout(
                s,
                hp,
                0,
                env,
                io,
                pst_list,
                metric_accum,
                &mut scratch,
                &mut slot0,
                &mut policies,
            )?;
            record_learner(s, hp, 0, &slot0, &mut scratch, &mut policies, stats_list)
        })
        .map_err(map_cuda_err)?;
        let bufs = Bufs {
            policies,
            slots: vec![slot0],
            _scratch: scratch,
        };
        return Ok((ExecMode::Sync { graph }, Box::new(bufs)));
    }

    // Async: rollout reads each policy's weight snapshot, refreshed from the learner once per iteration.
    let ctx = stream.context();
    let rollout_stream = ctx.new_stream().map_err(map_cuda_err)?;
    let ev_w = ctx.new_event_with_flags(None).map_err(map_cuda_err)?;
    let ev_r = ctx.new_event_with_flags(None).map_err(map_cuda_err)?;
    let mut slots = [alloc_slots(stream)?, alloc_slots(stream)?];

    let sync_weights_graph = CudaGraph::scope(stream, |s| {
        for policy in &mut policies {
            policy.record_sync_rollout_weights(s)?;
        }
        Ok(())
    })
    .map_err(map_cuda_err)?;
    let [s0, s1] = &mut slots;
    let mut roll = |slot_idx: usize, slot_vec: &mut [Slot<A>]| {
        CudaGraph::scope(&rollout_stream, |s| {
            record_rollout(
                s,
                hp,
                slot_idx,
                env,
                io,
                pst_list,
                metric_accum,
                &mut scratch,
                slot_vec,
                &mut policies,
            )
        })
        .map_err(map_cuda_err)
    };
    let rollout_graphs = [roll(0, s0)?, roll(1, s1)?];
    let mut learn = |slot_idx: usize, slot_vec: &[Slot<A>]| {
        CudaGraph::scope(stream, |s| {
            record_learner(
                s,
                hp,
                slot_idx,
                slot_vec,
                &mut scratch,
                &mut policies,
                stats_list,
            )
        })
        .map_err(map_cuda_err)
    };
    let train_graphs = [learn(0, &slots[0])?, learn(1, &slots[1])?];

    // Prime slot 0 so the first iteration trains on a real rollout.
    sync_weights_graph
        .launch()
        .sync_on(stream)
        .map_err(map_cuda_err)?;
    rollout_graphs[0]
        .launch()
        .sync_on(&rollout_stream)
        .map_err(map_cuda_err)?;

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

struct AsyncExec {
    rollout_stream: Arc<CudaStream>,
    ev_w: CudaEvent,
    ev_r: CudaEvent,
    sync_weights_graph: CudaGraph<()>,
    rollout_graphs: [CudaGraph<()>; 2],
    train_graphs: [CudaGraph<()>; 2],
    ready_slot: usize,
}

enum ExecMode {
    Sync { graph: CudaGraph<()> },
    Async(Box<AsyncExec>),
}

/// Trainer-owned env step I/O (`[N, obs_stride]` / `[N, 1]`), see [`StepIo`].
struct StepTensors {
    obs: GpuTensor<f32>,
    act: GpuTensor<f32>,
    rew: GpuTensor<f32>,
    term: GpuTensor<f32>,
    trunc: GpuTensor<f32>,
    mask: GpuTensor<f32>,
    metrics: Option<GpuTensor<f32>>,
}

impl StepTensors {
    fn io(&mut self) -> StepIo<'_> {
        StepIo {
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
    fn reset_io(&mut self) -> StepIo<'_> {
        StepIo {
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
struct MetricAccum {
    m_cur: GpuTensor<f32>,
    m_tot: GpuTensor<f32>,
    stride: usize,
}

/// GPU PPO trainer generic over an [`Env`] and [`Policy`] (defaults to [`MinGru`]).
///
/// The captured graphs hold raw device pointers into every retained device buffer; they live as long as the graphs.
pub struct Ppo<E: Env, M: Policy = MinGru> {
    cfg: PpoConfig,
    stream: Arc<CudaStream>,
    _env: E,
    io: StepTensors,
    pst_list: Vec<GpuTensor<f32>>,
    metric_accum: Option<MetricAccum>,
    _stats_list: Vec<GpuTensor<f32>>,
    loss_m_list: Vec<GpuTensor<f32>>,
    ep_m: GpuTensor<f64>,
    stats_graph: CudaGraph<()>,
    bufs: Box<dyn Retained>,
    /// Episode length / count / return totals at the previous `read_stats` (fast path).
    prev: [f64; 3],
    /// Per-slot `[tot_len, tot_count, tot_ret]` at the previous `read_stats` (when tags or custom metrics are active).
    prev_slot_ep: Vec<[f64; 3]>,
    /// Per-slot `[tot_m_0, ..., tot_m_{K-1}]` at the previous `read_stats` (when custom metrics are active).
    prev_slot_m: Vec<f64>,
    metric_specs: Vec<MetricSpec>,
    slot_tags: Vec<SlotTag>,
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
    /// Takes ownership of `env`, builds `policy`, JIT-compiles every kernel, and captures the training graph(s).
    ///
    /// `env` must have `cfg.agents` slots, `1..=128` obs values, and `2..=15` discrete actions.
    pub fn with_policy(
        stream: &Arc<CudaStream>,
        cfg: PpoConfig,
        mut env: E,
        policy: M,
    ) -> Result<Self> {
        cfg.validate()?;
        let bad = |m: String| Err(Error::Config(m));
        if env.num_envs() != cfg.agents {
            return bad(format!(
                "env has {} slots, config wants {} agents",
                env.num_envs(),
                cfg.agents
            ));
        }
        let (obs_dim, n_act) = (env.obs_dim(), env.n_actions());
        if obs_dim == 0 || obs_dim > MAX_OBS_DIM {
            return bad(format!(
                "obs has {obs_dim} values; 1..={MAX_OBS_DIM} supported"
            ));
        }
        if !(2..ROW).contains(&n_act) {
            return bad(format!(
                "learner supports 2..={} discrete actions, got {n_act}",
                ROW - 1
            ));
        }
        let obs_stride = obs_dim.next_power_of_two().max(ROW);
        let (a, mb, t) = (cfg.agents, cfg.mb_agents(), cfg.horizon);

        // Validate optional observability metadata before any GPU allocation.
        let metric_specs: Vec<MetricSpec> = env.metric_specs().to_vec();
        if metric_specs.len() > MAX_METRICS {
            return bad(format!(
                "env declared {} metrics; at most {MAX_METRICS} supported",
                metric_specs.len()
            ));
        }
        for (i, spec) in metric_specs.iter().enumerate() {
            if spec.name.is_empty() {
                return bad(format!("env metric at index {i} has an empty name"));
            }
            if metric_specs[..i].iter().any(|prev| prev.name == spec.name) {
                return bad(format!("duplicate env metric name '{}'", spec.name));
            }
        }
        let mut slot_tags = env.slot_tags();
        for (i, tag) in slot_tags.iter().enumerate() {
            tag.validate(a)?;
            if slot_tags[..i].iter().any(|prev| prev.axis == tag.axis) {
                return bad(format!("duplicate SlotTag axis '{}'", tag.axis));
            }
        }
        let num_policies = cfg.num_policies;
        let agents_per_policy = cfg.agents_per_policy();
        if num_policies > 1 && slot_tags.is_empty() {
            let labels = (0..num_policies).map(|p| format!("policy_{p}"));
            let slot_ids = (0..a).map(|s| (s / agents_per_policy) as u16).collect();
            slot_tags.push(SlotTag::new("policy", labels, slot_ids));
        }
        let action_names: Vec<String> = env
            .action_names()
            .iter()
            .map(|&name| name.to_string())
            .collect();
        if !action_names.is_empty() && action_names.len() != n_act {
            return bad(format!(
                "env action_names has {} entries, expected 0 or {n_act}",
                action_names.len()
            ));
        }

        let nb = mb / B_BLK;
        let uses_action_mask = env.uses_action_mask();
        let total_epochs = (cfg.total_timesteps as f32 / (a * t) as f32).max(1.0);
        let hp = Hyper {
            cfg,
            num_policies,
            agents_per_policy,
            num_mb: agents_per_policy / mb,
            nb,
            ch: if nb.is_multiple_of(128) { 128 } else { 64 },
            tb: t * B_BLK,
            tc: t / 4,
            obs_dim,
            obs_stride,
            n_actions: n_act,
            uses_action_mask,
            use_cat: n_act != 2 || uses_action_mask,
            total_epochs,
            inv_nt: 1.0 / (mb * t) as f32,
        };

        let m_stride = metric_stride(metric_specs.len());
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

        // Env step I/O (no reward / terminal before the first step, all actions legal) and policy bookkeeping.
        let mut io = StepTensors {
            obs: zeros(stream, &[a, obs_stride])?,
            act: zeros(stream, &[a, 1])?,
            rew: zeros(stream, &[a, 1])?,
            term: zeros(stream, &[a, 1])?,
            trunc: zeros(stream, &[a, 1])?,
            mask: tensor_from_host(stream, &vec![1.0; a * ROW], &[a, ROW])?,
            metrics: metrics_step,
        };
        env.reset(stream, &mut io.reset_io())?;
        io.io().validate(a, obs_stride).map_err(map_cuda_err)?;
        let mut pst_list: Vec<GpuTensor<f32>> = (0..num_policies)
            .map(|_| zeros(stream, &[agents_per_policy, 8]))
            .collect::<Result<_>>()?;
        let mut stats_list: Vec<GpuTensor<f32>> = (0..num_policies)
            .map(|_| zeros(stream, &[mb, ROW]))
            .collect::<Result<_>>()?;
        let mut loss_m_list: Vec<GpuTensor<f32>> = (0..num_policies)
            .map(|_| zeros(stream, &[ROW]))
            .collect::<Result<_>>()?;
        let mut ep_m = zeros(stream, &[4])?;

        let bs_mb = 1usize << mb.trailing_zeros().min(12);
        let bs_a = 1usize << agents_per_policy.trailing_zeros().min(12);
        let stats_graph = CudaGraph::scope(stream, |s| {
            for (loss_m, stats) in loss_m_list.iter_mut().zip(&stats_list) {
                s.record(loss_sums(loss_m.partition([ROW]), stats).generics(g(&[bs_mb, mb])))?;
            }
            if num_policies == 1 {
                // SAFETY: `agents_per_policy` is a multiple of `bs_a` and `pst_list[0]` has shape `[a, 8]`.
                let ep_op = unsafe { ep_totals_f64((&mut ep_m).partition([4]), &pst_list[0]) };
                s.record(ep_op.generics(g(&[bs_a, agents_per_policy])))?;
            }
            Ok(())
        })
        .map_err(map_cuda_err)?;

        let (mode, bufs) = match cfg.precision {
            Precision::Bf16 => capture::<E, M, bf16>(
                stream,
                &hp,
                &mut env,
                &policy,
                &mut io,
                &mut pst_list,
                &mut metric_accum,
                &mut stats_list,
            )?,
            Precision::Fp32 => capture::<E, M, f32>(
                stream,
                &hp,
                &mut env,
                &policy,
                &mut io,
                &mut pst_list,
                &mut metric_accum,
                &mut stats_list,
            )?,
        };

        let use_per_slot = !slot_tags.is_empty() || !metric_specs.is_empty() || num_policies > 1;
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
            _env: env,
            io,
            pst_list,
            metric_accum,
            _stats_list: stats_list,
            loss_m_list,
            ep_m,
            stats_graph,
            bufs,
            prev: [0.0; 3],
            prev_slot_ep,
            prev_slot_m,
            metric_specs,
            slot_tags,
            action_names,
            n_actions: n_act,
            total_epochs,
            iter_count: 0,
            last_read_iter: 0,
            last_read_time: Instant::now(),
            mode,
            _policy: PhantomData,
        })
    }

    /// Debug: the last rollout's `[obs, aux, st1, st2]` buffers (`f32` sync `MinGru` only).
    #[doc(hidden)]
    pub fn debug_rollout(&self) -> Result<[Vec<f32>; 4]> {
        self.bufs.debug_rollout(&self.stream)
    }

    /// Copies policy `0`'s current weights to the host (synchronizes the stream; call outside the hot loop).
    pub fn policy_weights(&self) -> Result<PolicyWeights> {
        self.bufs.export_weights(&self.stream)
    }

    /// Copies independent policy `index`'s current weights to the host (`0..num_policies()`).
    pub fn policy_weights_at(&self, index: usize) -> Result<PolicyWeights> {
        self.bufs.export_weights_at(index, &self.stream)
    }

    /// Copies all `num_policies()` independent policies' current weights to the host.
    pub fn policy_weights_all(&self) -> Result<Vec<PolicyWeights>> {
        self.bufs.export_weights_all(&self.stream)
    }

    /// Number of independent policies trained in parallel (`PpoConfig::num_policies`).
    #[must_use]
    pub const fn num_policies(&self) -> usize {
        self.cfg.num_policies
    }

    /// Environment steps per [`Ppo::iterate`] (`agents * horizon`).
    #[must_use]
    pub const fn steps_per_iteration(&self) -> u64 {
        (self.cfg.agents * self.cfg.horizon) as u64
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
                unsafe { graph.launch().async_on(&self.stream) }.map_err(map_cuda_err)?;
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
                    ax.sync_weights_graph
                        .launch()
                        .async_on(&self.stream)
                        .map_err(map_cuda_err)?;
                    ax.ev_w.record(&self.stream).map_err(map_cuda_err)?;
                    ax.rollout_stream.wait(&ax.ev_w).map_err(map_cuda_err)?;
                    ax.rollout_graphs[write_slot]
                        .launch()
                        .async_on(&ax.rollout_stream)
                        .map_err(map_cuda_err)?;
                    ax.train_graphs[read_slot]
                        .launch()
                        .async_on(&self.stream)
                        .map_err(map_cuda_err)?;
                    ax.ev_r.record(&ax.rollout_stream).map_err(map_cuda_err)?;
                    self.stream.wait(&ax.ev_r).map_err(map_cuda_err)?;
                }
                ax.ready_slot = write_slot;
            }
        }
        self.iter_count += 1;
        Ok(())
    }

    /// Blocks until all enqueued GPU iterations have finished.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(map_cuda_err)?;
        if let ExecMode::Async(ax) = &self.mode {
            ax.rollout_stream.synchronize().map_err(map_cuda_err)?;
        }
        Ok(())
    }

    /// Replays one whole training iteration and waits for completion.
    pub fn iterate(&mut self) -> Result<()> {
        self.enqueue_iterate()?;
        self.stream.synchronize().map_err(map_cuda_err)
    }

    /// Cosine learning rate matching the on-device `lr_sched` kernel at the latest iteration.
    #[must_use]
    fn current_lr(&self) -> f32 {
        let base = self.cfg.lr;
        let min_lr = base * self.cfg.min_lr_ratio;
        let i = self.iter_count.saturating_sub(1) as f32;
        let u = i / self.total_epochs;
        min_lr + 0.5 * (base - min_lr) * (1.0 + (core::f32::consts::PI * u).cos())
    }

    /// Reads completed-episode stats, PPO diagnostics, live action distribution, custom environment
    /// metrics, and multi-axis [`SlotTag`] breakdowns since the previous call.
    ///
    /// When the environment declares neither `slot_tags()` nor `metric_specs()`, episode totals
    /// use the 32-byte device-reduced fast path.
    pub fn read_stats(&mut self) -> Result<PpoStats> {
        self.stats_graph
            .launch()
            .sync_on(&self.stream)
            .map_err(map_cuda_err)?;

        let now = Instant::now();
        let dt = now.duration_since(self.last_read_time).as_secs_f64();
        let d_iters = self.iter_count.saturating_sub(self.last_read_iter);
        let sps = if dt > 0.0 && d_iters > 0 {
            (d_iters as u64 * self.steps_per_iteration()) as f64 / dt
        } else {
            0.0
        };
        self.last_read_iter = self.iter_count;
        self.last_read_time = now;

        let mut l = [0.0f32; ROW];
        let inv_k = 1.0 / (self.cfg.num_policies as f32);
        for loss_m in &self.loss_m_list {
            let raw_l = tensor_to_host(loss_m, &self.stream)?;
            for (dst, &src) in l.iter_mut().zip(&raw_l) {
                *dst += src * inv_k;
            }
        }
        let mean_ret = f64::from(l[5]);
        let mean_ret2 = f64::from(l[6]);
        let mean_err2 = f64::from(l[7]);
        let mean_err = f64::from(l[8]);
        let var_ret = (mean_ret2 - mean_ret * mean_ret).max(0.0);
        let var_err = (mean_err2 - mean_err * mean_err).max(0.0);
        let explained_var = if var_ret > 1e-8 {
            (1.0 - var_err / var_ret) as f32
        } else {
            0.0
        };

        let action_dist = if self.iter_count > 0 {
            let acts = tensor_to_host(&self.io.act, &self.stream)?;
            let mut counts = vec![0u64; self.n_actions];
            for &a_val in &acts {
                let idx = a_val.round() as isize;
                if let Ok(u) = usize::try_from(idx)
                    && u < self.n_actions
                {
                    counts[u] += 1;
                }
            }
            let inv_a = 1.0 / (self.cfg.agents as f32);
            counts.into_iter().map(|c| c as f32 * inv_a).collect()
        } else {
            Vec::new()
        };

        let (episodes, metrics, tags) = if self.slot_tags.is_empty()
            && self.metric_specs.is_empty()
            && self.cfg.num_policies == 1
        {
            let ep = tensor_to_host(&self.ep_m, &self.stream)?;
            let [dl, dc, dr] = [0, 1, 2].map(|i| ep[i] - self.prev[i]);
            self.prev = [ep[0], ep[1], ep[2]];
            let episodes = (dc > 0.0).then_some(EpisodeStats {
                count: dc.round().max(0.0) as u64,
                mean_len: (dl / dc) as f32,
                mean_return: (dr / dc) as f32,
            });
            (episodes, Vec::new(), Vec::new())
        } else {
            self.read_per_slot_stats()?
        };

        Ok(PpoStats {
            iter: self.iter_count,
            total_steps: self.iter_count as u64 * self.steps_per_iteration(),
            sps,
            lr: self.current_lr(),
            episodes,
            policy_loss: l[0],
            value_loss: l[1],
            entropy: l[2],
            approx_kl: l[3],
            clip_frac: l[4],
            explained_var,
            action_names: self.action_names.clone(),
            action_dist,
            metrics,
            tags,
        })
    }

    /// Aggregates per-slot episode totals and custom GPU metrics globally and across all `slot_tags`.
    fn read_per_slot_stats(
        &mut self,
    ) -> Result<(Option<EpisodeStats>, Vec<MetricValue>, Vec<TagAxisStats>)> {
        let a = self.cfg.agents;
        let k = self.metric_specs.len();
        let mut pst_h = Vec::with_capacity(a * 8);
        for pst in &self.pst_list {
            pst_h.extend(tensor_to_host(pst, &self.stream)?);
        }
        let (m_tot_h, m_stride) = match &self.metric_accum {
            Some(ma) => (tensor_to_host(&ma.m_tot, &self.stream)?, ma.stride),
            None => (Vec::new(), 0),
        };

        let mut g_ep = [0.0f64; 3];
        let mut g_m = vec![0.0f64; k];
        let mut axis_ep: Vec<Vec<[f64; 3]>> = self
            .slot_tags
            .iter()
            .map(|t| vec![[0.0; 3]; t.labels.len()])
            .collect();
        let mut axis_m: Vec<Vec<f64>> = self
            .slot_tags
            .iter()
            .map(|t| vec![0.0; t.labels.len() * k])
            .collect();

        for slot in 0..a {
            let base = slot * 8;
            let tot = [
                f64::from(pst_h[base + 4]),
                f64::from(pst_h[base + 5]),
                f64::from(pst_h[base + 6]),
            ];
            let prev = self.prev_slot_ep[slot];
            let dl = tot[0] - prev[0];
            let dc = tot[1] - prev[1];
            let dr = tot[2] - prev[2];
            self.prev_slot_ep[slot] = tot;

            g_ep[0] += dl;
            g_ep[1] += dc;
            g_ep[2] += dr;

            for (ax_i, tag) in self.slot_tags.iter().enumerate() {
                let gid = usize::from(tag.slot_ids[slot]);
                axis_ep[ax_i][gid][0] += dl;
                axis_ep[ax_i][gid][1] += dc;
                axis_ep[ax_i][gid][2] += dr;
            }

            if k > 0 {
                let m_base = slot * m_stride;
                let p_base = slot * k;
                for m_i in 0..k {
                    let cur_m = f64::from(m_tot_h[m_base + m_i]);
                    let dm = cur_m - self.prev_slot_m[p_base + m_i];
                    self.prev_slot_m[p_base + m_i] = cur_m;
                    g_m[m_i] += dm;
                    for (ax_i, tag) in self.slot_tags.iter().enumerate() {
                        let gid = usize::from(tag.slot_ids[slot]);
                        axis_m[ax_i][gid * k + m_i] += dm;
                    }
                }
            }
        }

        let (episodes, metrics) = finalize_group(g_ep, &g_m, &self.metric_specs);
        let tags = self
            .slot_tags
            .iter()
            .enumerate()
            .map(|(ax_i, tag)| {
                let groups = tag
                    .labels
                    .iter()
                    .enumerate()
                    .map(|(gid, label)| {
                        let m_slice = if k > 0 {
                            &axis_m[ax_i][gid * k..(gid + 1) * k]
                        } else {
                            &[]
                        };
                        let (ep, mv) =
                            finalize_group(axis_ep[ax_i][gid], m_slice, &self.metric_specs);
                        TagGroupStats {
                            label: label.clone(),
                            episodes: ep,
                            metrics: mv,
                        }
                    })
                    .collect();
                TagAxisStats {
                    axis: tag.axis.clone(),
                    groups,
                }
            })
            .collect();

        Ok((episodes, metrics, tags))
    }
}

/// Converts raw `[delta_len, delta_count, delta_ret]` and custom metric deltas into typed summaries.
fn finalize_group(
    ep: [f64; 3],
    m_sums: &[f64],
    specs: &[MetricSpec],
) -> (Option<EpisodeStats>, Vec<MetricValue>) {
    let [dl, dc, dr] = ep;
    if dc <= 0.0 {
        return (None, Vec::new());
    }
    let episodes = Some(EpisodeStats {
        count: dc.round().max(0.0) as u64,
        mean_len: (dl / dc) as f32,
        mean_return: (dr / dc) as f32,
    });
    let metrics = specs
        .iter()
        .zip(m_sums)
        .map(|(spec, &ms)| {
            let value = match spec.agg {
                MetricAgg::Sum => (ms / dc) as f32,
                MetricAgg::Mean => {
                    if dl > 0.0 {
                        (ms / dl) as f32
                    } else {
                        0.0
                    }
                }
            };
            MetricValue {
                name: spec.name.to_string(),
                agg: spec.agg,
                value,
            }
        })
        .collect();
    (episodes, metrics)
}

impl<E: Env, M: Policy> Drop for Ppo<E, M> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let ExecMode::Async(ax) = &self.mode {
            let _ = ax.rollout_stream.synchronize();
        }
    }
}
