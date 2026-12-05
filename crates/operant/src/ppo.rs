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

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cuda_core::Event as CudaEvent;
use cutile::core::bf16;
use cutile::prelude::*;

use crate::env::{Env, ROW, StepIo};
use crate::kernels::{
    ep_totals_f64, loss_sums, lr_sched, ppo_seq, ppo_seq_cat, sample_categorical,
};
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
    /// Total parallel agents (multiple of `minibatch_size / horizon` and `32`).
    pub agents: usize,
    /// Rows per minibatch (`agents_in_minibatch * horizon`).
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

    /// Checks the exact-tiling requirements before anything is allocated or compiled.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Config(m));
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
        if self.agents == 0
            || !self.agents.is_multiple_of(mb)
            || !self.agents.is_multiple_of(AGENT_ALIGN)
        {
            return bad(format!(
                "agents ({}) must be a multiple of {mb} and {AGENT_ALIGN}",
                self.agents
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

/// Mean length and undiscounted return over episodes completed since the previous [`Ppo::read_stats`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeStats {
    /// Mean completed episode length.
    pub mean_len: f32,
    /// Mean completed undiscounted episode return.
    pub mean_return: f32,
}

/// Completed-episode means and losses (all from the last iteration / minibatch).
#[derive(Clone, Copy, Debug, Default)]
pub struct PpoStats {
    /// `Some` when at least one episode completed since the previous [`Ppo::read_stats`]; `None` otherwise.
    pub episodes: Option<EpisodeStats>,
    /// Policy loss of the last minibatch.
    pub policy_loss: f32,
    /// Value loss of the last minibatch.
    pub value_loss: f32,
    /// Entropy of the last minibatch.
    pub entropy: f32,
    /// Approximate KL of the last minibatch.
    pub approx_kl: f32,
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

/// One rollout's outputs in block-time-major layout (`[A/4, TB, F]`).
struct Slot<A: Elem> {
    obs: GpuTensor<A>,
    aux: GpuTensor<f32>,
    term: GpuTensor<A>,
    mask: GpuTensor<f32>,
}

impl<A: Elem> Slot<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper, alloc_mask: bool) -> Result<Self> {
        let groups = hp.cfg.agents / B_BLK;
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

/// Shared learner buffers (loss I/O + LR schedule), independent of policy architecture.
struct LearnerScratch<A: Elem> {
    dec: GpuTensor<f32>,
    gdec: GpuTensor<A>,
    step_dec: GpuTensor<f32>,
    lr_t: GpuTensor<f32>,
    it_t: GpuTensor<f32>,
}

impl<A: Elem> LearnerScratch<A> {
    fn new(stream: &Arc<CudaStream>, hp: &Hyper) -> Result<Self> {
        Ok(Self {
            dec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            gdec: zeros(stream, &[hp.nb, hp.tb, ROW])?,
            step_dec: zeros(stream, &[hp.cfg.agents, ROW])?,
            lr_t: zeros(stream, &[1])?,
            it_t: zeros(stream, &[1])?,
        })
    }
}

/// Records one `T`-step rollout: per step, policy inference + action sampling + env step.
#[allow(clippy::too_many_arguments)]
fn record_rollout<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    hp: &Hyper,
    slot_idx: usize,
    env: &mut E,
    io: &mut StepTensors,
    pst: &mut GpuTensor<f32>,
    step_dec: &mut GpuTensor<f32>,
    slot: &mut Slot<A>,
    policy: &mut S,
) -> DevResult {
    policy.record_save_rollout_state(s, slot_idx)?;
    let bg = RBM / B_BLK;
    let a = hp.cfg.agents;
    for t in 0..hp.cfg.horizon as i32 {
        let fused = policy.record_fused_rollout_step(
            s,
            FusedRolloutCtx {
                t,
                slot_obs: &mut slot.obs,
                slot_aux: &mut slot.aux,
                slot_term: &mut slot.term,
                act: &mut io.act,
                pst,
                obs: &io.obs,
                rew: &io.rew,
                term: &io.term,
                trunc: &io.trunc,
                mask: &io.mask,
            },
        );
        match fused {
            Some(res) => res?,
            None => {
                policy.record_infer(s, &io.obs, &io.term, step_dec)?;
                let save_mask = if hp.use_cat { "true" } else { "false" };
                let mut generics = ge(
                    A::TILE_NAME,
                    &[RBM, bg, B_BLK, hp.tb, hp.obs_stride, hp.n_actions],
                );
                generics.push(save_mask.into());
                // SAFETY: `agents % RBM == 0`, `step_dec` is `[A, 16]`, `slot` buffers match `[A/4, TB, F]`,
                // and when `SAVE_MASK = false` the mask store branch is eliminated at compile time.
                unsafe {
                    s.record(
                        sample_categorical(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            (&mut slot.mask).partition([bg, hp.tb, ROW]),
                            (&mut io.act).partition([RBM, 1]),
                            pst.partition([RBM, 8]),
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            &io.mask,
                            t,
                        )
                        .generics(generics),
                    )?;
                }
            }
        }
        let mut step_io = io.io();
        step_io.validate(a, hp.obs_stride)?;
        env.record_step(s, &mut step_io)?;
    }
    Ok(())
}

/// Records `update_epochs` passes over `slot`: LR schedule tick, then every minibatch.
fn record_learner<A: Elem, S: PolicyState<A>>(
    s: &Scope,
    hp: &Hyper,
    slot_idx: usize,
    slot: &Slot<A>,
    scratch: &mut LearnerScratch<A>,
    policy: &mut S,
    stats: &mut GpuTensor<f32>,
) -> DevResult {
    let c = &hp.cfg;
    s.record(lr_sched(
        (&mut scratch.lr_t).partition([1]),
        (&mut scratch.it_t).partition([1]),
        c.lr,
        c.lr * c.min_lr_ratio,
        hp.total_epochs,
    ))?;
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
    Ok(())
}

/// Device buffers the captured graphs point into. Owned by `Ppo` and never touched from the host except for reads.
struct Bufs<A: Elem, S: PolicyState<A>> {
    policy: S,
    slots: Vec<Slot<A>>,
    _scratch: LearnerScratch<A>,
}

trait Retained: Any {
    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights>;
    fn debug_rollout(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]>;
}

impl<A: Elem, S: PolicyState<A>> Retained for Bufs<A, S> {
    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
        self.policy.export_weights(stream)
    }

    fn debug_rollout(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 4]> {
        let obs_any: &dyn Any = &self.slots[0].obs;
        let Some(obs_f32) = obs_any.downcast_ref::<GpuTensor<f32>>() else {
            return Err(Error::Config(
                "debug_rollout requires Precision::Fp32".into(),
            ));
        };
        let [st1, st2] = self.policy.debug_slot0_states(stream)?;
        Ok([
            tensor_to_host(obs_f32, stream)?,
            tensor_to_host(&self.slots[0].aux, stream)?,
            st1,
            st2,
        ])
    }
}

/// Allocates the policy and rollout buffers for activation type `A` and captures the training graph(s).
#[allow(clippy::too_many_arguments)]
fn capture<E: Env, M: Policy, A: Elem>(
    stream: &Arc<CudaStream>,
    hp: &Hyper,
    env: &mut E,
    policy_spec: &M,
    io: &mut StepTensors,
    pst: &mut GpuTensor<f32>,
    stats: &mut GpuTensor<f32>,
) -> Result<(ExecMode, Box<dyn Retained>)> {
    let async_rollout = hp.cfg.execution == Execution::Async;
    let build_spec = PolicyBuildSpec {
        agents: hp.cfg.agents,
        horizon: hp.cfg.horizon,
        nb: hp.nb,
        ch: hp.ch,
        obs_dim: hp.obs_dim,
        obs_stride: hp.obs_stride,
        n_actions: hp.n_actions,
        uses_action_mask: hp.uses_action_mask,
        num_slots: if async_rollout { 2 } else { 1 },
        async_rollout,
        seed: hp.cfg.seed,
        max_grad_norm: hp.cfg.max_grad_norm,
        momentum: hp.cfg.momentum,
    };
    let mut policy = policy_spec.build::<A>(stream, build_spec)?;
    let mut scratch = LearnerScratch::<A>::new(stream, hp)?;
    let alloc_slot_mask = hp.use_cat || !policy.uses_fused_rollout();

    if !async_rollout {
        let mut slot = Slot::<A>::new(stream, hp, alloc_slot_mask)?;
        let graph = CudaGraph::scope(stream, |s| {
            record_rollout(
                s,
                hp,
                0,
                env,
                io,
                pst,
                &mut scratch.step_dec,
                &mut slot,
                &mut policy,
            )?;
            record_learner(s, hp, 0, &slot, &mut scratch, &mut policy, stats)
        })
        .map_err(map_cuda_err)?;
        let bufs = Bufs {
            policy,
            slots: vec![slot],
            _scratch: scratch,
        };
        return Ok((ExecMode::Sync { graph }, Box::new(bufs)));
    }

    // Async: rollout reads its own weight snapshot, refreshed from the learner once per iteration.
    let ctx = stream.context();
    let rollout_stream = ctx.new_stream().map_err(map_cuda_err)?;
    let ev_w = ctx.new_event_with_flags(None).map_err(map_cuda_err)?;
    let ev_r = ctx.new_event_with_flags(None).map_err(map_cuda_err)?;
    let mut slots = [
        Slot::<A>::new(stream, hp, alloc_slot_mask)?,
        Slot::<A>::new(stream, hp, alloc_slot_mask)?,
    ];

    let sync_weights_graph = CudaGraph::scope(stream, |s| policy.record_sync_rollout_weights(s))
        .map_err(map_cuda_err)?;
    let [s0, s1] = &mut slots;
    let mut roll = |slot_idx: usize, slot: &mut Slot<A>| {
        CudaGraph::scope(&rollout_stream, |s| {
            record_rollout(
                s,
                hp,
                slot_idx,
                env,
                io,
                pst,
                &mut scratch.step_dec,
                slot,
                &mut policy,
            )
        })
        .map_err(map_cuda_err)
    };
    let rollout_graphs = [roll(0, s0)?, roll(1, s1)?];
    let mut learn = |slot_idx: usize, slot: &Slot<A>| {
        CudaGraph::scope(stream, |s| {
            record_learner(s, hp, slot_idx, slot, &mut scratch, &mut policy, stats)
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
        policy,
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
        }
    }
}

/// GPU PPO trainer generic over an [`Env`] and [`Policy`] (defaults to [`MinGru`]).
///
/// The captured graphs hold raw device pointers into every `_`-prefixed field; they live as long as the graphs.
pub struct Ppo<E: Env, M: Policy = MinGru> {
    cfg: PpoConfig,
    stream: Arc<CudaStream>,
    _env: E,
    _io: StepTensors,
    _pst: GpuTensor<f32>,
    _stats: GpuTensor<f32>,
    loss_m: GpuTensor<f32>,
    ep_m: GpuTensor<f64>,
    stats_graph: CudaGraph<()>,
    bufs: Box<dyn Retained>,
    /// Episode length / count / return totals at the previous `read_stats`.
    prev: [f64; 3],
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
        let nb = mb / B_BLK;
        let uses_action_mask = env.uses_action_mask();
        let hp = Hyper {
            cfg,
            num_mb: a / mb,
            nb,
            ch: if nb.is_multiple_of(128) { 128 } else { 64 },
            tb: t * B_BLK,
            tc: t / 4,
            obs_dim,
            obs_stride,
            n_actions: n_act,
            uses_action_mask,
            use_cat: n_act != 2 || uses_action_mask,
            total_epochs: (cfg.total_timesteps as f32 / (a * t) as f32).max(1.0),
            inv_nt: 1.0 / (mb * t) as f32,
        };

        // Env step I/O (no reward / terminal before the first step, all actions legal) and policy bookkeeping.
        let mut io = StepTensors {
            obs: zeros(stream, &[a, obs_stride])?,
            act: zeros(stream, &[a, 1])?,
            rew: zeros(stream, &[a, 1])?,
            term: zeros(stream, &[a, 1])?,
            trunc: zeros(stream, &[a, 1])?,
            mask: tensor_from_host(stream, &vec![1.0; a * ROW], &[a, ROW])?,
        };
        env.reset(stream, &mut io.io())?;
        io.io().validate(a, obs_stride).map_err(map_cuda_err)?;
        let (mut pst, mut stats) = (zeros(stream, &[a, 8])?, zeros(stream, &[mb, ROW])?);
        let (mut loss_m, mut ep_m) = (zeros(stream, &[4])?, zeros(stream, &[4])?);

        let bs_mb = 1usize << mb.trailing_zeros().min(12);
        let bs_a = 1usize << a.trailing_zeros().min(12);
        let stats_graph = CudaGraph::scope(stream, |s| {
            s.record(loss_sums((&mut loss_m).partition([4]), &stats).generics(g(&[bs_mb, mb])))?;
            // SAFETY: `a` is a multiple of `bs_a` and `pst` has shape `[a, 8]`.
            let ep_op = unsafe { ep_totals_f64((&mut ep_m).partition([4]), &pst) };
            s.record(ep_op.generics(g(&[bs_a, a])))?;
            Ok(())
        })
        .map_err(map_cuda_err)?;

        let (mode, bufs) = match cfg.precision {
            Precision::Bf16 => capture::<E, M, bf16>(
                stream, &hp, &mut env, &policy, &mut io, &mut pst, &mut stats,
            )?,
            Precision::Fp32 => capture::<E, M, f32>(
                stream, &hp, &mut env, &policy, &mut io, &mut pst, &mut stats,
            )?,
        };

        Ok(Self {
            cfg,
            stream: Arc::clone(stream),
            _env: env,
            _io: io,
            _pst: pst,
            _stats: stats,
            loss_m,
            ep_m,
            stats_graph,
            bufs,
            prev: [0.0; 3],
            mode,
            _policy: PhantomData,
        })
    }

    /// Debug: the last rollout's `[obs, aux, st1, st2]` buffers (`f32` sync `MinGru` only).
    #[doc(hidden)]
    pub fn debug_rollout(&self) -> Result<[Vec<f32>; 4]> {
        self.bufs.debug_rollout(&self.stream)
    }

    /// Copies the learner's current policy weights to the host (synchronizes the stream; call outside the hot loop).
    pub fn policy_weights(&self) -> Result<PolicyWeights> {
        self.bufs.export_weights(&self.stream)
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
                unsafe { graph.launch().async_on(&self.stream) }.map_err(map_cuda_err)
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
                Ok(())
            }
        }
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

    /// Means over episodes completed since the last call, plus last-minibatch losses (48-byte D2H).
    pub fn read_stats(&mut self) -> Result<PpoStats> {
        self.stats_graph
            .launch()
            .sync_on(&self.stream)
            .map_err(map_cuda_err)?;
        let ep = tensor_to_host(&self.ep_m, &self.stream)?;
        let [dl, dc, dr] = [0, 1, 2].map(|i| ep[i] - self.prev[i]);
        self.prev = [ep[0], ep[1], ep[2]];
        let l = tensor_to_host(&self.loss_m, &self.stream)?;
        Ok(PpoStats {
            episodes: (dc > 0.0).then_some(EpisodeStats {
                mean_len: (dl / dc) as f32,
                mean_return: (dr / dc) as f32,
            }),
            policy_loss: l[0],
            value_loss: l[1],
            entropy: l[2],
            approx_kl: l[3],
        })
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
