//! End-to-end verification of general `Env`s (`n_actions = 5`, dynamic action masks, `obs_dim = 20`),
//! pluggable `Policy` models (`Mlp`, `MinGru::with_hidden(64)`), and configurable `horizon` / `update_epochs`.
use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cutile::prelude::*;
use operant::env::{Env, ROW, StepIo};
use operant::policy::{MinGru, Mlp};
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{CudaContext, CudaStream, GpuTensor, Result, is_cuda_available, zeros};
use operant_envs::CartPole;

const BM: usize = 16;
const OBS_DIM: usize = 20;
const OBS_STRIDE: usize = 32;
const N_ACT: usize = 5;

#[cutile::module]
#[allow(
    clippy::all,
    missing_debug_implementations,
    unreachable_pub,
    unused_parens
)]
mod bandit_kernels {
    use cutile::core::*;

    /// 5-action, 20-obs masked contextual bandit (`obs_stride = 32`, episode length = 8):
    /// - Target action `tgt` cycles deterministically in `{1, 2, 3}` (never `0` or `4`, which are masked out!).
    /// - `obs[slot, 16 + tgt] = 1.0` (in the second 16-col block, testing `obs_dim > 16`!).
    /// - `mask` sets actions `0` and `4` to `0.0` (illegal), `1, 2, 3` to `1.0` (legal).
    /// - Choosing `act == tgt` yields `+1.0`; other legal actions yield `0.0`; illegal actions yield `-10.0`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn masked_bandit_step<const BM: i32>(
        state_io: &mut Tensor<f32, { [BM, 4] }>,
        obs_o: &mut Tensor<f32, { [BM, 32] }>,
        rew_o: &mut Tensor<f32, { [BM, 1] }>,
        term_o: &mut Tensor<f32, { [BM, 1] }>,
        trunc_o: &mut Tensor<f32, { [BM, 1] }>,
        mask_o: &mut Tensor<f32, { [BM, 16] }>,
        act: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let row = scalar_to_tile(0i32);
        let a: Tile<f32, { [BM, 1] }> = act.partition(c1).load([pid.0, 0i32]);
        let st: Tile<f32, { [BM, 4] }> = load_tile_mut(state_io);
        let tgt: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(0i32)]);
        let tick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(1i32)]);
        let step_c: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(2i32)]);

        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let three: Tile<f32, { [BM, 1] }> = constant(3.0f32, c1);
        let four: Tile<f32, { [BM, 1] }> = constant(4.0f32, c1);
        let eight: Tile<f32, { [BM, 1] }> = constant(8.0f32, c1);
        let neg10: Tile<f32, { [BM, 1] }> = constant(-10.0f32, c1);

        // Illegal if act < 0.5 (action 0) or act > 3.5 (action 4).
        let th35: Tile<f32, { [BM, 1] }> = constant(3.5f32, c1);
        let is_ill_lo: Tile<bool, { [BM, 1] }> = lt_tile(a, half);
        let is_ill_hi: Tile<bool, { [BM, 1] }> = gt_tile(a, th35);
        let is_hit: Tile<bool, { [BM, 1] }> = lt_tile(absf(a - tgt), half);
        let mut rew: Tile<f32, { [BM, 1] }> = select(is_hit, one, zero);
        rew = select(is_ill_lo, neg10, rew);
        rew = select(is_ill_hi, neg10, rew);

        let ntick: Tile<f32, { [BM, 1] }> = tick + one;
        let done: Tile<bool, { [BM, 1] }> = ge_tile(ntick, eight);
        let otick: Tile<f32, { [BM, 1] }> = select(done, zero, ntick);
        let nstep: Tile<f32, { [BM, 1] }> = step_c + one;

        // Next target in {1, 2, 3}: cycles `(tgt % 3) + 1`, initialized cleanly from slot id + step.
        let ntgt_raw: Tile<f32, { [BM, 1] }> = tgt + one;
        let ntgt: Tile<f32, { [BM, 1] }> = select(ge_tile(ntgt_raw, four), one, ntgt_raw);
        let s01: Tile<f32, { [BM, 2] }> = cat(ntgt, otick, 1i32);
        let s23: Tile<f32, { [BM, 2] }> = cat(nstep, zero, 1i32);
        let s_out: Tile<f32, { [BM, 4] }> = cat(s01, s23, 1i32);
        state_io.store(s_out);

        // Encode `ntgt` as one-hot in obs cols `17..=19` (i.e. `16 + ntgt`, exercising `obs_dim = 20 > 16`!).
        let qtr: Tile<f32, { [BM, 1] }> = constant(0.25f32, c1);
        let off16: Tile<i32, { [BM, 1] }> = constant(16i32, c1);
        let one32: Tile<f32, { [BM, 32] }> = constant(1.0f32, shape![BM, 32]);
        let zero32: Tile<f32, { [BM, 32] }> = constant(0.0f32, shape![BM, 32]);
        let col32_1d: Tile<i32, { [32] }> = iota(shape![32]);
        let col32: Tile<i32, { [BM, 32] }> =
            col32_1d.reshape(shape![1, 32]).broadcast(shape![BM, 32]);
        let ntgt_i: Tile<i32, { [BM, 1] }> = convert_tile(ntgt + qtr);
        let tgt_col: Tile<i32, { [BM, 32] }> = (ntgt_i + off16).broadcast(shape![BM, 32]);
        let obs_val: Tile<f32, { [BM, 32] }> = select(eq_tile(col32, tgt_col), one32, zero32);
        obs_o.store(obs_val);

        // Dynamic mask: actions 1, 2, 3 legal; actions 0 and 4 illegal!
        let c16 = shape![BM, 16];
        let one16_i: Tile<i32, { [BM, 16] }> = constant(1i32, c16);
        let three16_i: Tile<i32, { [BM, 16] }> = constant(3i32, c16);
        let one16_f: Tile<f32, { [BM, 16] }> = constant(1.0f32, c16);
        let zero16_f: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let col16_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col16: Tile<i32, { [BM, 16] }> = col16_1d.reshape(shape![1, 16]).broadcast(c16);
        let ge1: Tile<bool, { [BM, 16] }> = ge_tile(col16, one16_i);
        let le3: Tile<bool, { [BM, 16] }> = le_tile(col16, three16_i);
        let mk_le3: Tile<f32, { [BM, 16] }> = select(le3, one16_f, zero16_f);
        let mk: Tile<f32, { [BM, 16] }> = select(ge1, mk_le3, zero16_f);
        mask_o.store(mk);
        let _ = three;
        rew_o.store(rew);
        let term_v: Tile<f32, { [BM, 1] }> = select(done, one, zero);
        term_o.store(term_v);
        trunc_o.store(zero);
    }

    /// Initializes `state`, `obs`, and `mask` for `MaskedBanditEnv::reset`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn masked_bandit_reset<const BM: i32>(
        state_io: &mut Tensor<f32, { [BM, 4] }>,
        obs_o: &mut Tensor<f32, { [BM, 32] }>,
        mask_o: &mut Tensor<f32, { [BM, 16] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let base_id: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let lane: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let one_i: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let three_i: Tile<i32, { [BM, 1] }> = constant(3i32, c1);
        let off16: Tile<i32, { [BM, 1] }> = constant(16i32, c1);
        let tgt_i: Tile<i32, { [BM, 1] }> = (lane - (lane / three_i) * three_i) + one_i;
        let tgt: Tile<f32, { [BM, 1] }> = convert_tile(tgt_i);
        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let s01: Tile<f32, { [BM, 2] }> = cat(tgt, zero, 1i32);
        let s23: Tile<f32, { [BM, 2] }> = cat(zero, zero, 1i32);
        let s_out: Tile<f32, { [BM, 4] }> = cat(s01, s23, 1i32);
        state_io.store(s_out);

        let one32: Tile<f32, { [BM, 32] }> = constant(1.0f32, shape![BM, 32]);
        let zero32: Tile<f32, { [BM, 32] }> = constant(0.0f32, shape![BM, 32]);
        let col32_1d: Tile<i32, { [32] }> = iota(shape![32]);
        let col32: Tile<i32, { [BM, 32] }> =
            col32_1d.reshape(shape![1, 32]).broadcast(shape![BM, 32]);
        let tgt_col: Tile<i32, { [BM, 32] }> = (tgt_i + off16).broadcast(shape![BM, 32]);
        let obs_val: Tile<f32, { [BM, 32] }> = select(eq_tile(col32, tgt_col), one32, zero32);
        obs_o.store(obs_val);

        let c16 = shape![BM, 16];
        let one16_i: Tile<i32, { [BM, 16] }> = constant(1i32, c16);
        let three16_i: Tile<i32, { [BM, 16] }> = constant(3i32, c16);
        let one16_f: Tile<f32, { [BM, 16] }> = constant(1.0f32, c16);
        let zero16_f: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let col16_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col16: Tile<i32, { [BM, 16] }> = col16_1d.reshape(shape![1, 16]).broadcast(c16);
        let ge1: Tile<bool, { [BM, 16] }> = ge_tile(col16, one16_i);
        let le3: Tile<bool, { [BM, 16] }> = le_tile(col16, three16_i);
        let mk_le3: Tile<f32, { [BM, 16] }> = select(le3, one16_f, zero16_f);
        let mk: Tile<f32, { [BM, 16] }> = select(ge1, mk_le3, zero16_f);
        mask_o.store(mk);
    }
}

struct MaskedBanditEnv {
    n: usize,
    state: GpuTensor<f32>,
}

impl MaskedBanditEnv {
    fn new(stream: &Arc<CudaStream>, n: usize) -> Result<Self> {
        Ok(Self {
            n,
            state: zeros(stream, &[n, 4])?,
        })
    }
}

impl Env for MaskedBanditEnv {
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }
    fn n_actions(&self) -> usize {
        N_ACT
    }
    fn num_envs(&self) -> usize {
        self.n
    }
    fn uses_action_mask(&self) -> bool {
        true
    }
    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        io.validate(self.n, OBS_STRIDE)
            .map_err(operant::map_cuda_err)?;
        // SAFETY: `self.n % BM == 0` and all tensor shapes match kernel signatures.
        let op = unsafe {
            bandit_kernels::masked_bandit_reset(
                (&mut self.state).partition([BM, 4]),
                (&mut *io.obs).partition([BM, OBS_STRIDE]),
                (&mut *io.mask).partition([BM, ROW]),
            )
        };
        op.generics(vec![BM.to_string()])
            .sync_on(stream)
            .map_err(operant::map_cuda_err)?;
        Ok(())
    }
    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        io.validate(self.n, OBS_STRIDE)?;
        // SAFETY: `self.n % BM == 0` and all tensor shapes match kernel signatures.
        let op = unsafe {
            bandit_kernels::masked_bandit_step(
                (&mut self.state).partition([BM, 4]),
                (&mut *io.obs).partition([BM, OBS_STRIDE]),
                (&mut *io.rewards).partition([BM, 1]),
                (&mut *io.terminated).partition([BM, 1]),
                (&mut *io.truncated).partition([BM, 1]),
                (&mut *io.mask).partition([BM, ROW]),
                io.actions,
            )
        };
        scope.record(op.generics(vec![BM.to_string()]))?;
        Ok(())
    }
}

#[test]
fn mlp_solves_cartpole_bf16_and_runs_async_horizon16_multi_epoch() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    // 1. Mlp(64) in bf16 solves CartPole.
    let cfg = PpoConfig {
        agents: 4096,
        minibatch_size: 16384,
        horizon: 32,
        update_epochs: 1,
        total_timesteps: 15_000_000,
        precision: Precision::Bf16,
        execution: Execution::Sync,
        seed: 73,
        ..PpoConfig::default()
    };
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(64)).expect("ppo");
    let mut reached = false;
    for _ in 0..80 {
        ppo.iterate().expect("iterate");
        let st = ppo.read_stats().expect("stats");
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
        if st.episodes.is_some_and(|ep| ep.mean_len >= 195.0) {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "Mlp(64) bf16 did not solve CartPole within 80 iterations"
    );

    // 2. Mlp(32) in fp32 async with horizon = 16 and update_epochs = 2.
    let cfg_ax = PpoConfig {
        agents: 1024,
        minibatch_size: 4096, // 256 agents * 16 steps
        horizon: 16,
        update_epochs: 2,
        total_timesteps: 5_000_000,
        precision: Precision::Fp32,
        execution: Execution::Async,
        seed: 99,
        ..PpoConfig::default()
    };
    let env_ax = CartPole::new(&stream, cfg_ax.agents, cfg_ax.seed + 1).expect("env");
    let mut ppo_ax = Ppo::with_policy(&stream, cfg_ax, env_ax, Mlp::with_hidden(32)).expect("ppo");
    for _ in 0..8 {
        ppo_ax.enqueue_iterate().expect("enqueue");
    }
    ppo_ax.synchronize().expect("sync");
    let st = ppo_ax.read_stats().expect("stats");
    assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
    assert!(st.episodes.is_some_and(|ep| ep.mean_len > 5.0));
}

#[test]
fn mingru_hidden64_and_horizon64_solve_cartpole() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = PpoConfig {
        agents: 2048,
        minibatch_size: 16384, // 256 agents * 64 steps -> CH = 64, TB = 256 (NR = 2)
        horizon: 64,
        update_epochs: 1,
        total_timesteps: 15_000_000,
        precision: Precision::Bf16,
        execution: Execution::Sync,
        seed: 73,
        ..PpoConfig::default()
    };
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::with_policy(&stream, cfg, env, MinGru::with_hidden(64)).expect("ppo");
    let mut reached = false;
    for _ in 0..80 {
        ppo.iterate().expect("iterate");
        let st = ppo.read_stats().expect("stats");
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
        if st.episodes.is_some_and(|ep| ep.mean_len >= 195.0) {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "MinGru(64) with horizon=64 did not solve CartPole within 80 iterations"
    );
}

#[test]
fn masked_5_action_20_obs_env_trains_with_mingru_and_mlp() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = PpoConfig {
        agents: 1024,
        minibatch_size: 8192,
        horizon: 32,
        update_epochs: 1,
        lr: 0.05,
        total_timesteps: 5_000_000,
        precision: Precision::Fp32,
        execution: Execution::Sync,
        seed: 42,
        ..PpoConfig::default()
    };

    // 1. MinGru(32) handles obs_dim = 20 (obs_stride = 32), n_actions = 5, dynamic masks.
    let env1 = MaskedBanditEnv::new(&stream, cfg.agents).expect("env");
    let mut ppo1 = Ppo::with_policy(&stream, cfg, env1, MinGru::with_hidden(32)).expect("ppo1");
    let mut best1 = f32::NEG_INFINITY;
    for _ in 0..30 {
        ppo1.iterate().expect("iter1");
        let st = ppo1.read_stats().expect("stats1");
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
        if let Some(ep) = st.episodes {
            // If an illegal action were ever picked (-10 reward), mean return would go strongly negative.
            assert!(
                ep.mean_return >= 0.0,
                "MinGru picked a masked illegal action! mean_return={}",
                ep.mean_return
            );
            best1 = best1.max(ep.mean_return);
        }
    }
    assert!(
        best1 > 6.5,
        "MinGru failed to learn 5-action masked bandit (best mean_return={best1:.2} / 8.0)"
    );

    // 2. Mlp(32) in bf16 on the same 5-action masked 20-obs env.
    let cfg_mlp = PpoConfig {
        precision: Precision::Bf16,
        ..cfg
    };
    let env2 = MaskedBanditEnv::new(&stream, cfg_mlp.agents).expect("env");
    let mut ppo2 = Ppo::with_policy(&stream, cfg_mlp, env2, Mlp::with_hidden(32)).expect("ppo2");
    let mut best2 = f32::NEG_INFINITY;
    for _ in 0..30 {
        ppo2.iterate().expect("iter2");
        let st = ppo2.read_stats().expect("stats2");
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
        if let Some(ep) = st.episodes {
            assert!(
                ep.mean_return >= 0.0,
                "Mlp picked a masked illegal action! mean_return={}",
                ep.mean_return
            );
            best2 = best2.max(ep.mean_return);
        }
    }
    assert!(
        best2 > 6.5,
        "Mlp failed to learn 5-action masked bandit (best mean_return={best2:.2} / 8.0)"
    );
}
