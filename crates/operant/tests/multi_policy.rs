//! GPU integration test proving `PpoConfig::num_policies > 1` trains genuinely independent
//! neural networks in the same batched environment (even with identical observations and
//! opposite optimal actions).
#![cfg(feature = "cuda")]

use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cutile::prelude::*;
use operant::env::{Env, ROW, StepIo};
use operant::policy::{HostPolicy, MinGru};
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{
    CudaContext, CudaStream, GpuTensor, Result, enable_jit_cache, is_cuda_available, zeros,
};

const BM: usize = 16;

#[cutile::module]
mod opposite_bandit_kernels {
    use cutile::core::*;

    /// Identical observation `[1.0, 0.0]` for all slots, 4-step episodes:
    /// - First half (`slot < HALF`, Policy 0): `+1` for action 0, `-1` for action 1.
    /// - Second half (`slot >= HALF`, Policy 1): `-1` for action 0, `+1` for action 1.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn step_opposite<const BM: i32, const HALF: i32>(
        tick_io: &mut Tensor<f32, { [BM, 1] }>,
        obs_out: &mut Tensor<f32, { [BM, 16] }>,
        rew_out: &mut Tensor<f32, { [BM, 1] }>,
        term_out: &mut Tensor<f32, { [BM, 1] }>,
        trunc_out: &mut Tensor<f32, { [BM, 1] }>,
        act: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let zero1: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let neg1: Tile<f32, { [BM, 1] }> = constant(-1.0f32, c1);
        let half1: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let four1: Tile<f32, { [BM, 1] }> = constant(4.0f32, c1);

        let base: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane: Tile<i32, { [BM] }> = iota(shape![BM]);
        let slot_i: Tile<i32, { [BM, 1] }> = (base + lane).reshape(c1);
        let is_p1: Tile<bool, { [BM, 1] }> = ge_tile(slot_i, HALF.broadcast(c1));

        let a: Tile<f32, { [BM, 1] }> = act.partition(c1).load([pid.0, 0i32]);
        let picked_1: Tile<bool, { [BM, 1] }> = gt_tile(a, half1);
        let rew_p0: Tile<f32, { [BM, 1] }> = select(picked_1, neg1, one1);
        let rew_p1: Tile<f32, { [BM, 1] }> = select(picked_1, one1, neg1);
        let rew: Tile<f32, { [BM, 1] }> = select(is_p1, rew_p1, rew_p0);

        let tick: Tile<f32, { [BM, 1] }> = load_tile_mut(tick_io) + one1;
        let done_b: Tile<bool, { [BM, 1] }> = ge_tile(tick, four1);
        let done_f: Tile<f32, { [BM, 1] }> = select(done_b, one1, zero1);
        let tick_n: Tile<f32, { [BM, 1] }> = select(done_b, zero1, tick);

        tick_io.store(tick_n);
        rew_out.store(rew);
        term_out.store(done_f);
        trunc_out.store(zero1);

        let o01: Tile<f32, { [BM, 2] }> = cat(one1, zero1, 1i32);
        let z2: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape![BM, 2]);
        let z4: Tile<f32, { [BM, 4] }> = constant(0.0f32, shape![BM, 4]);
        let z8: Tile<f32, { [BM, 8] }> = constant(0.0f32, shape![BM, 8]);
        let o03: Tile<f32, { [BM, 4] }> = cat(o01, z2, 1i32);
        let o07: Tile<f32, { [BM, 8] }> = cat(o03, z4, 1i32);
        let o015: Tile<f32, { [BM, 16] }> = cat(o07, z8, 1i32);
        obs_out.store(o015);
    }
}

struct OppositeBanditEnv {
    slots: usize,
    ticks: GpuTensor<f32>,
}

impl OppositeBanditEnv {
    fn new(stream: &Arc<CudaStream>, slots: usize) -> Result<Self> {
        Ok(Self {
            slots,
            ticks: zeros(stream, &[slots, 1])?,
        })
    }
}

impl Env for OppositeBanditEnv {
    fn obs_dim(&self) -> usize {
        2
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn num_envs(&self) -> usize {
        self.slots
    }

    fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
        Ok(())
    }

    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        let half = self.slots / 2;
        // SAFETY: `self.slots % BM == 0` and all tensors are validated contiguous shapes.
        unsafe {
            scope.record(
                opposite_bandit_kernels::step_opposite(
                    (&mut self.ticks).partition([BM, 1]),
                    io.obs.partition([BM, ROW]),
                    io.rewards.partition([BM, 1]),
                    io.terminated.partition([BM, 1]),
                    io.truncated.partition([BM, 1]),
                    io.actions,
                )
                .generics(vec![BM.to_string(), half.to_string()]),
            )?;
        }
        Ok(())
    }
}

#[test]
fn two_independent_policies_learn_opposite_actions_in_async_bf16() {
    if !is_cuda_available() {
        return;
    }
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let cfg = PpoConfig {
        agents: 512,
        num_policies: 2,
        minibatch_size: 4096, // 256 agents/policy * 16 horizon = 1 minibatch per policy
        horizon: 16,
        update_epochs: 1,
        lr: 0.03,
        total_timesteps: 512 * 16 * 30,
        precision: Precision::Bf16,
        execution: Execution::Async,
        seed: 42,
        ..PpoConfig::default()
    };

    let env = OppositeBanditEnv::new(&stream, cfg.agents).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");
    assert_eq!(ppo.num_policies(), 2);

    for _ in 0..20 {
        ppo.enqueue_iterate().expect("iterate");
    }
    let _warmup = ppo.read_stats().expect("warmup stats");
    for _ in 0..5 {
        ppo.enqueue_iterate().expect("iterate");
    }
    let stats = ppo.read_stats().expect("stats");
    let policy_axis = stats.tag("policy").expect("auto policy tag");
    let p0_ret = policy_axis
        .group("policy_0")
        .and_then(|g| g.episodes)
        .expect("p0 ep")
        .mean_return;
    let p1_ret = policy_axis
        .group("policy_1")
        .and_then(|g| g.episodes)
        .expect("p1 ep")
        .mean_return;
    assert!(p0_ret > 2.5, "policy_0 failed to learn action 0: {p0_ret}");
    assert!(p1_ret > 2.5, "policy_1 failed to learn action 1: {p1_ret}");

    let all_weights = ppo.policy_weights_all().expect("weights_all");
    assert_eq!(all_weights.len(), 2);

    let mut h0 = HostPolicy::new(all_weights[0].clone());
    let mut h1 = HostPolicy::new(all_weights[1].clone());
    let obs = [1.0f32, 0.0];
    let (l0, _) = h0.forward_slice(&obs, 2, true);
    let (l1, _) = h1.forward_slice(&obs, 2, true);
    let act0 = if l0[1] > l0[0] { 1 } else { 0 };
    let act1 = if l1[1] > l1[0] { 1 } else { 0 };
    assert_eq!(act0, 0, "policy 0 should pick action 0, logits={l0:?}");
    assert_eq!(act1, 1, "policy 1 should pick action 1, logits={l1:?}");

    // Warm-start a fresh Ppo instance from the saved checkpoints and confirm both exact
    // weight round-trip and immediate high performance without re-training.
    let env2 = OppositeBanditEnv::new(&stream, cfg.agents).expect("env2");
    let mut ppo2 = Ppo::with_policy(
        &stream,
        cfg,
        env2,
        MinGru::default().with_initial_weights(all_weights.clone()),
    )
    .expect("ppo2");
    let exported = ppo2.policy_weights_all().expect("exported");
    assert_eq!(
        exported, all_weights,
        "warm-start weights must round-trip exactly"
    );
    ppo2.enqueue_iterate().expect("warm iter 1");
    ppo2.enqueue_iterate().expect("warm iter 2");
    let warm_stats = ppo2.read_stats().expect("warm stats");
    let warm_axis = warm_stats.tag("policy").expect("warm policy tag");
    let wp0 = warm_axis
        .group("policy_0")
        .and_then(|g| g.episodes)
        .expect("wp0")
        .mean_return;
    let wp1 = warm_axis
        .group("policy_1")
        .and_then(|g| g.episodes)
        .expect("wp1")
        .mean_return;
    assert!(wp0 > 2.5, "warm-started policy_0 regressed: {wp0}");
    assert!(wp1 > 2.5, "warm-started policy_1 regressed: {wp1}");
}
