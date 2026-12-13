//! GPU integration test proving multiple `Ppo::builder` policies train genuinely independent
//! neural networks in the same batched environment (even with identical observations and
//! opposite optimal actions).
#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use std::sync::Arc;

use cutile::prelude::*;
use operant::env::{Env, EnvSpec, ROW, Scope, StepIo};
use operant::kernels::generics;
use operant::policy::{HostPolicy, MinGru, Mlp, ModelKind, PolicyWeights};
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{
    CudaContext, CudaStream, GpuTensor, Result, enable_jit_cache, tensor_to_host, zeros,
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
        last_act_out: &mut Tensor<f32, { [BM, 1] }>,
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
        last_act_out.store(a);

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
    split: usize,
    roles: Vec<(&'static str, usize)>,
    ticks: GpuTensor<f32>,
    last_act: GpuTensor<f32>,
}

impl OppositeBanditEnv {
    fn new(stream: &Arc<CudaStream>, slots: usize) -> Result<Self> {
        let half = slots / 2;
        Self::with_roles(stream, half, vec![("LEFT", half), ("RIGHT", slots - half)])
    }

    fn with_roles(
        stream: &Arc<CudaStream>,
        split: usize,
        roles: Vec<(&'static str, usize)>,
    ) -> Result<Self> {
        let slots: usize = roles.iter().map(|(_, n)| *n).sum();
        Ok(Self {
            slots,
            split,
            roles,
            ticks: zeros(stream, &[slots, 1])?,
            last_act: zeros(stream, &[slots, 1])?,
        })
    }
}

impl Env for OppositeBanditEnv {
    fn spec(&self) -> EnvSpec {
        EnvSpec::new(self.slots, 2, 2).role_ranges(self.roles.iter().copied())
    }

    fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
        Ok(())
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        // SAFETY: `self.slots % BM == 0` and all tensors are validated contiguous shapes.
        unsafe {
            scope.record(
                opposite_bandit_kernels::step_opposite(
                    (&mut self.ticks).partition([BM, 1]),
                    io.obs.partition([BM, ROW]),
                    io.rewards.partition([BM, 1]),
                    io.terminated.partition([BM, 1]),
                    io.truncated.partition([BM, 1]),
                    (&mut self.last_act).partition([BM, 1]),
                    io.actions,
                )
                .generics(generics![BM, self.split]),
            )?;
        }
        Ok(())
    }
}

#[test]
fn two_independent_policies_learn_opposite_actions_in_async_bf16() {
    if !cuda::gpu_available("two_independent_policies_learn_opposite_actions_in_async_bf16") {
        return;
    }
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let cfg = PpoConfig {
        agents: 512,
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
    let mut ppo = Ppo::builder(&stream, cfg, env)
        .policy_per_role(MinGru::default())
        .build()
        .expect("ppo");
    assert_eq!(ppo.num_policies(), 2);
    assert_eq!(ppo.policy_names(), &["LEFT", "RIGHT"]);

    for _ in 0..20 {
        ppo.enqueue_iterate().expect("iterate");
    }
    let _warmup = ppo.read_stats().expect("warmup stats");
    for _ in 0..5 {
        ppo.enqueue_iterate().expect("iterate");
    }
    let stats = ppo.read_stats().expect("stats");
    let role_axis = stats.tag("role").expect("role tag");
    let p0_ret = role_axis
        .group("LEFT")
        .and_then(|g| g.episodes)
        .expect("p0 ep")
        .mean_return;
    let p1_ret = role_axis
        .group("RIGHT")
        .and_then(|g| g.episodes)
        .expect("p1 ep")
        .mean_return;
    assert!(p0_ret > 2.5, "LEFT failed to learn action 0: {p0_ret}");
    assert!(p1_ret > 2.5, "RIGHT failed to learn action 1: {p1_ret}");

    let all_weights = ppo.all_policy_weights().expect("weights_all");
    assert_eq!(all_weights.len(), 2);
    assert_eq!(
        ppo.policy_weights_by_name("LEFT").expect("by name"),
        all_weights[0]
    );
    assert_eq!(
        ppo.policy_weights_by_name("RIGHT").expect("by name"),
        all_weights[1]
    );

    let mut h0 = HostPolicy::new(all_weights[0].clone());
    let mut h1 = HostPolicy::new(all_weights[1].clone());
    let obs = [1.0f32, 0.0];
    assert_eq!(
        h0.act_greedy(&obs, true),
        0,
        "LEFT policy should pick action 0"
    );
    assert_eq!(
        h1.act_greedy(&obs, true),
        1,
        "RIGHT policy should pick action 1"
    );

    // Warm-start a fresh Ppo instance from the saved checkpoints and confirm both exact
    // weight round-trip and immediate high performance without re-training.
    let env2 = OppositeBanditEnv::new(&stream, cfg.agents).expect("env2");
    let mut ppo2 = Ppo::builder(&stream, cfg, env2)
        .policy_per_role(MinGru::default().with_initial_weights(all_weights.clone()))
        .build()
        .expect("ppo2");
    let exported = ppo2.all_policy_weights().expect("exported");
    assert_eq!(
        exported, all_weights,
        "warm-start weights must round-trip exactly"
    );
    ppo2.enqueue_iterate().expect("warm iter 1");
    ppo2.enqueue_iterate().expect("warm iter 2");
    let warm_stats = ppo2.read_stats().expect("warm stats");
    let warm_axis = warm_stats.tag("role").expect("warm role tag");
    let wp0 = warm_axis
        .group("LEFT")
        .and_then(|g| g.episodes)
        .expect("wp0")
        .mean_return;
    let wp1 = warm_axis
        .group("RIGHT")
        .and_then(|g| g.episodes)
        .expect("wp1")
        .mean_return;
    assert!(wp0 > 2.5, "warm-started LEFT regressed: {wp0}");
    assert!(wp1 > 2.5, "warm-started RIGHT regressed: {wp1}");
}

#[test]
fn mlp_export_warm_start_and_host_forward_into_work() {
    if !cuda::gpu_available("mlp_export_warm_start_and_host_forward_into_work") {
        return;
    }
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let cfg = PpoConfig {
        agents: 512,
        minibatch_size: 4096,
        horizon: 16,
        update_epochs: 1,
        lr: 0.03,
        total_timesteps: 512 * 16 * 25,
        precision: Precision::Fp32,
        execution: Execution::Sync,
        seed: 99,
        ..PpoConfig::default()
    };

    let env = OppositeBanditEnv::new(&stream, cfg.agents).expect("env");
    let mlp_spec = Mlp::with_hidden(32);
    let layout = cfg.validate_with(&env, &mlp_spec).expect("preflight");
    assert_eq!(layout.obs_dim, 2);
    assert_eq!(layout.n_actions, 2);

    let mut ppo = Ppo::builder(&stream, cfg, env)
        .policy("LEFT", mlp_spec.clone())
        .policy("RIGHT", mlp_spec)
        .build()
        .expect("mlp ppo");
    for _ in 0..15 {
        ppo.enqueue_iterate().expect("mlp iter");
    }
    ppo.synchronize().expect("sync");

    let all_w = ppo.all_policy_weights().expect("mlp export");
    assert_eq!(all_w.len(), 2);
    for w in &all_w {
        assert_eq!(w.kind, ModelKind::Mlp);
        assert_eq!(w.obs_dim, 2);
        assert_eq!(w.n_actions, 2);
    }

    // Zero-alloc HostPolicy::forward_into reflects both independently learned MLP policies.
    let mut h0 = HostPolicy::new(all_w[0].clone());
    let mut h1 = HostPolicy::new(all_w[1].clone());
    let mut l0 = [0.0_f32; 2];
    let mut l1 = [0.0_f32; 2];
    let v0 = h0.forward_into(&[1.0, 0.0], &mut l0, true);
    let v1 = h1.forward_into(&[1.0, 0.0], &mut l1, true);
    assert!(v0.is_finite() && v1.is_finite());
    assert!(l0[0] > l0[1], "mlp policy 0 should pick action 0: {l0:?}");
    assert!(l1[1] > l1[0], "mlp policy 1 should pick action 1: {l1:?}");

    // Warm-start round-trip on Mlp.
    let env2 = OppositeBanditEnv::new(&stream, cfg.agents).expect("env2");
    let ppo2 = Ppo::builder(&stream, cfg, env2)
        .policy_per_role(Mlp::with_hidden(32).with_initial_weights(all_w.clone()))
        .build()
        .expect("mlp warm-start");
    assert_eq!(ppo2.all_policy_weights().expect("re-export"), all_w);
}

#[test]
fn rollout_sampling_is_seeded_and_independent_across_policies() {
    if !cuda::gpu_available("rollout_sampling_is_seeded_and_independent_across_policies") {
        return;
    }
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let zero_mlp = PolicyWeights::new_mlp(
        32,
        2,
        ROW,
        2,
        vec![0.0; ROW * 32],
        vec![0.0; 32 * 32],
        vec![0.0; 32 * ROW],
    )
    .expect("zero mlp");
    let zero_gru = PolicyWeights::new_mingru(
        32,
        2,
        ROW,
        2,
        vec![0.0; ROW * 32],
        vec![0.0; 2 * 32 * 128],
        vec![0.0; 32 * ROW],
    )
    .expect("zero gru");

    let sample_mlp = |seed: u64| -> Vec<f32> {
        let cfg = PpoConfig {
            agents: 512,
            minibatch_size: 4096,
            horizon: 16,
            update_epochs: 1,
            lr: 0.0,
            total_timesteps: 512 * 16,
            precision: Precision::Fp32,
            execution: Execution::Sync,
            seed,
            ..PpoConfig::default()
        };
        let env = OppositeBanditEnv::new(&stream, cfg.agents).expect("env");
        let spec = Mlp::with_hidden(32).with_initial_weights(vec![zero_mlp.clone(); 2]);
        let mut ppo = Ppo::builder(&stream, cfg, env)
            .policy_per_role(spec)
            .build()
            .expect("ppo");
        ppo.iterate().expect("iter");
        tensor_to_host(&ppo.env().last_act, &stream).expect("last_act")
    };

    // Categorical sampler: deterministic for same seed, distinct across seeds and policies.
    let a1 = sample_mlp(101);
    let a2 = sample_mlp(101);
    let b = sample_mlp(202);
    assert_eq!(
        a1, a2,
        "same seed must produce bit-identical sampled actions"
    );
    assert_ne!(
        a1, b,
        "different seeds must produce distinct action streams"
    );
    let diff_policies = a1[..256]
        .iter()
        .zip(&a1[256..])
        .filter(|(x, y)| (*x - *y).abs() > 0.5)
        .count();
    assert!(
        diff_policies > 80,
        "identical policies must receive independent RNG streams (got {diff_policies}/256 diffs)"
    );

    // Fused binary sampler (`policy_step_bin`): same guarantees.
    let sample_gru = |seed: u64| -> Vec<f32> {
        let cfg = PpoConfig {
            agents: 512,
            minibatch_size: 4096,
            horizon: 16,
            update_epochs: 1,
            lr: 0.0,
            total_timesteps: 512 * 16,
            precision: Precision::Fp32,
            execution: Execution::Sync,
            seed,
            ..PpoConfig::default()
        };
        let env = OppositeBanditEnv::new(&stream, cfg.agents).expect("env");
        let spec = MinGru::with_hidden(32).with_initial_weights(vec![zero_gru.clone(); 2]);
        let mut ppo = Ppo::builder(&stream, cfg, env)
            .policy_per_role(spec)
            .build()
            .expect("ppo");
        ppo.iterate().expect("iter");
        tensor_to_host(&ppo.env().last_act, &stream).expect("last_act")
    };
    let g1 = sample_gru(303);
    let g2 = sample_gru(303);
    let g3 = sample_gru(404);
    assert_eq!(g1, g2, "fused binary sampler must reproduce same seed");
    assert_ne!(g1, g3, "fused binary sampler must vary with seed");
    let g_diff = g1[..256]
        .iter()
        .zip(&g1[256..])
        .filter(|(x, y)| (*x - *y).abs() > 0.5)
        .count();
    assert!(
        g_diff > 80,
        "fused binary policies must receive independent RNG streams (got {g_diff}/256 diffs)"
    );
}

#[test]
fn unequal_roles_shared_policy_and_frozen_opponent_work() {
    if !cuda::gpu_available("unequal_roles_shared_policy_and_frozen_opponent_work") {
        return;
    }
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let frozen_w = PolicyWeights::new_mlp(
        32,
        2,
        ROW,
        2,
        vec![0.05; ROW * 32],
        vec![-0.02; 32 * 32],
        vec![0.01; 32 * ROW],
    )
    .expect("frozen mlp");

    // 1,024 slots split asymmetrically:
    // - "LEADER" (256 slots): frozen checkpoint (never updates!)
    // - "WING_A" (256 slots) + "WING_B" (512 slots) = 768 slots sharing ONE trainable MLP policy.
    let cfg = PpoConfig {
        agents: 1024,
        minibatch_size: 4096, // 256 agents/minibatch -> 3 minibatches for shared WING policy
        horizon: 16,
        update_epochs: 1,
        lr: 0.03,
        total_timesteps: 1024 * 16 * 25,
        precision: Precision::Bf16,
        execution: Execution::Async,
        seed: 77,
        ..PpoConfig::default()
    };

    let env = OppositeBanditEnv::with_roles(
        &stream,
        256,
        vec![("LEADER", 256), ("WING_A", 256), ("WING_B", 512)],
    )
    .expect("env");

    let mut ppo = Ppo::builder(&stream, cfg, env)
        .frozen("LEADER", frozen_w.clone())
        .policy(["WING_A", "WING_B"], Mlp::with_hidden(32))
        .build()
        .expect("asymmetric builder");
    assert_eq!(ppo.policy_names(), &["LEADER", "WING_A+WING_B"]);

    for _ in 0..18 {
        ppo.enqueue_iterate().expect("iter");
    }
    let _warm = ppo.read_stats().expect("warm");
    for _ in 0..4 {
        ppo.enqueue_iterate().expect("iter");
    }
    let stats = ppo.read_stats().expect("stats");
    let role_axis = stats.tag("role").expect("role axis");
    let wa = role_axis
        .group("WING_A")
        .and_then(|g| g.episodes)
        .expect("WING_A")
        .mean_return;
    let wb = role_axis
        .group("WING_B")
        .and_then(|g| g.episodes)
        .expect("WING_B")
        .mean_return;
    assert!(wa > 2.5, "shared policy WING_A failed to learn: {wa}");
    assert!(wb > 2.5, "shared policy WING_B failed to learn: {wb}");

    // Frozen policy weights must remain bit-for-bit identical after training.
    let exported_frozen = ppo.policy_weights_by_name("LEADER").expect("frozen export");
    assert_eq!(
        exported_frozen, frozen_w,
        "frozen policy weights were modified during training"
    );
}
