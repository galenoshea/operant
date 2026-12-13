//! GPU end-to-end tests for custom `Env::metric_specs`, multi-axis `Env::slot_tags`,
//! `Env::action_names`, and rich `PpoStats` diagnostics (`clip_frac`, `explained_var`, `action_dist`).
#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use std::sync::Arc;

use cutile::prelude::*;
use operant::env::{Env, EnvHarness, EnvSpec, MetricSpec, ROW, Scope, StepIo};
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{CudaContext, CudaStream, Error, GpuTensor, Result, zeros};

const TEST_BM: usize = 16;

#[cutile::module]
mod test_metric_kernels {
    use cutile::core::*;

    /// Deterministic multi-axis test environment kernel:
    /// - `slot % 2 == 0` ("short") terminates every 4 steps; `slot % 2 == 1` ("long") every 8 steps.
    /// - `role = slot % 4`; reward per step = `role + 1`.
    /// - `metrics[0]` (`Sum`, "rew_bonus"): `2 * (role + 1)` per step.
    /// - `metrics[1]` (`Mean`, "speed"): `10 * (track + 1)` per step.
    /// - `metrics[2]` (`Sum`, "done_flag"): `1.0` on terminal step, `0.0` otherwise (must average to exactly `1.0`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn step_tagged<const BM: i32, const M: i32>(
        tick_io: &mut Tensor<f32, { [BM, 1] }>,
        obs_out: &mut Tensor<f32, { [BM, 16] }>,
        rew_out: &mut Tensor<f32, { [BM, 1] }>,
        term_out: &mut Tensor<f32, { [BM, 1] }>,
        trunc_out: &mut Tensor<f32, { [BM, 1] }>,
        metrics_out: &mut Tensor<f32, { [BM, M] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let zero1: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let two1: Tile<f32, { [BM, 1] }> = constant(2.0f32, c1);
        let four1: Tile<f32, { [BM, 1] }> = constant(4.0f32, c1);
        let eight1: Tile<f32, { [BM, 1] }> = constant(8.0f32, c1);
        let ten1: Tile<f32, { [BM, 1] }> = constant(10.0f32, c1);

        let base: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane: Tile<i32, { [BM] }> = iota(shape![BM]);
        let slot_i: Tile<i32, { [BM, 1] }> = (base + lane).reshape(c1);
        let one_i: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let three_i: Tile<i32, { [BM, 1] }> = constant(3i32, c1);
        let track_i: Tile<i32, { [BM, 1] }> = slot_i & one_i;
        let role_i: Tile<i32, { [BM, 1] }> = slot_i & three_i;

        let track_f: Tile<f32, { [BM, 1] }> = convert_tile(track_i);
        let role_f: Tile<f32, { [BM, 1] }> = convert_tile(role_i);
        let is_long: Tile<bool, { [BM, 1] }> = gt_tile(track_f, zero1);
        let max_len: Tile<f32, { [BM, 1] }> = select(is_long, eight1, four1);

        let tick: Tile<f32, { [BM, 1] }> = load_tile_mut(tick_io) + one1;
        let done_b: Tile<bool, { [BM, 1] }> = ge_tile(tick, max_len);
        let done_f: Tile<f32, { [BM, 1] }> = select(done_b, one1, zero1);
        let tick_n: Tile<f32, { [BM, 1] }> = select(done_b, zero1, tick);

        let rew: Tile<f32, { [BM, 1] }> = role_f + one1;
        let m0: Tile<f32, { [BM, 1] }> = two1 * rew;
        let m1: Tile<f32, { [BM, 1] }> = ten1 * (track_f + one1);
        let m2: Tile<f32, { [BM, 1] }> = done_f;

        tick_io.store(tick_n);
        rew_out.store(rew);
        term_out.store(done_f);
        trunc_out.store(zero1);

        let o01: Tile<f32, { [BM, 2] }> = cat(tick_n, role_f, 1i32);
        let z2: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape![BM, 2]);
        let z4: Tile<f32, { [BM, 4] }> = constant(0.0f32, shape![BM, 4]);
        let z8: Tile<f32, { [BM, 8] }> = constant(0.0f32, shape![BM, 8]);
        let o03: Tile<f32, { [BM, 4] }> = cat(o01, z2, 1i32);
        let o07: Tile<f32, { [BM, 8] }> = cat(o03, z4, 1i32);
        let o015: Tile<f32, { [BM, 16] }> = cat(o07, z8, 1i32);
        obs_out.store(o015);

        if M == 1i32 {
            metrics_out.store(m2.reshape(shape![BM, M]));
        } else {
            let m01: Tile<f32, { [BM, 2] }> = cat(m0, m1, 1i32);
            let m23: Tile<f32, { [BM, 2] }> = cat(m2, zero1, 1i32);
            let m03: Tile<f32, { [BM, 4] }> = cat(m01, m23, 1i32);
            metrics_out.store(m03.reshape(shape![BM, M]));
        }
    }
}

const THREE_METRICS: [MetricSpec; 3] = [
    MetricSpec::sum("rew_bonus"),
    MetricSpec::mean("speed"),
    MetricSpec::sum("done_flag"),
];

const ONE_METRIC: [MetricSpec; 1] = [MetricSpec::sum("done_flag")];

const ACT_NAMES: [&str; 4] = ["gas", "left", "right", "brake"];

struct TaggedMetricEnv {
    slots: usize,
    ticks: GpuTensor<f32>,
    single_metric: bool,
}

impl TaggedMetricEnv {
    fn new(stream: &Arc<CudaStream>, slots: usize, single_metric: bool) -> Result<Self> {
        Ok(Self {
            slots,
            ticks: zeros(stream, &[slots, 1])?,
            single_metric,
        })
    }
}

impl Env for TaggedMetricEnv {
    fn spec(&self) -> EnvSpec {
        let tracks = (0..self.slots).map(|i| (i % 2) as u16).collect();
        let roles = (0..self.slots).map(|i| (i % 4) as u16).collect();
        let metrics: &[MetricSpec] = if self.single_metric {
            &ONE_METRIC
        } else {
            &THREE_METRICS
        };
        EnvSpec::new(self.slots, 2, 4)
            .metrics(metrics)
            .actions(ACT_NAMES)
            .tag("track", ["short", "long"], tracks)
            .tag("role", ["alpha", "beta", "gamma", "delta"], roles)
    }

    fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
        Ok(())
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        let metrics = io
            .metrics
            .as_deref_mut()
            .ok_or_else(|| Error::Config("expected io.metrics to be allocated".into()))?;
        let stride = metrics.shape()[1] as usize;
        // SAFETY: `self.slots % TEST_BM == 0` and every tensor shape is validated by `StepIo::validate`.
        unsafe {
            scope.record(
                test_metric_kernels::step_tagged(
                    (&mut self.ticks).partition([TEST_BM, 1]),
                    io.obs.partition([TEST_BM, ROW]),
                    io.rewards.partition([TEST_BM, 1]),
                    io.terminated.partition([TEST_BM, 1]),
                    io.truncated.partition([TEST_BM, 1]),
                    metrics.partition([TEST_BM, stride]),
                )
                .generics(vec![TEST_BM.to_string(), stride.to_string()]),
            )?;
        }
        Ok(())
    }
}

fn small_cfg() -> PpoConfig {
    PpoConfig {
        agents: 256,
        minibatch_size: 4096,
        horizon: 16,
        update_epochs: 1,
        total_timesteps: 4096 * 10,
        precision: Precision::Fp32,
        execution: Execution::Sync,
        ..PpoConfig::default()
    }
}

#[test]
fn gpu_multi_axis_tags_and_custom_metrics_exact_parity() {
    if !cuda::gpu_available("gpu_multi_axis_tags_and_custom_metrics_exact_parity") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = small_cfg();
    let env = TaggedMetricEnv::new(&stream, cfg.agents, false).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    // Run 4 iterations (64 steps/slot = 16 short episodes + 8 long episodes per slot;
    // because `pst` / `accum_metrics` consume step `t` at step `t+1`, the 4th iteration leaves
    // the 64th step pending, so we run a 5th iteration and check window 2..=5 where every slot
    // completes an exact whole number of episodes).
    ppo.iterate().expect("iter 1");
    let _warmup = ppo.read_stats().expect("warmup stats");

    for _ in 0..4 {
        ppo.iterate().expect("iter");
    }
    let stats = ppo.read_stats().expect("read_stats");

    assert_eq!(stats.iter, 5);
    assert_eq!(stats.total_steps, 5 * 256 * 16);
    assert!(stats.sps > 0.0 && stats.sps.is_finite());
    assert!(stats.lr > 0.0 && stats.lr <= cfg.lr);
    assert!((0.0..=1.0).contains(&stats.clip_frac));
    assert!(stats.explained_var.is_finite() && stats.explained_var <= 1.001);

    assert_eq!(stats.action_names, ["gas", "left", "right", "brake"]);
    assert_eq!(stats.action_dist.len(), 4);
    let dist_sum: f32 = stats.action_dist.iter().sum();
    assert!((dist_sum - 1.0).abs() < 1e-4, "action_dist sum={dist_sum}");

    // Global checks: `done_flag` MUST be exact 1.0 (proves zero off-by-one between `pst` and `m_tot`).
    let ep = stats.episodes.expect("episodes completed");
    assert!(ep.count > 0);
    assert!(
        (stats.metric("done_flag").expect("done_flag") - 1.0).abs() < 1e-5,
        "done_flag={:?}",
        stats.metric("done_flag")
    );
    // Global step-weighted mean speed: half slots have speed 10, half have speed 20,
    // and in 64 steps every slot completes 64 steps of finished episodes -> exact 15.0!
    assert!(
        (stats.metric("speed").expect("speed") - 15.0).abs() < 1e-4,
        "global speed={:?}",
        stats.metric("speed")
    );

    // Per-track axis checks:
    let tracks = stats.tag("track").expect("track axis");
    let short = tracks.group("short").expect("short");
    let long = tracks.group("long").expect("long");
    let short_ep = short.episodes.expect("short ep");
    let long_ep = long.episodes.expect("long ep");
    assert!((short_ep.mean_len - 4.0).abs() < 1e-5);
    assert!((long_ep.mean_len - 8.0).abs() < 1e-5);
    // Short slots are even (role in {0, 2} -> rew in {1, 3} -> avg 2/step * 4 = 8.0).
    // Long slots are odd (role in {1, 3} -> rew in {2, 4} -> avg 3/step * 8 = 24.0).
    assert!((short_ep.mean_return - 8.0).abs() < 1e-4);
    assert!((long_ep.mean_return - 24.0).abs() < 1e-4);
    assert!((short.metric("speed").expect("s speed") - 10.0).abs() < 1e-5);
    assert!((long.metric("speed").expect("l speed") - 20.0).abs() < 1e-5);
    assert!((short.metric("rew_bonus").expect("s bonus") - 16.0).abs() < 1e-4);
    assert!((long.metric("rew_bonus").expect("l bonus") - 48.0).abs() < 1e-4);
    assert!((short.metric("done_flag").expect("s done") - 1.0).abs() < 1e-5);
    assert!((long.metric("done_flag").expect("l done") - 1.0).abs() < 1e-5);

    // Per-role axis checks:
    // alpha (role 0, even -> len 4, rew 1/step -> ret 4, bonus 8, speed 10)
    // beta  (role 1, odd  -> len 8, rew 2/step -> ret 16, bonus 32, speed 20)
    // gamma (role 2, even -> len 4, rew 3/step -> ret 12, bonus 24, speed 10)
    // delta (role 3, odd  -> len 8, rew 4/step -> ret 32, bonus 64, speed 20)
    let roles = stats.tag("role").expect("role axis");
    for (label, exp_len, exp_ret, exp_bonus, exp_speed) in [
        ("alpha", 4.0, 4.0, 8.0, 10.0),
        ("beta", 8.0, 16.0, 32.0, 20.0),
        ("gamma", 4.0, 12.0, 24.0, 10.0),
        ("delta", 8.0, 32.0, 64.0, 20.0),
    ] {
        let g = roles.group(label).expect(label);
        let gep = g.episodes.expect("role ep");
        assert!((gep.mean_len - exp_len).abs() < 1e-5, "{label} len");
        assert!((gep.mean_return - exp_ret).abs() < 1e-4, "{label} ret");
        assert!(
            (g.metric("rew_bonus").expect("bonus") - exp_bonus).abs() < 1e-4,
            "{label} bonus"
        );
        assert!(
            (g.metric("speed").expect("speed") - exp_speed).abs() < 1e-5,
            "{label} speed"
        );
        assert!(
            (g.metric("done_flag").expect("done") - 1.0).abs() < 1e-5,
            "{label} done"
        );
    }
}

#[test]
fn gpu_single_metric_stride_one_works() {
    if !cuda::gpu_available("gpu_single_metric_stride_one_works") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = small_cfg();
    let env = TaggedMetricEnv::new(&stream, cfg.agents, true).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    ppo.iterate().expect("iter 1");
    ppo.iterate().expect("iter 2");
    let stats = ppo.read_stats().expect("stats");
    assert_eq!(stats.metrics.len(), 1);
    assert!((stats.metric("done_flag").expect("done_flag") - 1.0).abs() < 1e-5);
}

#[test]
fn rejects_invalid_env_observability_metadata_before_gpu_alloc() {
    if !cuda::gpu_available("rejects_invalid_env_observability_metadata_before_gpu_alloc") {
        return;
    }
    struct BadMetaEnv {
        dup_metrics: bool,
        bad_action_names: bool,
    }
    impl Env for BadMetaEnv {
        fn spec(&self) -> EnvSpec {
            let mut spec = EnvSpec::new(256, 2, 2);
            if self.dup_metrics {
                const DUP: [MetricSpec; 2] = [MetricSpec::sum("x"), MetricSpec::mean("x")];
                spec = spec.metrics(&DUP);
            }
            if self.bad_action_names {
                spec = spec.actions(["only_one"]);
            }
            spec
        }
        fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
            Ok(())
        }
        fn record_step(&mut self, _scope: &Scope, _io: &mut StepIo<'_>) -> Result<()> {
            Ok(())
        }
    }

    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = small_cfg();
    assert!(matches!(
        Ppo::new(
            &stream,
            cfg,
            BadMetaEnv {
                dup_metrics: true,
                bad_action_names: false,
            }
        ),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Ppo::new(
            &stream,
            cfg,
            BadMetaEnv {
                dup_metrics: false,
                bad_action_names: true,
            }
        ),
        Err(Error::Config(_))
    ));
}

#[test]
fn gpu_reward_terms_and_live_role_weight_updates_work() {
    if !cuda::gpu_available("gpu_reward_terms_and_live_role_weight_updates_work") {
        return;
    }
    struct WeightedMetricEnv {
        slots: usize,
        ticks: GpuTensor<f32>,
        single_metric: bool,
    }
    impl WeightedMetricEnv {
        fn new(stream: &Arc<CudaStream>, slots: usize, single_metric: bool) -> Result<Self> {
            Ok(Self {
                slots,
                ticks: zeros(stream, &[slots, 1])?,
                single_metric,
            })
        }
    }
    impl Env for WeightedMetricEnv {
        fn spec(&self) -> EnvSpec {
            let half = self.slots / 2;
            if self.single_metric {
                const SINGLE_REW: [MetricSpec; 1] = [MetricSpec::reward("done_flag", 5.0)];
                return EnvSpec::new(self.slots, 2, 4)
                    .metrics(&SINGLE_REW)
                    .role_ranges([("A", half), ("B", half)])
                    .role_reward_weights("B", &[("done_flag", 9.0)]);
            }
            const REW_METRICS: [MetricSpec; 3] = [
                MetricSpec::reward("rew_bonus", 1.0),
                MetricSpec::reward_mean("speed", 0.0),
                MetricSpec::sum("done_flag"),
            ];
            EnvSpec::new(self.slots, 2, 4)
                .metrics(&REW_METRICS)
                .role_ranges([("A", half), ("B", half)])
                .role_reward_weights("B", &[("rew_bonus", 0.0), ("speed", 0.5)])
        }
        fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
            Ok(())
        }
        fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
            let metrics = io
                .metrics
                .as_deref_mut()
                .ok_or_else(|| Error::Config("expected io.metrics".into()))?;
            let stride = metrics.shape()[1] as usize;
            // SAFETY: `self.slots % TEST_BM == 0` and tensors are validated contiguous shapes.
            unsafe {
                scope.record(
                    test_metric_kernels::step_tagged(
                        (&mut self.ticks).partition([TEST_BM, 1]),
                        io.obs.partition([TEST_BM, ROW]),
                        io.rewards.partition([TEST_BM, 1]),
                        io.terminated.partition([TEST_BM, 1]),
                        io.truncated.partition([TEST_BM, 1]),
                        metrics.partition([TEST_BM, stride]),
                    )
                    .generics(vec![TEST_BM.to_string(), stride.to_string()]),
                )?;
            }
            Ok(())
        }
    }

    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    // 1. Verify M=1 (combine_rewards_1) + per-role override via EnvHarness.
    {
        let env = WeightedMetricEnv::new(&stream, 32, true).expect("env m1");
        let mut h = EnvHarness::new(stream.clone(), env).expect("harness m1");
        let zeros_act = [0.0_f32; 32];
        let mut snap = h.step(&zeros_act).expect("step 1");
        for _ in 0..3 {
            snap = h.step(&zeros_act).expect("step");
        }
        // Even slots terminate on step 4 (`done_flag == 1.0`), odd slots on step 8.
        assert!((snap.rewards[0] - 5.0).abs() < 1e-5);
        assert!((snap.rewards[16] - 9.0).abs() < 1e-5);
        assert!(snap.rewards[1].abs() < 1e-5);

        h.set_role_reward_weights("A", &[("done_flag", -2.5)])
            .expect("update A");
        for _ in 0..4 {
            snap = h.step(&zeros_act).expect("step");
        }
        assert!((snap.rewards[0] - (-2.5)).abs() < 1e-5);
        assert!((snap.rewards[16] - 9.0).abs() < 1e-5);
    }

    // 2. Verify M=4 inside Ppo + live `set_reward_weights` / `set_role_reward_weights`.
    let cfg = small_cfg();
    let env = WeightedMetricEnv::new(&stream, cfg.agents, false).expect("env m4");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    // Warm up 1 iter so subsequent 2-iter windows cover exactly 32 flushed steps (8 short + 4 long eps).
    ppo.iterate().expect("warmup");
    let _ = ppo.read_stats().expect("warmup drain");

    ppo.iterate().expect("iter 1");
    ppo.iterate().expect("iter 2");
    let st1 = ppo.read_stats().expect("stats 1");
    let roles1 = st1.tag("role").expect("role axis");
    let ret_a1 = roles1
        .group("A")
        .expect("A")
        .episodes
        .expect("A ep")
        .mean_return;
    let ret_b1 = roles1
        .group("B")
        .expect("B")
        .episodes
        .expect("B ep")
        .mean_return;
    assert!(
        (ret_a1 - (320.0 / 12.0)).abs() < 1e-4,
        "expected Role A mean_return 26.6667, got {ret_a1}"
    );
    assert!(
        (ret_b1 - 40.0).abs() < 1e-4,
        "expected Role B mean_return 40.0, got {ret_b1}"
    );

    ppo.set_reward_weights(&[("rew_bonus", 0.0), ("speed", 0.0), ("done_flag", 10.0)])
        .expect("set_reward_weights");
    ppo.set_role_reward_weights("B", &[("done_flag", -3.0)])
        .expect("set_role_reward_weights");
    let left = ppo
        .roles()
        .iter()
        .find(|role| role.name == "A")
        .unwrap()
        .offset;
    let right = ppo
        .roles()
        .iter()
        .find(|role| role.name == "B")
        .unwrap()
        .offset;
    assert!(
        ppo.reward_terms(left)
            .any(|(name, weight)| name == "done_flag" && weight == 10.0)
    );
    assert!(
        ppo.reward_terms(right)
            .any(|(name, weight)| name == "done_flag" && weight == -3.0)
    );

    assert!(matches!(
        ppo.set_reward_weights(&[("nonexistent", 1.0)]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        ppo.set_reward_weights(&[("done_flag", f32::NAN)]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        ppo.set_role_reward_weights("NO_SUCH_ROLE", &[("done_flag", 1.0)]),
        Err(Error::Config(_))
    ));

    // Flush one transition horizon so boundary episodes reflect only the new weights, then measure.
    ppo.iterate().expect("flush");
    let _ = ppo.read_stats().expect("drain");
    ppo.iterate().expect("iter after 1");
    ppo.iterate().expect("iter after 2");
    let st2 = ppo.read_stats().expect("stats 2");
    let roles2 = st2.tag("role").expect("role axis 2");
    let ret_a2 = roles2
        .group("A")
        .expect("A")
        .episodes
        .expect("A ep")
        .mean_return;
    let ret_b2 = roles2
        .group("B")
        .expect("B")
        .episodes
        .expect("B ep")
        .mean_return;
    assert!(
        (ret_a2 - 10.0).abs() < 1e-4,
        "expected Role A live-updated return 10.0, got {ret_a2}"
    );
    assert!(
        (ret_b2 - (-3.0)).abs() < 1e-4,
        "expected Role B live-updated return -3.0, got {ret_b2}"
    );
}
