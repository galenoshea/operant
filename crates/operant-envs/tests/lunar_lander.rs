//! GPU↔CPU physics parity and end-to-end PPO training verification for `LunarLander`.
use cutile::prelude::{CudaGraph, DeviceOp};
use operant::env::{Env, ROW, StepIo};
use operant::policy::HostPolicy;
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::rng::Xoshiro256PlusPlus;
use operant::{CudaContext, is_cuda_available, tensor_from_host, tensor_to_host, zeros};
use operant_envs::{
    LUNAR_LANDER_ACTIONS, LUNAR_LANDER_OBS_DIM, LanderAction, LanderOutcome, LunarLander,
    LunarLanderState, lunar_lander_step,
};

#[test]
fn gpu_and_cpu_lunar_lander_physics_match() {
    if !is_cuda_available() {
        return;
    }
    const N: usize = 32;
    const SEED: u64 = 1234;
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let mut env = LunarLander::new(&stream, N, SEED).expect("env");
    let mut obs = zeros::<f32>(&stream, &[N, ROW]).expect("obs");
    let mut rew = zeros::<f32>(&stream, &[N, 1]).expect("rew");
    let mut term = zeros::<f32>(&stream, &[N, 1]).expect("term");
    let mut trunc = zeros::<f32>(&stream, &[N, 1]).expect("trunc");
    let mut mask = tensor_from_host(&stream, &vec![1.0_f32; N * ROW], &[N, ROW]).expect("mask");
    let init_act = zeros::<f32>(&stream, &[N, 1]).expect("act");

    {
        let mut io = StepIo {
            obs: &mut obs,
            actions: &init_act,
            rewards: &mut rew,
            terminated: &mut term,
            truncated: &mut trunc,
            mask: &mut mask,
            metrics: None,
        };
        env.reset(&stream, &mut io).expect("reset");
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut cpu_states: Vec<LunarLanderState> =
        (0..N).map(|_| LunarLanderState::sample(&mut rng)).collect();
    let mut alive = [true; N];

    let gpu_obs0 = tensor_to_host(&obs, &stream).expect("obs0");
    for (i, st) in cpu_states.iter().enumerate() {
        let co = st.obs();
        for k in 0..LUNAR_LANDER_OBS_DIM {
            assert!(
                (gpu_obs0[i * ROW + k] - co[k]).abs() < 1e-6,
                "initial obs mismatch slot {i} col {k}"
            );
        }
    }

    // Pre-allocate all action buffers before any graph capture so no async frees race with capture.
    let act_vecs: Vec<Vec<f32>> = (0..40)
        .map(|step| (0..N).map(|i| ((i + step) % 4) as f32).collect())
        .collect();
    let act_bufs: Vec<_> = act_vecs
        .iter()
        .map(|v| tensor_from_host(&stream, v, &[N, 1]).expect("act_d"))
        .collect();
    stream.synchronize().expect("sync init");

    for (step, (act_vec, act_d)) in act_vecs.iter().zip(&act_bufs).enumerate() {
        let graph = CudaGraph::scope(&stream, |scope| {
            let mut io = StepIo {
                obs: &mut obs,
                actions: act_d,
                rewards: &mut rew,
                terminated: &mut term,
                truncated: &mut trunc,
                mask: &mut mask,
                metrics: None,
            };
            env.record_step(scope, &mut io)
        })
        .expect("capture");
        graph.launch().sync_on(&stream).expect("launch");

        let g_obs = tensor_to_host(&obs, &stream).expect("g_obs");
        let g_rew = tensor_to_host(&rew, &stream).expect("g_rew");
        let g_term = tensor_to_host(&term, &stream).expect("g_term");

        for i in 0..N {
            if !alive[i] {
                continue;
            }
            let a = LanderAction::from_u32(act_vec[i] as u32);
            let (next, r, outcome) = lunar_lander_step(cpu_states[i], a);
            cpu_states[i] = next;

            assert!(
                (g_rew[i] - r).abs() < 5e-3,
                "step {step} slot {i} rew mismatch: gpu={} cpu={}",
                g_rew[i],
                r
            );
            let cpu_term = matches!(outcome, LanderOutcome::Landed | LanderOutcome::Crashed);
            assert_eq!(
                g_term[i] > 0.5,
                cpu_term,
                "step {step} slot {i} term mismatch: gpu={} outcome={outcome:?}",
                g_term[i]
            );
            if cpu_term || outcome == LanderOutcome::TimedOut {
                alive[i] = false;
            } else {
                let co = next.obs();
                for k in 0..LUNAR_LANDER_OBS_DIM {
                    assert!(
                        (g_obs[i * ROW + k] - co[k]).abs() < 2e-4,
                        "step {step} slot {i} obs[{k}] mismatch: gpu={} cpu={}",
                        g_obs[i * ROW + k],
                        co[k]
                    );
                }
            }
        }
    }
}

#[test]
fn ppo_learns_lunar_lander_and_lands_on_cpu_host_policy() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = PpoConfig {
        agents: 4096,
        minibatch_size: 16384, // 256 agents * 64 steps
        horizon: 64,
        update_epochs: 1,
        total_timesteps: 80_000_000,
        lr: 0.015,
        min_lr_ratio: 0.05,
        vf_clip: 5.0,
        ent_coef: 0.02,
        precision: Precision::Bf16,
        execution: Execution::Sync,
        seed: 42,
        ..PpoConfig::default()
    };
    let env = LunarLander::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    let mut best_return = f32::NEG_INFINITY;
    for it in 0..200 {
        ppo.iterate().expect("iterate");
        let st = ppo.read_stats().expect("stats");
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
        if let Some(ep) = st.episodes {
            best_return = best_return.max(ep.mean_return);
            if it % 20 == 0 || ep.mean_return >= 18.0 {
                eprintln!(
                    "iter {it:3}: mean_return={:6.2} (classic {:6.1}) mean_len={:5.1} ent={:.3}",
                    ep.mean_return,
                    ep.mean_return * 10.0,
                    ep.mean_len,
                    st.entropy
                );
            }
            if ep.mean_return >= 18.0 {
                break;
            }
        }
    }
    assert!(
        best_return >= 15.0,
        "LunarLander did not learn to land reliably (best mean_return={best_return:.2})"
    );

    // Export trained weights and evaluate 50 greedy landings on CPU via HostPolicy!
    let weights = ppo.policy_weights().expect("weights");
    let mut policy = HostPolicy::new(weights);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    let mut landings = 0usize;
    let mut total_ret = 0.0_f32;
    for _ in 0..50 {
        let mut st = LunarLanderState::sample(&mut rng);
        let mut reset_hidden = true;
        let mut ep_ret = 0.0_f32;
        loop {
            let (logits, _) = policy.forward_slice(&st.obs(), LUNAR_LANDER_ACTIONS, reset_hidden);
            reset_hidden = false;
            let best_a = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i as u32);
            let (next, r, outcome) = lunar_lander_step(st, LanderAction::from_u32(best_a));
            st = next;
            ep_ret += r;
            match outcome {
                LanderOutcome::Flying => {}
                LanderOutcome::Landed => {
                    landings += 1;
                    break;
                }
                LanderOutcome::Crashed | LanderOutcome::TimedOut => break,
            }
        }
        total_ret += ep_ret;
    }
    eprintln!(
        "CPU greedy eval: {landings}/50 safe landings, mean return = {:.1}",
        total_ret / 50.0
    );
    assert!(
        landings >= 35,
        "expected >= 35/50 safe landings on CPU HostPolicy, got {landings}/50"
    );
}
