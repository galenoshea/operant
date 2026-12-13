#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use operant::env::EnvHarness;
use operant::prelude::*;
use operant_envs::pendulum::{PENDULUM_STEPS, Pendulum, PendulumState};

#[test]
fn pendulum_gpu_step_matches_seeded_cpu_reference() {
    if !cuda::gpu_available("pendulum_gpu_step_matches_seeded_cpu_reference") {
        return;
    }
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let seed = 73;
    let env = Pendulum::new(&stream, 16, seed).unwrap();
    let mut harness = EnvHarness::new(stream, env).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let initial: Vec<_> = (0..16).map(|_| PendulumState::sample(&mut rng)).collect();
    let actions: Vec<_> = (0..16).map(|i| i as f32 / 8.0 - 1.0).collect();
    let step = harness.step(&actions).unwrap();
    for (slot, (&start, &action)) in initial.iter().zip(&actions).enumerate() {
        let (next, reward) = start.step(action);
        assert!((reward - step.rewards[slot]).abs() < 2e-6);
        for (actual, expected) in step.obs_row(slot).iter().zip(next.observation()) {
            assert!((actual - expected).abs() < 2e-6);
        }
    }
    let mut states = initial;
    let mut step = step;
    for tick in 1..=PENDULUM_STEPS {
        if tick != 1 {
            step = harness.step(&actions).unwrap();
        }
        for (slot, (state, &action)) in states.iter_mut().zip(&actions).enumerate() {
            *state = state.step(action).0;
            assert_eq!(step.truncated[slot] != 0.0, tick == PENDULUM_STEPS);
            if tick == PENDULUM_STEPS {
                let row = &step.final_obs.as_ref().unwrap()[slot * 16..][..16];
                for (actual, expected) in row.iter().zip(state.observation()) {
                    assert!(
                        (actual - expected).abs() < 3e-4,
                        "slot {slot}: {actual} vs {expected}"
                    );
                }
                assert!(row[3..].iter().all(|&value| value == 0.0));
                assert_eq!(step.obs_row(slot)[2], 0.0);
            }
        }
    }
}

#[test]
fn continuous_async_bf16_exports_and_warm_starts() {
    if !cuda::gpu_available("continuous_async_bf16_exports_and_warm_starts") {
        return;
    }
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 256,
        horizon: 16,
        execution: Execution::Async,
        precision: Precision::Bf16,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let env = Pendulum::new(&stream, cfg.agents, cfg.seed).unwrap();
    let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(32)).unwrap();
    let initial = ppo.policy_weights(0).unwrap();
    for _ in 0..14 {
        ppo.iterate().unwrap();
    }
    let stats = ppo.read_stats().unwrap();
    assert!(stats.policy_loss.is_finite() && stats.value_loss.is_finite());
    assert!(stats.action_dist.is_empty());
    let trained = ppo.policy_weights(0).unwrap();
    assert_ne!(initial, trained);
    assert_eq!(trained.continuous_dims, 1);
    let mut policy = HostPolicy::new(trained.clone());
    let mut action = [0.0];
    let value = policy
        .act_continuous_into(&[1.0, 0.0, 0.0], &mut action)
        .unwrap();
    assert!(value.is_finite() && (-1.0..=1.0).contains(&action[0]));
    let env = Pendulum::new(&stream, cfg.agents, cfg.seed).unwrap();
    let resumed = Ppo::with_policy(
        &stream,
        cfg,
        env,
        Mlp::with_hidden(32).with_initial_weights(vec![trained.clone()]),
    )
    .unwrap();
    assert_eq!(resumed.policy_weights(0).unwrap(), trained);
}
