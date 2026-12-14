//! End-to-end verification of both `bf16` and `f32` CUDA PPO paths (sync solve, exported host policy,
//! async overlap, and `CH = 64` minibatch tiling).
#[path = "support/cuda.rs"]
mod cuda;

use operant::CudaContext;
use operant::policy::HostPolicy;
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant_envs::{CartPole, cartpole_step};

fn assert_sync_solves_cartpole(precision: Precision) {
    if !cuda::gpu_available("assert_sync_solves_cartpole") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = PpoConfig {
        agents: 4096,
        minibatch_size: 16384,
        total_timesteps: 15_000_000,
        seed: 73,
        precision,
        execution: Execution::Sync,
        ..PpoConfig::default()
    };
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    let mut reached = false;
    for _ in 0..80 {
        ppo.iterate().expect("iterate");
        let st = ppo.read_stats().expect("stats");
        assert!(st.policy_loss.is_finite(), "non-finite policy_loss");
        assert!(st.value_loss.is_finite(), "non-finite value_loss");
        assert!(st.entropy.is_finite(), "non-finite entropy");
        assert!(st.approx_kl.is_finite(), "non-finite approx_kl");
        if st.episodes.is_some_and(|ep| ep.mean_len >= 195.0) {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "{precision:?} sync PPO did not solve CartPole within 80 iterations"
    );

    // Unpacked `w_all` weights must drive the host policy to solve CartPole greedily.
    let weights = ppo.policy_weights(0).expect("policy_weights");
    let mut policy = HostPolicy::new(weights);
    let mut state = [0.01_f32, -0.01, 0.02, -0.02];
    let mut logits = [0.0_f32; 2];
    let mut steps = 0_u32;
    for _ in 0..200 {
        let val = policy.forward_into(&state, &mut logits, false);
        assert!(val.is_finite());
        let action = u32::from(logits[1] > logits[0]);
        let (next, term) = cartpole_step(state, action);
        steps += 1;
        if term {
            break;
        }
        state = next;
    }
    assert!(
        steps >= 150,
        "exported {precision:?} policy weights only survived {steps} steps on host CartPole"
    );
}

fn assert_async_small_mb(precision: Precision) {
    if !cuda::gpu_available("assert_async_small_mb") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    // `minibatch_size = 8192` -> `mb = 256`, `nb = 64` -> exercises the `CH = 64` tiling branch in async mode.
    let cfg = PpoConfig {
        agents: 1024,
        minibatch_size: 8192,
        total_timesteps: 5_000_000,
        seed: 101,
        precision,
        execution: Execution::Async,
        ..PpoConfig::default()
    };
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");

    for _ in 0..5 {
        ppo.enqueue_iterate().expect("enqueue");
    }
    ppo.synchronize().expect("sync");
    let st = ppo.read_stats().expect("stats");
    assert!(st.policy_loss.is_finite() && st.value_loss.is_finite());
    let ep = st
        .episodes
        .expect("expected completed episodes after 5 iterations");
    assert!(
        ep.mean_len > 5.0 && ep.mean_len.is_finite(),
        "unexpected ep_len: {}",
        ep.mean_len
    );
}

#[test]
fn bf16_sync_solves_cartpole_and_exports_valid_weights() {
    assert_sync_solves_cartpole(Precision::Bf16);
}

#[test]
fn fp32_sync_solves_cartpole_and_exports_valid_weights() {
    assert_sync_solves_cartpole(Precision::Fp32);
}

#[test]
fn bf16_async_and_small_minibatch_tiling_work() {
    assert_async_small_mb(Precision::Bf16);
}

#[test]
fn fp32_async_and_small_minibatch_tiling_work() {
    assert_async_small_mb(Precision::Fp32);
}

#[test]
fn cartpole_timeout_values_use_the_live_recurrent_history() {
    if !cuda::gpu_available("cartpole_timeout_values_use_the_live_recurrent_history") {
        return;
    }
    use operant::env::EnvHarness;
    use operant::prelude::{HostPolicy, MinGru};

    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 256,
        horizon: 16,
        lr: 0.0,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let start = [0.65, 0.2, 0.12, 0.6];
    let mut state = vec![0.0; cfg.agents * 16];
    for (i, slot) in state.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        slot[..4].copy_from_slice(&start);
        // One isolated timeout in each of two different blocks, a step apart.
        slot[4] = match i {
            0 => 199.0,
            17 => 198.0,
            _ => 0.0,
        };
    }
    let env = CartPole::from_state(&stream, &state).unwrap();
    let mut ppo = Ppo::with_policy(&stream, cfg, env, MinGru::default()).unwrap();
    let weights = ppo.policy_weights(0).unwrap();
    ppo.iterate().unwrap();
    let [_, aux, _, _] = ppo.debug_rollout().unwrap();
    let action = aux[0];
    assert_eq!(aux[4 * 8 + 5], 1.0);
    let env = CartPole::from_state(&stream, &state).unwrap();
    let mut harness = EnvHarness::new(stream, env).unwrap();
    let transition = harness.step(&vec![action; cfg.agents]).unwrap();
    let final_obs = &transition.final_obs.as_ref().unwrap()[..4];
    let (cpu_final, failed) = cartpole_step(start, action as u32);
    assert!(!failed);
    for (actual, expected) in final_obs.iter().zip(cpu_final) {
        assert!((actual - expected).abs() < 2e-6);
    }
    assert!((transition.obs_row(0)[0] - final_obs[0]).abs() > 0.5);

    let mut policy = HostPolicy::new(weights);
    policy.forward_into(&state[..4], &mut [], true);
    let expected = policy.forward_into(final_obs, &mut [], false);
    let value_with_reset_history = policy.forward_into(final_obs, &mut [], true);
    assert!((expected - value_with_reset_history).abs() > 1e-4);
    assert!(
        (aux[6] - expected).abs() < 5e-4,
        "GPU {}, CPU {expected}",
        aux[6]
    );
    let next = policy.forward_into(transition.obs_row(0), &mut [], true);
    assert!((aux[4 * 8 + 2] - next).abs() < 5e-4);

    // Slot 17 is lane 1 of group 4 in the block-time-major rollout.
    let row = |t: usize| &aux[((4 * cfg.horizon + t) * 4 + 1) * 8..][..8];
    let mut obs = start;
    for t in 0..2 {
        let value = policy.forward_into(&obs, &mut [], t == 0);
        assert!((row(t)[2] - value).abs() < 5e-4);
        let (successor, failed) = cartpole_step(obs, row(t)[0] as u32);
        assert!(!failed);
        obs = successor;
    }
    assert_eq!(row(1)[5], 0.0);
    assert_eq!(row(2)[5], 1.0);
    let expected = policy.forward_into(&obs, &mut [], false);
    assert!((row(1)[6] - expected).abs() < 5e-4);
}
