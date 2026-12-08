//! End-to-end verification of both `bf16` and `f32` CUDA PPO paths (sync solve, exported host policy,
//! async overlap, and `CH = 64` minibatch tiling).
use operant::policy::HostPolicy;
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{CudaContext, is_cuda_available};
use operant_envs::{CartPole, cartpole_step};

fn assert_sync_solves_cartpole(precision: Precision) {
    if !is_cuda_available() {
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
    if !is_cuda_available() {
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
