//! The host-side policy + CartPole used for watching trained agents must reproduce the GPU rollout exactly.
#[path = "support/cuda.rs"]
mod cuda;

use operant::CudaContext;
use operant::policy::HostPolicy;
use operant::ppo::{Ppo, PpoConfig};
use operant_envs::{CartPole, cartpole_step};

const T: usize = 32;
const H: usize = 32;

#[test]
fn host_policy_and_physics_match_gpu_rollout() {
    if !cuda::gpu_available("host_policy_and_physics_match_gpu_rollout") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let cfg = PpoConfig::default();
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).expect("env");
    let mut ppo = Ppo::new(&stream, cfg, env).expect("ppo");
    // Train a little so weights are non-trivial, then capture the weights the next rollout will use.
    for _ in 0..3 {
        ppo.iterate().expect("iterate");
    }
    let weights = ppo.policy_weights(0).expect("weights");
    ppo.iterate().expect("iterate");
    let [obs, aux, st1, st2] = ppo.debug_rollout().expect("rollout buffers");

    let (mut checked_steps, mut checked_physics) = (0, 0);
    let mut logits = [0.0_f32; 2];
    for agent in 0..64 {
        let mut policy = HostPolicy::new(weights.clone());
        policy.set_hidden(
            &st1[agent * H..(agent + 1) * H],
            &st2[agent * H..(agent + 1) * H],
        );
        for t in 0..T {
            let row_idx = (agent / 4) * 128 + t * 4 + (agent % 4);
            let o = &obs[row_idx * 16..][..4];
            let a = &aux[row_idx * 8..][..8];
            let val = policy.forward_into(o, &mut logits, a[4].max(a[5]) > 0.5);
            // GPU fp32 matmuls use Ampere TF32 Tensor Cores (10-bit mantissa, f32 accumulate),
            // which drifts up to ~5e-3 over 32 recurrent steps relative to host IEEE f32.
            let close = |x: f32, y: f32| (x - y).abs() <= 1e-2 * (1.0 + y.abs());
            let [l0, l1] = logits;
            let m = l0.max(l1);
            let logz = m + ((l0 - m).exp() + (l1 - m).exp()).ln();
            let host_lp = if a[0] > 0.5 { l1 } else { l0 } - logz;
            assert!(
                close(host_lp, a[1]) && close(val, a[2]),
                "agent {agent} t {t}: host logits={logits:?} val={val} (logp {host_lp}) vs gpu logp {} value {}",
                a[1],
                a[2]
            );
            checked_steps += 1;
            // Next observation follows the host physics unless the episode ended (reward 0 marks a done step).
            if t + 1 < T {
                let next_idx = (agent / 4) * 128 + (t + 1) * 4 + (agent % 4);
                if aux[next_idx * 8 + 3] > 0.5 {
                    let (next, _) = cartpole_step([o[0], o[1], o[2], o[3]], a[0] as u32);
                    let n = &obs[next_idx * 16..][..4];
                    for k in 0..4 {
                        assert!(
                            (next[k] - n[k]).abs() <= 1e-4 * (1.0 + n[k].abs()),
                            "physics agent {agent} t {t} k {k}"
                        );
                    }
                    checked_physics += 1;
                }
            }
        }
    }
    assert_eq!(checked_steps, 64 * T);
    assert!(
        checked_physics > 64 * (T / 2),
        "too few physics checks: {checked_physics}"
    );
}
