//! GPU PPO benchmark on CartPole: time to reach a score, then steady-state throughput.
//! Defaults match PufferLib 5.0 for like-for-like comparisons.
//!
//! `cargo run --release -p operant --example bench -- <agents> <minibatch_rows> <total_timesteps> <trials> [verbose] [bf16] [async_rollout]`
use operant::env::CartPole;
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{CudaContext, map_cuda_err};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = |i: usize, d: u64| {
        std::env::args()
            .nth(i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let (agents, mb, total, trials) = (
        arg(1, 4096) as usize,
        arg(2, 16384) as usize,
        arg(3, 15_000_000),
        arg(4, 3),
    );
    let verbose = arg(5, 0) != 0;
    let precision = if arg(6, 0) != 0 {
        Precision::Bf16
    } else {
        Precision::Fp32
    };
    let execution = if arg(7, 0) != 0 {
        Execution::Async
    } else {
        Execution::Sync
    };
    let ctx = CudaContext::new(0).map_err(map_cuda_err)?;
    let stream = ctx.new_stream().map_err(map_cuda_err)?;
    for trial in 0..trials {
        let cfg = PpoConfig {
            agents,
            minibatch_size: mb,
            total_timesteps: total,
            seed: 73 + trial,
            precision,
            execution,
            ..PpoConfig::default()
        };
        let setup = Instant::now();
        let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1)?;
        let mut ppo = Ppo::new(&stream, cfg, env)?;
        let setup_s = setup.elapsed().as_secs_f64();
        let spi = ppo.steps_per_iteration();
        let max_iters = total / spi;
        let t0 = Instant::now();
        let (mut iters, mut reached, mut last) = (0_u64, false, None);
        while iters < max_iters {
            ppo.iterate()?;
            iters += 1;
            let st = ppo.read_stats()?;
            if let Some(ep) = st.episodes {
                last = Some(ep.mean_len);
            }
            if verbose && (iters <= 5 || iters % 10 == 0) {
                let len = st.episodes.map_or(f32::NAN, |ep| ep.mean_len);
                println!(
                    "  it {iters:4} ep_len {len:6.1} pi {:+.4} vf {:.3} ent {:.3} kl {:.4}",
                    st.policy_loss, st.value_loss, st.entropy, st.approx_kl
                );
            }
            if last.is_some_and(|l| l >= 195.0) {
                reached = true;
                break;
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let n = 100_u64;
        let t1 = Instant::now();
        for _ in 0..n {
            ppo.iterate()?;
        }
        let sps = (n * spi) as f64 / t1.elapsed().as_secs_f64();
        let final_len = last.unwrap_or(f32::NAN);
        println!(
            "{{\"trial\":{trial},\"agents\":{agents},\"minibatch\":{mb},\"reached\":{reached},\"steps_to_score\":{},\"seconds_to_score\":{secs:.3},\"final_ep_len\":{final_len:.1},\"steady_sps\":{sps:.0},\"setup_seconds\":{setup_s:.2}}}",
            iters * spi
        );
    }
    Ok(())
}
