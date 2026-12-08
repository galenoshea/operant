//! Reproducible GPU throughput and `read_stats()` readback benchmark for Operant.
//!
//! Run with: `cargo bench -p operant-envs --bench throughput`
//! Optional filter substring: `cargo bench -p operant-envs --bench throughput -- cartpole`

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use operant::prelude::*;
use operant_envs::{CartPole, LunarLander};

const WARMUP_ITERS: usize = 16;
const BENCH_ITERS: usize = 500;
const STATS_CALLS: usize = 100;

fn bench_env<E: Env>(
    label: &str,
    stream: &Arc<CudaStream>,
    cfg: PpoConfig,
    env: E,
    stats_every: usize,
) -> Result<()> {
    let mut ppo = Ppo::new(stream, cfg, env)?;
    for _ in 0..WARMUP_ITERS {
        ppo.enqueue_iterate()?;
    }
    ppo.synchronize()?;

    let steps = cfg.steps_per_iteration();
    let t0 = Instant::now();
    for iter in 1..=BENCH_ITERS {
        ppo.enqueue_iterate()?;
        if stats_every != 0 && iter.is_multiple_of(stats_every) {
            black_box(ppo.read_stats()?);
        }
    }
    ppo.synchronize()?;
    let secs = t0.elapsed().as_secs_f64();
    let ms_iter = 1e3 * secs / BENCH_ITERS as f64;
    let msps = (BENCH_ITERS as f64 * steps as f64) / secs / 1e6;
    println!(
        "{label:<44} | {msps:7.2}M SPS | {ms_iter:6.3} ms/iter | {secs:5.2}s ({BENCH_ITERS} iters)"
    );
    Ok(())
}

fn bench_read_stats_latency<E: Env>(
    label: &str,
    stream: &Arc<CudaStream>,
    cfg: PpoConfig,
    env: E,
) -> Result<()> {
    let mut ppo = Ppo::new(stream, cfg, env)?;
    for _ in 0..4 {
        ppo.iterate()?;
    }
    // Warm up read_stats path once.
    black_box(ppo.read_stats()?);
    let t0 = Instant::now();
    for _ in 0..STATS_CALLS {
        black_box(ppo.read_stats()?);
    }
    let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / STATS_CALLS as f64;
    println!("{label:<44} | {us_per_call:7.1} us/call ({STATS_CALLS} calls)");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    // Cargo also invokes custom benchmark targets during `cargo test --all-targets`.
    if !args.iter().any(|arg| arg == "--bench") {
        return Ok(());
    }
    let filter = args
        .into_iter()
        .find(|a| !a.starts_with('-'))
        .map(|s| s.to_ascii_lowercase());
    let want = |name: &str| {
        filter
            .as_ref()
            .is_none_or(|f| name.to_ascii_lowercase().contains(f))
    };

    enable_jit_cache()?;
    let cuda = CudaContext::new(0)?;
    let stream = cuda.new_stream()?;
    println!("Operant throughput benchmark on {}", cuda.name()?);
    println!("{}", "-".repeat(92));

    let agents = 4096usize;
    let base_cfg = |precision: Precision, execution: Execution| PpoConfig {
        agents,
        precision,
        execution,
        total_timesteps: ((BENCH_ITERS + WARMUP_ITERS) as u64) * (agents as u64) * 32,
        ..PpoConfig::default()
    };

    let cases = [
        (
            "cartpole  4096 bf16 sync  (no stats)",
            Precision::Bf16,
            Execution::Sync,
            0,
        ),
        (
            "cartpole  4096 bf16 sync  (stats/10)",
            Precision::Bf16,
            Execution::Sync,
            10,
        ),
        (
            "cartpole  4096 bf16 async (no stats)",
            Precision::Bf16,
            Execution::Async,
            0,
        ),
        (
            "cartpole  4096 bf16 async (stats/10)",
            Precision::Bf16,
            Execution::Async,
            10,
        ),
        (
            "cartpole  4096 fp32 sync  (no stats)",
            Precision::Fp32,
            Execution::Sync,
            0,
        ),
        (
            "cartpole  4096 fp32 async (no stats)",
            Precision::Fp32,
            Execution::Async,
            0,
        ),
    ];
    for (label, prec, exec, every) in cases {
        if want(label) {
            let cfg = base_cfg(prec, exec);
            let env = CartPole::new(&stream, agents, cfg.seed + 1)?;
            bench_env(label, &stream, cfg, env, every)?;
        }
    }

    let ll_cases = [
        (
            "lander    4096 bf16 async (no stats)",
            Precision::Bf16,
            Execution::Async,
            0,
        ),
        (
            "lander    4096 bf16 async (stats/10)",
            Precision::Bf16,
            Execution::Async,
            10,
        ),
    ];
    for (label, prec, exec, every) in ll_cases {
        if want(label) {
            let cfg = base_cfg(prec, exec);
            let env = LunarLander::new(&stream, agents, cfg.seed + 1)?;
            bench_env(label, &stream, cfg, env, every)?;
        }
    }

    if want("read_stats") {
        println!("{}", "-".repeat(92));
        let cfg = base_cfg(Precision::Bf16, Execution::Async);
        let env = CartPole::new(&stream, agents, cfg.seed + 1)?;
        bench_read_stats_latency("read_stats fast-path (4096 agents)", &stream, cfg, env)?;
    }
    Ok(())
}
