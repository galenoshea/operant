//! Fixed-budget, multi-seed learning curves. See docs/BENCHMARKS.md for the protocol.
use std::time::Instant;

use operant::prelude::*;
use operant_envs::cooperative_switches::{CooperativeSwitches, evaluate_switches};
use operant_envs::pendulum::{PENDULUM_STEPS, Pendulum, PendulumState};
use operant_envs::{CARTPOLE_MAX_STEPS, CartPole, cartpole_step};
use serde_json::json;

const TRAIN_SEEDS: [u64; 5] = [73, 173, 273, 373, 473];
const VALIDATION: u64 = 10_000;
const TEST: u64 = 20_000;
const EPISODES: usize = 16;

fn cartpole(weights: PolicyWeights, seed: u64) -> Result<f32> {
    let mut policy = HostPolicy::new(weights);
    let mut total = 0;
    for i in 0..EPISODES {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed + i as u64);
        let mut obs = core::array::from_fn(|_| rng.uniform_f32(-0.04, 0.04));
        for step in 0..CARTPOLE_MAX_STEPS {
            let action = policy.try_act_greedy(&obs, step == 0)?;
            let (next, failed) = cartpole_step(obs, action);
            total += 1;
            if failed {
                break;
            }
            obs = next;
        }
    }
    Ok(total as f32 / EPISODES as f32)
}

fn pendulum(weights: PolicyWeights, seed: u64) -> Result<f32> {
    let mut policy = HostPolicy::new(weights);
    let mut total = 0.0;
    for i in 0..EPISODES {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed + i as u64);
        let mut state = PendulumState::sample(&mut rng);
        for _ in 0..PENDULUM_STEPS {
            let mut action = [0.0];
            policy.act_continuous_into(&state.observation(), &mut action)?;
            let (next, reward) = state.step(action[0]);
            total += reward;
            state = next;
        }
    }
    Ok(total / EPISODES as f32)
}

fn measure<E: Env, M: Policy>(
    name: &str,
    start: Instant,
    mut ppo: Ppo<E, M>,
    target: f32,
    score: impl Fn(PolicyWeights, u64) -> Result<f32>,
) -> Result<()> {
    ppo.synchronize()?;
    let setup = start.elapsed().as_secs_f64();
    let cfg = ppo.config();
    let budget = RunnerConfig::from(&cfg).total_iters;
    let mut curve = Vec::new();
    let mut first = None;
    let mut train_secs = 0.0;
    let mut eval_secs = 0.0;
    for iter in 1..=budget {
        let train = Instant::now();
        ppo.enqueue_iterate()?;
        let evaluate = iter.is_multiple_of(8) || iter == budget;
        if evaluate {
            ppo.synchronize()?;
        }
        train_secs += train.elapsed().as_secs_f64();
        if evaluate {
            let eval = Instant::now();
            let value = score(ppo.policy_weights(0)?, VALIDATION)?;
            if !value.is_finite() {
                return Err(Error::Config(format!(
                    "non-finite {name} score at iteration {iter}"
                )));
            }
            eval_secs += eval.elapsed().as_secs_f64();
            let steps = iter as u64 * ppo.steps_per_iteration();
            let wall_secs = start.elapsed().as_secs_f64();
            curve.push(json!([steps, value, train_secs, wall_secs]));
            if value >= target && first.is_none() {
                first =
                    Some(json!({"steps": steps, "train_secs": train_secs, "wall_secs": wall_secs}));
            }
        }
    }
    // No checkpoint selection on the test seeds. Every run uses its full budget.
    let final_score = score(ppo.policy_weights(0)?, TEST)?;
    if !final_score.is_finite() {
        return Err(Error::Config(format!("non-finite {name} final score")));
    }
    println!(
        "{}",
        json!({
            "task":name, "seed":cfg.seed, "target":target, "first":first, "final_score":final_score,
            "agents":cfg.agents, "horizon":cfg.horizon, "budget":cfg.total_timesteps,
            "setup_secs":setup, "train_secs":train_secs, "validation_secs":eval_secs, "curve":curve,
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !args.iter().any(|a| a == "--bench") {
        return Ok(());
    }
    let filter = args.iter().find(|a| !a.starts_with('-'));
    let tasks = ["cartpole", "pendulum", "switches-local", "switches-central"];
    if filter.is_some_and(|s| !tasks.contains(&s.as_str())) {
        return Err(Error::Config(format!("expected a task in {tasks:?}")));
    }
    enable_jit_cache()?;
    let device = CudaContext::new(0)?;
    let stream = device.new_stream()?;
    eprintln!("Learning benchmark on {}", device.name()?);
    for seed in TRAIN_SEEDS {
        for task in tasks {
            if filter.is_some_and(|name| task != name) {
                continue;
            }
            let cfg = PpoConfig {
                seed,
                precision: Precision::Bf16,
                ..PpoConfig::default()
            };
            let start = Instant::now();
            match task {
                "cartpole" => {
                    let cfg = PpoConfig {
                        total_timesteps: 4096 * 32 * 112,
                        ..cfg
                    };
                    let env = CartPole::new(&stream, cfg.agents, seed + 1)?;
                    measure(task, start, Ppo::new(&stream, cfg, env)?, 195.0, cartpole)?;
                }
                "pendulum" => {
                    let cfg = PpoConfig {
                        agents: 1024,
                        total_timesteps: 8_388_608,
                        update_epochs: 4,
                        lr: 0.003,
                        ent_coef: 0.002,
                        vf_coef: 0.5,
                        ..cfg
                    }
                    .with_minibatch_agents(256);
                    let env = Pendulum::new(&stream, cfg.agents, seed + 1)?;
                    measure(
                        task,
                        start,
                        Ppo::with_policy(&stream, cfg, env, Mlp::default())?,
                        -25.0,
                        pendulum,
                    )?;
                }
                _ => {
                    let cfg = PpoConfig {
                        agents: 1024,
                        horizon: 16,
                        lr: 0.02,
                        ent_coef: 0.001,
                        total_timesteps: 1024 * 16 * 80,
                        ..cfg
                    }
                    .with_minibatch_agents(1024);
                    let env = CooperativeSwitches::new(
                        &stream,
                        cfg.agents / 2,
                        task == "switches-central",
                    )?;
                    measure(
                        task,
                        start,
                        Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(32))?,
                        1.0,
                        |weights, _| Ok(evaluate_switches(weights).0),
                    )?;
                }
            }
        }
    }
    Ok(())
}
