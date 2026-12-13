//! Live training dashboard (`operant_monitor::Session`) for GPU PPO on CartPole.
//!
//! `cargo train [agents] [total_timesteps] [seed] [--log-root PARENT | --log-dir DIR] [--save PATH] [--no-tui]`
//!
//! The trained policy is saved to `checkpoints/cartpole.policy` (or `--save PATH`) whenever training ends,
//! including when stopped early (`q` / `Esc` / `Ctrl-C`).

use std::path::PathBuf;
use std::time::Duration;

use operant::prelude::*;
use operant_envs::CartPole;
use operant_monitor::{RunMetadata, Session};

const DEFAULT_STEPS: u64 = 2_883_584;
const SOLVED_SCORE: f32 = 195.0;
const SOLVED_SAMPLES: u32 = 5;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let usage = "Usage: cargo train [agents] [total_timesteps] [seed] [--log-root PARENT | --log-dir DIR] [--save PATH] [--no-tui]";
    let mut cfg = PpoConfig {
        agents: 2048,
        ent_coef: 0.003,
        total_timesteps: DEFAULT_STEPS,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);

    let mut args = std::env::args().skip(1);
    let mut positional = 0;
    let mut log_dir: Option<PathBuf> = None;
    let mut log_root: Option<PathBuf> = None;
    let mut save_path = PathBuf::from("checkpoints/cartpole.policy");
    let mut use_tui = true;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "{usage}\nDefault: stop after {SOLVED_SAMPLES} samples >= {SOLVED_SCORE} or {DEFAULT_STEPS} steps."
                );
                return Ok(());
            }
            "--save" => save_path = PathBuf::from(args.next().ok_or("--save requires a path")?),
            "--log-root" => {
                log_root = Some(PathBuf::from(
                    args.next().ok_or("--log-root requires a path")?,
                ));
            }
            "--log-dir" | "--log" => {
                log_dir = Some(PathBuf::from(
                    args.next().ok_or("--log-dir requires a path")?,
                ));
            }
            "--no-tui" => use_tui = false,
            _ => {
                match positional {
                    0 => cfg.agents = arg.parse().map_err(|_| "agents must be an integer")?,
                    1 => {
                        cfg.total_timesteps = arg
                            .parse()
                            .map_err(|_| "total_timesteps must be an integer")?;
                    }
                    2 => cfg.seed = arg.parse().map_err(|_| "seed must be an integer")?,
                    _ => return Err(usage.into()),
                }
                positional += 1;
            }
        }
    }
    cfg.validate()?;
    let stop_at_goal = positional < 2;

    let cadence = if stop_at_goal {
        SampleCadence::FixedIters(1)
    } else {
        SampleCadence::Adaptive {
            target: Duration::from_millis(250),
            min_iters: 1,
            max_iters: 20,
        }
    };

    let mut goal_streak = 0u32;
    if log_dir.is_some() && log_root.is_some() {
        return Err("choose either --log-root or --log-dir".into());
    }
    let session = Session::new("Operant · PPO · CartPole")
        .subtitle(format!("{} agents · MinGru-32 · fp32", cfg.agents))
        .compile_message("Compiling CartPole CUDA kernels & capturing training graph...")
        .tui(use_tui)
        .log_dir(log_dir)
        .run_metadata(RunMetadata {
            environment: Some("operant-envs/CartPole".into()),
            ..RunMetadata::default()
        })
        .cadence(cadence)
        .checkpoint(&save_path)
        .policy(MinGru::default())
        .stop_when(move |stats| {
            if stop_at_goal && let Some(ep) = stats.episodes {
                goal_streak = if ep.mean_len >= SOLVED_SCORE {
                    goal_streak + 1
                } else {
                    0
                };
                return goal_streak >= SOLVED_SAMPLES;
            }
            false
        });
    let session = if let Some(root) = log_root {
        session.log_runs_under(root)
    } else {
        session
    };
    let out = session.train(cfg, |ctx| {
        CartPole::new(&ctx.stream, ctx.num_envs, ctx.seed)
    })?;
    if use_tui {
        println!("{}", out.summary_line);
    }
    Ok(())
}
