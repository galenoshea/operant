//! Headless CPU evaluation of CartPole checkpoints and two-policy Cooperative Switches bundles.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::Path;

use operant::policy::{HostPolicy, PolicySet, PolicyWeights};
use operant::rng::Xoshiro256PlusPlus;
use operant::{Error, Result};
use operant_envs::cooperative_switches::switch_world;
use operant_envs::{CARTPOLE_MAX_STEPS, cartpole_step};
use operant_monitor::evaluation::{
    ActionSelection, EpisodeConfig, EpisodeEnd, EpisodeResult, EvaluationConfig, EvaluationReport,
    FrameSink, GroupScore, PolicySnapshot, ReplaySink, evaluate,
};

const USAGE: &str = "evaluate <checkpoint> <seed>... [--switches LEFT RIGHT] [--sample SEED] [--max-steps N] [--replay PATH]";

fn integer(arg: Option<String>) -> Result<u64> {
    arg.as_deref()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| Error::Config(USAGE.into()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Frame {
    step: usize,
    observation: [f32; 4],
    actions: [u32; 2],
    reward: f32,
}

fn cartpole_episode(
    actor: &mut HostPolicy,
    episode: EpisodeConfig,
    mut replay: Option<&mut FrameSink<'_, Frame>>,
) -> Result<EpisodeResult> {
    let mut simulator = Xoshiro256PlusPlus::seed_from_u64(episode.seed);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(episode.action_seed);
    let mut state = core::array::from_fn(|_| simulator.uniform_f32(-0.04, 0.04));
    let limit = episode.max_steps.get().min(CARTPOLE_MAX_STEPS as usize);
    let mut result = EpisodeResult {
        return_sum: 0.0,
        steps: 0,
        end: EpisodeEnd::StepLimit,
        groups: Vec::new(),
        won: None,
    };
    for step in 1..=limit {
        let action = episode
            .actions
            .categorical(actor, &state, step == 1, None, &mut rng)?;
        let (next, terminated) = cartpole_step(state, action);
        let timeout = step == CARTPOLE_MAX_STEPS as usize;
        // Match the bundled GPU CartPole, which gives zero reward on the last step.
        let reward = if terminated || timeout { 0.0 } else { 1.0 };
        result.return_sum += reward;
        result.steps = step;
        if let Some(sink) = &mut replay {
            sink(Frame {
                step,
                observation: next,
                actions: [action, 0],
                reward,
            })?;
        }
        if terminated || timeout {
            result.end = if terminated {
                EpisodeEnd::Terminated
            } else {
                EpisodeEnd::Truncated
            };
            break;
        }
        state = next;
    }
    Ok(result)
}

fn switches_episode(
    actors: &mut [HostPolicy],
    episode: EpisodeConfig,
    replay: Option<&mut FrameSink<'_, Frame>>,
) -> Result<EpisodeResult> {
    let mut simulator = Xoshiro256PlusPlus::seed_from_u64(episode.seed);
    let (cues, payoff) = switch_world((simulator.next_u64() & 7) as usize);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(episode.action_seed);
    let mut actions = [0; 2];
    for ((actor, &cue), action) in actors.iter_mut().zip(&cues).zip(&mut actions) {
        *action = episode
            .actions
            .categorical(actor, &[cue, 1.0], true, None, &mut rng)?;
    }
    let won = actions == cues.map(|cue| u32::from(cue > 0.0));
    let reward = if won { payoff } else { 0.0 };
    if let Some(sink) = replay {
        sink(Frame {
            step: 1,
            observation: [cues[0], cues[1], payoff, 1.0],
            actions,
            reward,
        })?;
    }
    Ok(EpisodeResult {
        return_sum: reward,
        steps: 1,
        end: EpisodeEnd::Terminated,
        groups: vec![GroupScore {
            name: "team".into(),
            score: reward,
        }],
        won: Some(won),
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(|| Error::Config(USAGE.into()))?;
    if path == "--help" || path == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut config = EvaluationConfig {
        seeds: Vec::new(),
        max_steps: NonZeroUsize::new(CARTPOLE_MAX_STEPS as usize).unwrap_or(NonZeroUsize::MIN),
        actions: ActionSelection::Greedy,
    };
    let mut labels = Vec::new();
    let mut replay_path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--switches" => {
                labels = (0..2)
                    .map(|_| args.next().ok_or_else(|| Error::Config(USAGE.into())))
                    .collect::<Result<_>>()?;
            }
            "--sample" => {
                config.actions = ActionSelection::Stochastic {
                    seed: integer(args.next())?,
                }
            }
            "--max-steps" => {
                config.max_steps = usize::try_from(integer(args.next())?)
                    .ok()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| {
                        Error::Config("--max-steps requires a positive step count".into())
                    })?;
            }
            "--replay" => {
                replay_path = Some(args.next().ok_or_else(|| Error::Config(USAGE.into()))?)
            }
            _ => config.seeds.push(integer(Some(arg))?),
        }
    }
    let switches = !labels.is_empty();
    let path = Path::new(&path);
    let weights = if switches {
        let labels: Vec<_> = labels.iter().map(String::as_str).collect();
        PolicySet::load_labeled(path, &labels, &[])?.0
    } else {
        labels.push("policy".into());
        vec![PolicyWeights::load(path)?]
    };
    let snapshot = PolicySnapshot {
        iteration: 0,
        labels: labels.into(),
        weights: weights.into(),
    };
    let mut replay = replay_path
        .map(File::create)
        .transpose()?
        .map(BufWriter::new);
    if let Some(writer) = &mut replay {
        writeln!(
            writer,
            "operant-replay-v1 {}",
            if switches { "switches" } else { "cartpole" }
        )?;
    }
    let config_replays = replay.is_some();
    let mut write_frame = |seed, frame: Frame| -> Result<()> {
        if let Some(writer) = &mut replay {
            let [x, y, z, w] = frame.observation;
            let [left, right] = frame.actions;
            writeln!(
                writer,
                "{seed}\t{}\t{x}\t{y}\t{z}\t{w}\t{left}\t{right}\t{}",
                frame.step, frame.reward
            )?;
        }
        Ok(())
    };
    let report = score_checkpoint(
        &snapshot,
        &config,
        switches,
        config_replays.then_some(&mut write_frame),
    )?;
    if let Some(replay) = &mut replay {
        replay.flush()?;
    }
    print_report(&report);
    Ok(())
}

fn score_checkpoint(
    snapshot: &PolicySnapshot,
    config: &EvaluationConfig,
    switches: bool,
    replay: Option<&mut ReplaySink<'_, Frame>>,
) -> Result<EvaluationReport> {
    let mut actors: Vec<_> = snapshot
        .weights
        .iter()
        .cloned()
        .map(HostPolicy::new)
        .collect();
    evaluate(
        snapshot,
        config,
        |_, episode, sink| {
            if switches {
                switches_episode(&mut actors, episode, sink)
            } else {
                cartpole_episode(&mut actors[0], episode, sink)
            }
        },
        replay,
    )
}

fn print_report(report: &EvaluationReport) {
    for (seed, result) in &report.episodes {
        println!(
            "seed {seed} return {:.3} steps {} {:?}",
            result.return_sum, result.steps, result.end
        );
    }
    if let Some(value) = report.mean_return() {
        println!("Mean return {value:.3}");
    }
    if let Some(rate) = report.win_rate() {
        println!("Win rate {:.1}%", 100.0 * rate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_scores_and_replay_reproduce_with_separate_action_seeds() {
        let weights = PolicyWeights::new(vec![0.0; 512], vec![0.0; 8192], vec![0.0; 512]).unwrap();
        let config = EvaluationConfig {
            seeds: vec![101, 201],
            max_steps: NonZeroUsize::new(10).unwrap(),
            actions: ActionSelection::Stochastic { seed: 17 },
        };
        let snapshot = PolicySnapshot {
            iteration: 5,
            labels: vec!["LEFT".into(), "RIGHT".into()].into(),
            weights: vec![weights.clone(), weights].into(),
        };
        for switches in [false, true] {
            let mut frames = Vec::new();
            let mut replay = |seed, frame| {
                frames.push((seed, frame));
                Ok(())
            };
            let first = score_checkpoint(&snapshot, &config, switches, Some(&mut replay)).unwrap();
            let no_replay = score_checkpoint(&snapshot, &config, switches, None).unwrap();
            let mut repeated = Vec::new();
            let mut replay = |seed, frame| {
                repeated.push((seed, frame));
                Ok(())
            };
            let scored = score_checkpoint(&snapshot, &config, switches, Some(&mut replay)).unwrap();
            assert_eq!(first, no_replay);
            assert_eq!(first, scored);
            assert_eq!(frames, repeated);
            assert!(!frames.is_empty());
        }
    }
}
