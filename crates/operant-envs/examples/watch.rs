//! Watch a trained CartPole policy in the terminal.
//!
//! `cargo run --release -p operant-envs --no-default-features --example watch -- [checkpoint] [--seed N]`
//!
//! Loads the policy saved by `cargo train` (default `checkpoints/cartpole.policy`) and runs it greedily at 50 Hz on one
//! CartPole with exactly the dynamics the GPU trained on. `q` / `Esc` / `Ctrl-C` quits.

use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::time::Duration;

use operant::policy::{HostPolicy, PolicyWeights};
use operant::rng::Xoshiro256PlusPlus;
use operant_envs::{CARTPOLE_MAX_STEPS, cartpole_step};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyModifiers};
use ratatui::style::Color;
use ratatui::widgets::canvas::{Canvas, Line, Rectangle};
use ratatui::widgets::{Block, BorderType};

const USAGE: &str = "Usage: watch [checkpoint] [--seed N] | watch --replay PATH";

fn replay_state(line: &str) -> io::Result<(u32, [f32; 4])> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid CartPole replay frame");
    let mut fields = line.split('\t').skip(1);
    let tick = fields
        .next()
        .and_then(|field| field.parse().ok())
        .ok_or_else(invalid)?;
    let mut state = [0.0; 4];
    for value in &mut state {
        *value = fields
            .next()
            .and_then(|field| field.parse::<f32>().ok())
            .filter(|value| value.is_finite())
            .ok_or_else(invalid)?;
    }
    Ok((tick, state))
}

fn main() -> Result<(), Box<dyn Error>> {
    let (mut checkpoint, mut seed) = (PathBuf::from("checkpoints/cartpole.policy"), 777_u64);
    let mut args = std::env::args().skip(1);
    let mut replay_path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => seed = args.next().ok_or(USAGE)?.parse()?,
            "--replay" => replay_path = Some(args.next().ok_or(USAGE)?),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            path if !path.starts_with('-') => checkpoint = PathBuf::from(path),
            _ => return Err(USAGE.into()),
        }
    }
    let mut replay = if let Some(path) = replay_path {
        let mut lines = BufReader::new(File::open(path)?).lines();
        if lines.next().transpose()?.as_deref() != Some("operant-replay-v1 cartpole") {
            return Err("expected a CartPole replay from the evaluate example".into());
        }
        Some(lines)
    } else {
        None
    };
    let mut policy = if replay.is_none() {
        let weights = PolicyWeights::load(&checkpoint).map_err(|e| {
            format!(
                "{e}\nTrain one first with `cargo train` (it saves to checkpoints/cartpole.policy)."
            )
        })?;
        Some(HostPolicy::new(weights))
    } else {
        None
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut reset = || core::array::from_fn(|_| rng.uniform_f32(-0.04, 0.04));
    // The GPU policy resets its recurrent state whenever the episode ends (terminal or time limit).
    let (mut state, mut tick, mut episode, mut reset_h) = (reset(), 0, 1, false);

    let mut replay_started = false;
    let mut terminal = ratatui::try_init()?;
    let result = loop {
        if let Some(lines) = &mut replay {
            match lines
                .next()
                .map(|line| line.and_then(|line| replay_state(&line)))
            {
                Some(Ok((step, observation))) => {
                    if step == 1 && replay_started {
                        episode += 1;
                    }
                    replay_started = true;
                    tick = step;
                    state = observation;
                }
                Some(Err(err)) => break Err(err),
                None => break Ok(()),
            }
        }
        let title =
            format!(" CartPole · episode {episode} · step {tick}/{CARTPOLE_MAX_STEPS} · q quit ");
        let (x, theta) = (f64::from(state[0]), f64::from(state[2]));
        if let Err(e) = terminal.draw(|f| {
            let canvas = Canvas::default()
                .block(
                    Block::bordered()
                        .border_type(BorderType::Rounded)
                        .title(title),
                )
                .x_bounds([-2.6, 2.6])
                .y_bounds([-0.4, 1.4])
                .paint(|ctx| {
                    ctx.draw(&Line::new(-2.4, 0.0, 2.4, 0.0, Color::DarkGray));
                    ctx.draw(&Rectangle::new(x - 0.25, 0.0, 0.5, 0.25, Color::Cyan));
                    let (top_x, top_y) = (x + theta.sin(), 0.25 + theta.cos());
                    ctx.draw(&Line::new(x, 0.25, top_x, top_y, Color::LightRed));
                });
            f.render_widget(canvas, f.area());
        }) {
            break Err(e);
        }
        match event::poll(Duration::from_millis(20))
            .and_then(|ready| ready.then(event::read).transpose())
        {
            Ok(Some(Event::Key(k)))
                if matches!(k.code, KeyCode::Char('q') | KeyCode::Esc)
                    || (k.code == KeyCode::Char('c')
                        && k.modifiers.contains(KeyModifiers::CONTROL)) =>
            {
                break Ok(());
            }
            Err(e) => break Err(e),
            _ => {}
        }
        let Some(policy) = &mut policy else {
            continue;
        };
        let action = match policy.try_act_greedy(&state, reset_h) {
            Ok(action) => action,
            Err(error) => break Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, error)),
        };
        let (next, terminated) = cartpole_step(state, action);
        tick += 1;
        let done = terminated || tick >= CARTPOLE_MAX_STEPS;
        reset_h = done;
        state = if done {
            (tick, episode) = (0, episode + 1);
            reset()
        } else {
            next
        };
    };
    ratatui::restore();
    Ok(result?)
}
