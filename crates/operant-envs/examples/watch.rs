//! Watch a trained CartPole policy in the terminal.
//!
//! `cargo run --release -p operant-envs --no-default-features --example watch -- [checkpoint] [--seed N]`
//!
//! Loads the policy saved by `cargo train` (default `checkpoints/cartpole.policy`) and runs it greedily at 50 Hz on one
//! CartPole with exactly the dynamics the GPU trained on. `q` / `Esc` / `Ctrl-C` quits.

use std::error::Error;
use std::path::PathBuf;
use std::time::Duration;

use operant::policy::{HostPolicy, PolicyWeights};
use operant::rng::Xoshiro256PlusPlus;
use operant_envs::{CARTPOLE_MAX_STEPS, cartpole_step};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyModifiers};
use ratatui::style::Color;
use ratatui::widgets::canvas::{Canvas, Line, Rectangle};
use ratatui::widgets::{Block, BorderType};

const USAGE: &str = "Usage: watch [checkpoint] [--seed N]";

fn main() -> Result<(), Box<dyn Error>> {
    let (mut checkpoint, mut seed) = (PathBuf::from("checkpoints/cartpole.policy"), 777_u64);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => seed = args.next().ok_or(USAGE)?.parse()?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            path if !path.starts_with('-') => checkpoint = PathBuf::from(path),
            _ => return Err(USAGE.into()),
        }
    }
    let weights = PolicyWeights::load(&checkpoint).map_err(|e| {
        format!(
            "{e}\nTrain one first with `cargo train` (it saves to checkpoints/cartpole.policy)."
        )
    })?;

    let mut policy = HostPolicy::new(weights);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut reset = || core::array::from_fn(|_| rng.uniform_f32(-0.04, 0.04));
    // The GPU policy resets its recurrent state whenever the episode ends (terminal or time limit).
    let (mut state, mut tick, mut episode, mut reset_h) = (reset(), 0, 1, false);

    let mut terminal = ratatui::try_init()?;
    let result = loop {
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
        let (next, terminated) = cartpole_step(state, policy.act_greedy(&state, reset_h));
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
