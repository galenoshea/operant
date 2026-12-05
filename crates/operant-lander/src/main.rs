//! Bevy 2D viewer (zero CUDA required!) and optional GPU PPO trainer (`--features train`) for Lunar Lander.
//!
//! Usage:
//! - On any Mac / Windows / Linux desktop (no CUDA needed):
//!   `cargo lander` (loads `checkpoints/lunar_lander.policy`, or pass `--checkpoint PATH` / `--manual`)
//! - On a CUDA GPU machine (with `--features train`):
//!   `cargo lander --features train -- --train-only` (trains on GPU, evaluates 50 drops, saves checkpoint)
//!   `cargo lander --features train -- --train` (re-trains on GPU and opens the viewer)

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
#[cfg(feature = "train")]
use std::time::Instant;

use bevy::prelude::*;
use bevy::window::WindowResolution;
use operant::Result;
use operant::lander::{
    LUNAR_LANDER_ACTIONS, LUNAR_LANDER_PAD_HALF_W, LanderAction, LanderOutcome, LunarLanderState,
    lunar_lander_step, lunar_lander_terrain_y,
};
use operant::policy::{HostPolicy, PolicyWeights};
use operant::rng::Xoshiro256PlusPlus;

#[cfg(feature = "train")]
use operant::env::LunarLander;
#[cfg(feature = "train")]
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
#[cfg(feature = "train")]
use operant::{CudaContext, map_cuda_err};

const DEFAULT_CHECKPOINT: &str = "checkpoints/lunar_lander.policy";
const SIM_DT: f32 = 0.02;
const WORLD_SCALE: f32 = 430.0;
const WORLD_Y_OFFSET: f32 = -280.0;
const POST_EPISODE_HOLD: f32 = 1.6;
const MAX_TRAIL: usize = 140;

struct Cli {
    checkpoint: PathBuf,
    train: bool,
    train_only: bool,
    manual: bool,
    seed: u64,
}

fn parse_cli() -> Cli {
    let mut cli = Cli {
        checkpoint: PathBuf::from(DEFAULT_CHECKPOINT),
        train: false,
        train_only: false,
        manual: false,
        seed: 73,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--train" => cli.train = true,
            "--train-only" => {
                cli.train = true;
                cli.train_only = true;
            }
            "--manual" => cli.manual = true,
            "--checkpoint" => {
                if let Some(p) = args.next() {
                    cli.checkpoint = PathBuf::from(p);
                }
            }
            "--seed" => {
                if let Some(s) = args.next()
                    && let Ok(v) = s.parse()
                {
                    cli.seed = v;
                }
            }
            "--help" | "-h" => {
                println!(
                    "operant-lander — Bevy 2D Lunar Lander viewer & GPU PPO trainer\n\n\
                     Options:\n  \
                     --train             Train a fresh GPU policy before opening the viewer\n  \
                     --train-only        Train on GPU, save checkpoint, evaluate, and exit\n  \
                     --manual            Start in manual keyboard flight mode\n  \
                     --checkpoint PATH   Policy file (default: {DEFAULT_CHECKPOINT})\n  \
                     --seed N            RNG seed for drops (default: 73)"
                );
                std::process::exit(0);
            }
            other => {
                cli.checkpoint = PathBuf::from(other);
            }
        }
    }
    cli
}

#[cfg(feature = "train")]
fn train_and_save(path: &Path, seed: u64) -> Result<PolicyWeights> {
    let ctx = CudaContext::new(0).map_err(map_cuda_err)?;
    let stream = ctx.new_stream().map_err(map_cuda_err)?;
    let cfg = PpoConfig {
        agents: 4096,
        minibatch_size: 16384,
        horizon: 64,
        update_epochs: 1,
        total_timesteps: 42_000_000, // ~160 iterations with cosine LR decay
        lr: 0.015,
        min_lr_ratio: 0.05,
        vf_clip: 5.0,
        ent_coef: 0.015,
        precision: Precision::Bf16,
        execution: Execution::Sync,
        seed,
        ..PpoConfig::default()
    };
    eprintln!("Compiling cuTile kernels & capturing CUDA graph for LunarLander (4,096 agents)...");
    let t_setup = Instant::now();
    let env = LunarLander::new(&stream, cfg.agents, cfg.seed + 1)?;
    let mut ppo = Ppo::new(&stream, cfg, env)?;
    eprintln!(
        "Ready in {:.2}s. Training LunarLander...",
        t_setup.elapsed().as_secs_f64()
    );

    let t_train = Instant::now();
    for it in 0..160 {
        ppo.iterate()?;
        let st = ppo.read_stats()?;
        if let Some(ep) = st.episodes
            && (it % 20 == 0 || it == 159)
        {
            eprintln!(
                "iter {it:3}: score {:6.1} | len {:5.1} | ent {:.3} | {:.2}s",
                ep.mean_return * 10.0,
                ep.mean_len,
                st.entropy,
                t_train.elapsed().as_secs_f64()
            );
        }
    }

    let weights = ppo.policy_weights()?;
    weights
        .save(path)
        .map_err(|e| operant::Error::Config(format!("failed to save {}: {e}", path.display())))?;
    eprintln!(
        "Saved policy to {} (trained in {:.2}s)",
        path.display(),
        t_train.elapsed().as_secs_f64()
    );

    // Quick 50-drop CPU greedy evaluation.
    let mut eval_pol = HostPolicy::new(weights.clone());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed.wrapping_add(999));
    let mut landings = 0usize;
    let mut sum_score = 0.0_f32;
    for _ in 0..50 {
        let mut s = LunarLanderState::sample(&mut rng);
        let mut reset_h = true;
        let mut ep_ret = 0.0_f32;
        loop {
            let (logits, _) = eval_pol.forward_slice(&s.obs(), LUNAR_LANDER_ACTIONS, reset_h);
            reset_h = false;
            let best = argmax(&logits);
            let (next, r, out) = lunar_lander_step(s, LanderAction::from_u32(best));
            s = next;
            ep_ret += r;
            match out {
                LanderOutcome::Flying => {}
                LanderOutcome::Landed => {
                    landings += 1;
                    break;
                }
                LanderOutcome::Crashed | LanderOutcome::TimedOut => break,
            }
        }
        sum_score += ep_ret * 10.0;
    }
    eprintln!(
        "Greedy CPU eval: {landings}/50 safe landings | mean score {:+.1}",
        sum_score / 50.0
    );
    Ok(weights)
}

#[cfg(not(feature = "train"))]
fn train_and_save(path: &Path, _seed: u64) -> Result<PolicyWeights> {
    Err(operant::Error::Config(format!(
        "no policy found at '{}' and GPU training is disabled in this build.\n\
         - Copy checkpoints/lunar_lander.policy from your GPU machine, pass --checkpoint PATH, or pass --manual.\n\
         - To train on a CUDA machine, run: cargo lander --features train -- --train-only",
        path.display()
    )))
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i as u32)
}

fn softmax4(logits: &[f32]) -> [f32; 4] {
    let mut m = f32::NEG_INFINITY;
    for &x in logits.iter().take(4) {
        m = m.max(x);
    }
    let mut e = [0.0_f32; 4];
    let mut sum = 0.0_f32;
    for i in 0..4.min(logits.len()) {
        e[i] = (logits[i] - m).exp();
        sum += e[i];
    }
    if sum > 0.0 {
        for x in &mut e {
            *x /= sum;
        }
    }
    e
}

fn world_to_screen(x: f32, y: f32) -> Vec2 {
    Vec2::new(x * WORLD_SCALE, y * WORLD_SCALE + WORLD_Y_OFFSET)
}

struct Particle {
    pos: Vec2,
    vel: Vec2,
    life: f32,
    max_life: f32,
    color: Color,
    radius: f32,
}

#[derive(Resource)]
struct LanderSim {
    policy: Option<HostPolicy>,
    rng: Xoshiro256PlusPlus,
    state: LunarLanderState,
    reset_hidden: bool,
    last_action: LanderAction,
    probs: [f32; 4],
    value_est: f32,
    outcome: LanderOutcome,
    ep_return: f32,
    episodes: u32,
    landings: u32,
    manual_mode: bool,
    paused: bool,
    speed_mult: f32,
    accumulator: f32,
    hold_timer: f32,
    sim_time: f32,
    trail: VecDeque<Vec2>,
    particles: Vec<Particle>,
    stars: Vec<(Vec2, f32, f32)>,
}

impl LanderSim {
    fn new(policy: Option<HostPolicy>, seed: u64, manual_mode: bool) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let state = LunarLanderState::sample(&mut rng);
        let mut star_rng = Xoshiro256PlusPlus::seed_from_u64(0x57A8_5EED);
        let stars = (0..130)
            .map(|_| {
                let sx = star_rng.uniform_f32(-620.0, 620.0);
                let sy = star_rng.uniform_f32(-180.0, 390.0);
                let sz = star_rng.uniform_f32(1.0, 2.4);
                let phase = star_rng.uniform_f32(0.0, std::f32::consts::TAU);
                (Vec2::new(sx, sy), sz, phase)
            })
            .collect();
        let mut sim = Self {
            policy,
            rng,
            state,
            reset_hidden: true,
            last_action: LanderAction::Noop,
            probs: [0.25; 4],
            value_est: 0.0,
            outcome: LanderOutcome::Flying,
            ep_return: 0.0,
            episodes: 1,
            landings: 0,
            manual_mode,
            paused: false,
            speed_mult: 1.0,
            accumulator: 0.0,
            hold_timer: 0.0,
            sim_time: 0.0,
            trail: VecDeque::with_capacity(MAX_TRAIL),
            particles: Vec::with_capacity(256),
            stars,
        };
        sim.trail.push_back(world_to_screen(state.x, state.y));
        sim
    }

    fn reset_episode(&mut self) {
        self.state = LunarLanderState::sample(&mut self.rng);
        self.reset_hidden = true;
        self.last_action = LanderAction::Noop;
        self.outcome = LanderOutcome::Flying;
        self.ep_return = 0.0;
        self.hold_timer = 0.0;
        self.trail.clear();
        self.trail
            .push_back(world_to_screen(self.state.x, self.state.y));
    }

    fn spawn_thruster_particles(&mut self, action: LanderAction) {
        let pos = world_to_screen(self.state.x, self.state.y);
        let rot = Vec2::from_angle(self.state.theta);
        let (local_origin, local_dir, count, col) = match action {
            LanderAction::Main => (
                Vec2::new(0.0, -0.052 * WORLD_SCALE),
                Vec2::new(0.0, -1.0),
                3,
                Color::srgb(1.0, 0.65, 0.15),
            ),
            LanderAction::Left => (
                Vec2::new(-0.042 * WORLD_SCALE, 0.015 * WORLD_SCALE),
                Vec2::new(-1.0, 0.0),
                2,
                Color::srgb(0.45, 0.85, 1.0),
            ),
            LanderAction::Right => (
                Vec2::new(0.042 * WORLD_SCALE, 0.015 * WORLD_SCALE),
                Vec2::new(1.0, 0.0),
                2,
                Color::srgb(0.45, 0.85, 1.0),
            ),
            LanderAction::Noop => return,
        };
        for _ in 0..count {
            let spread = self.rng.uniform_f32(-0.35, 0.35);
            let dir = Vec2::from_angle(self.state.theta + spread).rotate(local_dir);
            let spd = self.rng.uniform_f32(110.0, 220.0);
            self.particles.push(Particle {
                pos: pos + rot.rotate(local_origin),
                vel: dir * spd + Vec2::new(self.state.vx, self.state.vy) * (WORLD_SCALE * 0.35),
                life: 0.0,
                max_life: self.rng.uniform_f32(0.18, 0.38),
                color: col,
                radius: self.rng.uniform_f32(2.0, 4.5),
            });
        }
    }

    fn spawn_crash_burst(&mut self) {
        let pos = world_to_screen(self.state.x, self.state.y);
        for _ in 0..36 {
            let ang = self.rng.uniform_f32(0.0, std::f32::consts::TAU);
            let spd = self.rng.uniform_f32(40.0, 260.0);
            let warm = self.rng.uniform_f32(0.2, 0.85);
            self.particles.push(Particle {
                pos,
                vel: Vec2::from_angle(ang) * spd,
                life: 0.0,
                max_life: self.rng.uniform_f32(0.4, 1.1),
                color: Color::srgb(1.0, warm, 0.12),
                radius: self.rng.uniform_f32(2.5, 6.5),
            });
        }
    }
}

#[derive(Component)]
struct TelemetryText;

#[derive(Component)]
struct PolicyText;

#[derive(Component)]
struct BannerText;

fn setup_scene(mut commands: Commands) {
    commands.spawn(Camera2d);

    // Top-left telemetry HUD.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                left: Val::Px(14.0),
                padding: UiRect::all(Val::Px(12.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.07, 0.12, 0.82)),
        ))
        .with_children(|p| {
            p.spawn((
                TelemetryText,
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(16.0),
                    ..default()
                },
                TextColor(Color::srgb(0.90, 0.94, 1.0)),
            ));
        });

    // Top-right policy probabilities HUD.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                right: Val::Px(14.0),
                padding: UiRect::all(Val::Px(12.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.07, 0.12, 0.82)),
        ))
        .with_children(|p| {
            p.spawn((
                PolicyText,
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(16.0),
                    ..default()
                },
                TextColor(Color::srgb(0.75, 0.93, 1.0)),
            ));
        });

    // Center touchdown / crash banner.
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            top: Val::Px(80.0),
            width: Val::Percent(100.0),
            justify_content: JustifyContent::Center,
            ..default()
        })
        .with_children(|p| {
            p.spawn((
                BannerText,
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(32.0),
                    ..default()
                },
                TextColor(Color::WHITE),
            ));
        });

    // Bottom controls strip.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(10.0),
                left: Val::Px(14.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.07, 0.12, 0.72)),
        ))
        .with_children(|p| {
            p.spawn((
                Text::new(
                    "[Space] Pause  [R] Drop  [M] Autopilot/Manual (WASD/Arrows)  [1/2/3] 0.5x/1x/2x  [Q/Esc] Quit",
                ),
                TextFont {
                    font_size: FontSize::Px(14.0),
                    ..default()
                },
                TextColor(Color::srgb(0.68, 0.75, 0.86)),
            ));
        });
}

fn handle_input(
    keys: Res<ButtonInput<KeyCode>>,
    mut sim: ResMut<LanderSim>,
    mut exit: MessageWriter<AppExit>,
) {
    if keys.just_pressed(KeyCode::Escape) || keys.just_pressed(KeyCode::KeyQ) {
        exit.write(AppExit::Success);
    }
    if keys.just_pressed(KeyCode::Space) {
        sim.paused = !sim.paused;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        sim.episodes += 1;
        sim.reset_episode();
    }
    if keys.just_pressed(KeyCode::KeyM) && sim.policy.is_some() {
        sim.manual_mode = !sim.manual_mode;
    }
    if keys.just_pressed(KeyCode::Digit1) {
        sim.speed_mult = 0.5;
    }
    if keys.just_pressed(KeyCode::Digit2) {
        sim.speed_mult = 1.0;
    }
    if keys.just_pressed(KeyCode::Digit3) {
        sim.speed_mult = 2.0;
    }
}

fn step_simulation(time: Res<Time>, keys: Res<ButtonInput<KeyCode>>, mut sim: ResMut<LanderSim>) {
    let dt = time.delta_secs().min(0.1);
    sim.sim_time += dt;

    // Update exhaust/explosion particles even during post-landing hold.
    sim.particles.retain_mut(|p| {
        p.life += dt;
        p.pos += p.vel * dt;
        p.vel *= 0.96;
        p.life < p.max_life
    });

    if sim.paused {
        return;
    }

    if sim.outcome != LanderOutcome::Flying {
        sim.hold_timer += dt;
        if sim.hold_timer >= POST_EPISODE_HOLD {
            sim.episodes += 1;
            sim.reset_episode();
        }
        return;
    }

    sim.accumulator += dt * sim.speed_mult;
    while sim.accumulator >= SIM_DT && sim.outcome == LanderOutcome::Flying {
        sim.accumulator -= SIM_DT;

        let action = if sim.manual_mode || sim.policy.is_none() {
            if keys.pressed(KeyCode::ArrowUp) || keys.pressed(KeyCode::KeyW) {
                LanderAction::Main
            } else if keys.pressed(KeyCode::ArrowLeft) || keys.pressed(KeyCode::KeyA) {
                LanderAction::Right
            } else if keys.pressed(KeyCode::ArrowRight) || keys.pressed(KeyCode::KeyD) {
                LanderAction::Left
            } else {
                LanderAction::Noop
            }
        } else {
            let obs = sim.state.obs();
            let reset_h = sim.reset_hidden;
            let (logits, val) = sim.policy.as_mut().map_or((vec![0.0; 4], 0.0), |p| {
                p.forward_slice(&obs, LUNAR_LANDER_ACTIONS, reset_h)
            });
            sim.reset_hidden = false;
            sim.probs = softmax4(&logits);
            sim.value_est = val;
            LanderAction::from_u32(argmax(&logits))
        };

        let (next, rew, outcome) = lunar_lander_step(sim.state, action);
        sim.state = next;
        sim.last_action = action;
        sim.ep_return += rew;
        sim.outcome = outcome;

        sim.spawn_thruster_particles(action);
        if sim.trail.len() >= MAX_TRAIL {
            sim.trail.pop_front();
        }
        sim.trail.push_back(world_to_screen(next.x, next.y));

        match outcome {
            LanderOutcome::Landed => {
                sim.landings += 1;
                sim.last_action = LanderAction::Noop;
            }
            LanderOutcome::Crashed => {
                sim.last_action = LanderAction::Noop;
                sim.spawn_crash_burst();
            }
            LanderOutcome::TimedOut | LanderOutcome::Flying => {}
        }
    }
}

fn draw_scene(mut gizmos: Gizmos, sim: Res<LanderSim>) {
    // 1. Twinkling starfield.
    for &(pos, size, phase) in &sim.stars {
        let tw = 0.55 + 0.45 * (sim.sim_time * 2.2 + phase).sin();
        gizmos.circle_2d(pos, size, Color::srgba(0.85, 0.90, 1.0, tw * 0.85));
    }

    // 2. Lunar terrain ridge + shaded subsurface lines.
    const SEGS: usize = 110;
    let x_min = -1.45_f32;
    let x_max = 1.45_f32;
    for i in 0..SEGS {
        let x0 = x_min + (x_max - x_min) * (i as f32 / SEGS as f32);
        let x1 = x_min + (x_max - x_min) * ((i + 1) as f32 / SEGS as f32);
        let y0 = lunar_lander_terrain_y(x0);
        let y1 = lunar_lander_terrain_y(x1);
        let p0 = world_to_screen(x0, y0);
        let p1 = world_to_screen(x1, y1);
        let on_pad = x0.abs() <= LUNAR_LANDER_PAD_HALF_W && x1.abs() <= LUNAR_LANDER_PAD_HALF_W;
        let ridge_col = if on_pad {
            Color::srgb(0.25, 0.95, 0.78)
        } else {
            Color::srgb(0.55, 0.60, 0.70)
        };
        gizmos.line_2d(p0, p1, ridge_col);
        // Subtle vertical lunar terrain hatching below surface.
        if i % 2 == 0 {
            let bot = Vec2::new(p0.x, WORLD_Y_OFFSET - 140.0);
            gizmos.line_2d(p0, bot, Color::srgba(0.22, 0.25, 0.34, 0.35));
        }
    }

    // 3. Landing pad deck + beacon flags at +-0.20.
    let pad_l = world_to_screen(-LUNAR_LANDER_PAD_HALF_W, 0.0);
    let pad_r = world_to_screen(LUNAR_LANDER_PAD_HALF_W, 0.0);
    gizmos.line_2d(
        pad_l + Vec2::Y * 2.0,
        pad_r + Vec2::Y * 2.0,
        Color::srgb(0.20, 1.0, 0.80),
    );
    gizmos.line_2d(
        pad_l - Vec2::Y * 2.0,
        pad_r - Vec2::Y * 2.0,
        Color::srgb(0.10, 0.55, 0.45),
    );
    let beacon_pulse = 0.55 + 0.45 * (sim.sim_time * 5.0).sin();
    for &fx in &[-LUNAR_LANDER_PAD_HALF_W, LUNAR_LANDER_PAD_HALF_W] {
        let base = world_to_screen(fx, 0.0);
        let top = base + Vec2::new(0.0, 42.0);
        gizmos.line_2d(base, top, Color::srgb(0.85, 0.88, 0.95));
        let flag_dir = if fx < 0.0 { 1.0 } else { -1.0 };
        let f1 = top + Vec2::new(flag_dir * 18.0, -7.0);
        let f2 = top + Vec2::new(0.0, -14.0);
        let flag_col = Color::srgb(1.0, 0.78, 0.20);
        gizmos.line_2d(top, f1, flag_col);
        gizmos.line_2d(f1, f2, flag_col);
        gizmos.circle_2d(
            top + Vec2::Y * 3.0,
            4.5,
            Color::srgba(0.2, 1.0, 0.8, beacon_pulse),
        );
    }

    // 4. Flight path breadcrumb trail.
    let n = sim.trail.len();
    for i in 1..n {
        let a = i as f32 / n as f32;
        gizmos.line_2d(
            sim.trail[i - 1],
            sim.trail[i],
            Color::srgba(0.35, 0.78, 1.0, a * 0.55),
        );
    }

    // 5. Exhaust & explosion particles.
    for p in &sim.particles {
        let alpha = (1.0 - p.life / p.max_life).clamp(0.0, 1.0);
        let mut c = p.color.to_srgba();
        c.alpha = alpha;
        gizmos.circle_2d(p.pos, p.radius * (0.4 + 0.6 * alpha), Color::from(c));
    }

    // 6. Lunar Lander spacecraft (transformed by x, y, theta).
    let st = sim.state;
    let center = world_to_screen(st.x, st.y);
    let rot = Vec2::from_angle(st.theta);
    let xf = |lx: f32, ly: f32| center + rot.rotate(Vec2::new(lx * WORLD_SCALE, ly * WORLD_SCALE));

    let hull_col = match sim.outcome {
        LanderOutcome::Landed => Color::srgb(0.40, 1.0, 0.65),
        LanderOutcome::Crashed => Color::srgb(1.0, 0.30, 0.25),
        _ => Color::srgb(0.92, 0.95, 1.0),
    };

    // Main octagonal descent/ascent body.
    let body = [
        xf(-0.022, 0.044),
        xf(0.022, 0.044),
        xf(0.038, 0.018),
        xf(0.034, -0.026),
        xf(-0.034, -0.026),
        xf(-0.038, 0.018),
    ];
    for i in 0..body.len() {
        gizmos.line_2d(body[i], body[(i + 1) % body.len()], hull_col);
    }
    // Nosecone / antenna + cockpit window.
    gizmos.line_2d(xf(0.0, 0.044), xf(0.0, 0.062), Color::srgb(0.7, 0.8, 0.9));
    gizmos.circle_2d(xf(0.0, 0.018), 7.5, Color::srgb(0.25, 0.85, 1.0));
    // Engine nozzle bell.
    let noz = [
        xf(-0.014, -0.026),
        xf(0.014, -0.026),
        xf(0.020, -0.044),
        xf(-0.020, -0.044),
    ];
    for i in 0..noz.len() {
        gizmos.line_2d(
            noz[i],
            noz[(i + 1) % noz.len()],
            Color::srgb(0.70, 0.72, 0.80),
        );
    }

    // Landing struts & footpads (glow bright emerald on touchdown).
    let leg_l_col = if st.leg_l {
        Color::srgb(0.20, 1.0, 0.55)
    } else {
        Color::srgb(0.75, 0.80, 0.90)
    };
    let leg_r_col = if st.leg_r {
        Color::srgb(0.20, 1.0, 0.55)
    } else {
        Color::srgb(0.75, 0.80, 0.90)
    };
    gizmos.line_2d(xf(-0.030, -0.020), xf(-0.045, -0.055), leg_l_col);
    gizmos.line_2d(xf(-0.054, -0.055), xf(-0.036, -0.055), leg_l_col);
    gizmos.line_2d(xf(0.030, -0.020), xf(0.045, -0.055), leg_r_col);
    gizmos.line_2d(xf(0.036, -0.055), xf(0.054, -0.055), leg_r_col);

    // Thruster flame cones.
    let flicker = 0.80 + 0.30 * (sim.sim_time * 47.0).sin().abs();
    match sim.last_action {
        LanderAction::Main => {
            let tip = xf(0.0, -0.044 - 0.085 * flicker);
            gizmos.line_2d(xf(-0.016, -0.044), tip, Color::srgb(1.0, 0.55, 0.10));
            gizmos.line_2d(xf(0.016, -0.044), tip, Color::srgb(1.0, 0.55, 0.10));
            let inner = xf(0.0, -0.044 - 0.048 * flicker);
            gizmos.line_2d(xf(-0.008, -0.044), inner, Color::srgb(1.0, 0.96, 0.65));
            gizmos.line_2d(xf(0.008, -0.044), inner, Color::srgb(1.0, 0.96, 0.65));
        }
        LanderAction::Left => {
            let tip = xf(-0.038 - 0.045 * flicker, 0.015);
            gizmos.line_2d(xf(-0.038, 0.023), tip, Color::srgb(0.45, 0.88, 1.0));
            gizmos.line_2d(xf(-0.038, 0.007), tip, Color::srgb(0.45, 0.88, 1.0));
        }
        LanderAction::Right => {
            let tip = xf(0.038 + 0.045 * flicker, 0.015);
            gizmos.line_2d(xf(0.038, 0.023), tip, Color::srgb(0.45, 0.88, 1.0));
            gizmos.line_2d(xf(0.038, 0.007), tip, Color::srgb(0.45, 0.88, 1.0));
        }
        LanderAction::Noop => {}
    }
}

type TelemetryQ<'w, 's> = Query<
    'w,
    's,
    &'static mut Text,
    (
        With<TelemetryText>,
        Without<PolicyText>,
        Without<BannerText>,
    ),
>;
type PolicyQ<'w, 's> = Query<
    'w,
    's,
    &'static mut Text,
    (
        With<PolicyText>,
        Without<TelemetryText>,
        Without<BannerText>,
    ),
>;
type BannerQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Text, &'static mut TextColor),
    (
        With<BannerText>,
        Without<TelemetryText>,
        Without<PolicyText>,
    ),
>;

fn update_hud(
    sim: Res<LanderSim>,
    mut q_tel: TelemetryQ<'_, '_>,
    mut q_pol: PolicyQ<'_, '_>,
    mut q_ban: BannerQ<'_, '_>,
) {
    let st = sim.state;
    let mode = if sim.manual_mode || sim.policy.is_none() {
        "MANUAL"
    } else {
        "AUTOPILOT (MinGru-32)"
    };
    let done_eps = if sim.outcome == LanderOutcome::Flying {
        sim.episodes.saturating_sub(1)
    } else {
        sim.episodes
    };
    let rate = if done_eps > 0 {
        100.0 * sim.landings as f32 / done_eps as f32
    } else {
        0.0
    };
    if let Ok(mut t) = q_tel.single_mut() {
        t.0 = format!(
            "OPERANT LUNAR LANDER  [{mode}]\n\
             Episode:  #{:<4}   Landings: {}/{} ({:.0}%)\n\
             Score:    {:+6.1}  Speed: {:.1}x{}\n\
             Pos:      x={:+.2}  alt={:.2}\n\
             Vel:      vx={:+.2} vy={:+.2}\n\
             Angle:    {:+.1} deg  Legs: L={} R={}",
            sim.episodes,
            sim.landings,
            done_eps,
            rate,
            sim.ep_return * 10.0,
            sim.speed_mult,
            if sim.paused { " [PAUSED]" } else { "" },
            st.x,
            st.y.max(0.0),
            st.vx,
            st.vy,
            st.theta.to_degrees(),
            u8::from(st.leg_l),
            u8::from(st.leg_r),
        );
    }

    if let Ok(mut t) = q_pol.single_mut() {
        let bar = |p: f32| {
            let n = (p * 12.0).round() as usize;
            format!("{}{}", "#".repeat(n), ".".repeat(12usize.saturating_sub(n)))
        };
        let act_name = match sim.last_action {
            LanderAction::Noop => "COAST",
            LanderAction::Left => "LEFT ",
            LanderAction::Main => "MAIN ",
            LanderAction::Right => "RIGHT",
        };
        t.0 = format!(
            "POLICY OUTPUT  (Act: {act_name} | V={:+.2})\n\
             COAST [{b0}] {:3.0}%\n\
             LEFT  [{b1}] {:3.0}%\n\
             MAIN  [{b2}] {:3.0}%\n\
             RIGHT [{b3}] {:3.0}%",
            sim.value_est,
            sim.probs[0] * 100.0,
            sim.probs[1] * 100.0,
            sim.probs[2] * 100.0,
            sim.probs[3] * 100.0,
            b0 = bar(sim.probs[0]),
            b1 = bar(sim.probs[1]),
            b2 = bar(sim.probs[2]),
            b3 = bar(sim.probs[3]),
        );
    }

    if let Ok((mut t, mut c)) = q_ban.single_mut() {
        match sim.outcome {
            LanderOutcome::Flying => {
                t.0.clear();
            }
            LanderOutcome::Landed => {
                t.0 = format!("SAFE LANDING!  Score {:+.1}", sim.ep_return * 10.0);
                c.0 = Color::srgb(0.25, 1.0, 0.60);
            }
            LanderOutcome::Crashed => {
                t.0 = format!("CRASHED  Score {:+.1}", sim.ep_return * 10.0);
                c.0 = Color::srgb(1.0, 0.35, 0.30);
            }
            LanderOutcome::TimedOut => {
                t.0 = format!("TIME LIMIT  Score {:+.1}", sim.ep_return * 10.0);
                c.0 = Color::srgb(1.0, 0.80, 0.25);
            }
        }
    }
}

fn main() {
    let cli = parse_cli();
    let policy = if cli.manual && !cli.train {
        None
    } else if cli.train || !cli.checkpoint.exists() {
        match train_and_save(&cli.checkpoint, cli.seed) {
            Ok(w) => Some(HostPolicy::new(w)),
            Err(e) => {
                eprintln!("Training failed: {e}");
                std::process::exit(1);
            }
        }
    } else {
        match PolicyWeights::load(&cli.checkpoint) {
            Ok(w) => {
                eprintln!("Loaded policy from {}", cli.checkpoint.display());
                Some(HostPolicy::new(w))
            }
            Err(e) => {
                eprintln!("Failed to load {}: {e}", cli.checkpoint.display());
                std::process::exit(1);
            }
        }
    };

    if cli.train_only {
        return;
    }

    App::new()
        .insert_resource(ClearColor(Color::srgb(0.03, 0.04, 0.08)))
        .insert_resource(LanderSim::new(policy, cli.seed, cli.manual))
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Operant — Lunar Lander (Bevy)".into(),
                resolution: WindowResolution::new(1200, 760),
                ..default()
            }),
            ..default()
        }))
        .add_systems(Startup, setup_scene)
        .add_systems(
            Update,
            (handle_input, step_simulation, draw_scene, update_hud).chain(),
        )
        .run();
}
