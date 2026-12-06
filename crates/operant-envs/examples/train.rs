//! Live training dashboard (ratatui) for the GPU PPO trainer on CartPole.
//!
//! `cargo train [agents] [total_timesteps] [seed] [--log PATH] [--save PATH]`
//!
//! The trained policy is saved to `checkpoints/cartpole.policy` (or `--save PATH`) whenever training ends, including
//! when stopped early. Watch it in the terminal: `cargo run --release -p operant --example watch`.
//!
//! Training runs on its own thread. The worker samples GPU stats at bounded step intervals or about four times a
//! second for longer runs. The dashboard thread draws the charts and writes the optional JSON Lines log.
//! `q` / `Esc` / `Ctrl-C` stops training.
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use operant::ppo::{Ppo, PpoConfig, PpoStats};
use operant::{CudaContext, map_cuda_err};
use operant_envs::CartPole;
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style, Styled, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::Line;
use ratatui::widgets::{
    Axis, Block, BorderType, Chart, Dataset, Gauge, GraphType, Paragraph, Wrap,
};

const DASHBOARD_WIDTH: u16 = 120;
const DASHBOARD_HEIGHT: u16 = 40;
const DEFAULT_STEPS: u64 = 2_883_584;
const SOLVED_SCORE: f32 = 195.0;
const SOLVED_SAMPLES: u32 = 5;
const SCORE_WINDOW_STEPS: u64 = 65_536;
const CHART_SAMPLES_PER_RUN: u64 = 16;
/// GPU CartPole truncates episodes at 200 steps.
const MAX_SCORE: f64 = 200.0;
/// Points kept per chart series; older points are pairwise-averaged so long runs stay bounded.
const HISTORY_CAP: usize = 1024;
const EMA_ALPHA: f64 = 0.15;

// True-color palette.
const ACCENT: Color = Color::Rgb(255, 110, 100);
const ACCENT_DIM: Color = Color::Rgb(120, 58, 58);
const FRAME: Color = Color::Rgb(205, 70, 70);
const BORDER: Color = Color::Rgb(58, 64, 80);
const LABEL: Color = Color::Rgb(140, 148, 166);
const TRACK: Color = Color::Rgb(36, 40, 52);
const CYAN: Color = Color::Rgb(80, 200, 255);
const GREEN: Color = Color::Rgb(90, 220, 150);

/// Snapshot sent from the training thread to the UI.
#[derive(Clone, Debug)]
struct Snap {
    iter: u64,
    steps: u64,
    uptime: f64,
    sps: f64,
    stats: PpoStats,
}

#[derive(Debug)]
enum Msg {
    Ready { gpu: String, setup_s: f64 },
    Tick(Snap),
    Saved(PathBuf),
    Done(TrainingEnd),
    Failed(String),
}

#[derive(Clone, Copy, Debug)]
enum TrainingEnd {
    BudgetReached,
    Solved,
    Stopped,
}

impl TrainingEnd {
    fn label(self) -> &'static str {
        match self {
            Self::BudgetReached => "Finished",
            Self::Solved => "Solved",
            Self::Stopped => "Stopped",
        }
    }
}

/// Training loop: builds the trainer (kernel JIT + graph capture), then iterates until done or stopped.
fn train(
    cfg: PpoConfig,
    stop_at_goal: bool,
    save: &Path,
    tx: &Sender<Msg>,
    stop: &AtomicBool,
) -> Result<TrainingEnd, String> {
    let ctx = CudaContext::new(0).map_err(|e| map_cuda_err(e).to_string())?;
    let gpu = ctx.name().unwrap_or_else(|_| "GPU".into());
    let stream = ctx.new_stream().map_err(|e| map_cuda_err(e).to_string())?;
    let t_setup = Instant::now();
    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1).map_err(|e| e.to_string())?;
    let mut ppo = Ppo::new(&stream, cfg, env).map_err(|e| e.to_string())?;
    let _ = tx.send(Msg::Ready {
        gpu,
        setup_s: t_setup.elapsed().as_secs_f64(),
    });

    let spi = ppo.steps_per_iteration();
    let total_iters = (cfg.total_timesteps / spi).max(1);
    let steps_per_sample = if stop_at_goal {
        SCORE_WINDOW_STEPS.div_ceil(spi) * spi
    } else {
        total_iters.div_ceil(CHART_SAMPLES_PER_RUN) * spi
    };
    let start = Instant::now();
    let (mut last_t, mut last_steps) = (start, 0_u64);
    let mut goal_streak = 0;
    let end = 'run: {
        for it in 1..=total_iters {
            if stop.load(Ordering::Relaxed) {
                break 'run TrainingEnd::Stopped;
            }
            ppo.iterate().map_err(|e| e.to_string())?;
            let now = Instant::now();
            let steps = it * spi;
            if steps - last_steps >= steps_per_sample
                || (!stop_at_goal && now.duration_since(last_t) >= Duration::from_millis(250))
                || it == total_iters
            {
                let stats = ppo.read_stats().map_err(|e| e.to_string())?;
                let ep = stats.episodes;
                let sps = (steps - last_steps) as f64 / now.duration_since(last_t).as_secs_f64();
                let snap = Snap {
                    iter: it,
                    steps,
                    uptime: start.elapsed().as_secs_f64(),
                    sps,
                    stats,
                };
                if tx.send(Msg::Tick(snap)).is_err() {
                    break 'run TrainingEnd::Stopped;
                }
                if stop_at_goal {
                    goal_streak = if ep.is_some_and(|e| e.mean_len >= SOLVED_SCORE) {
                        goal_streak + 1
                    } else {
                        0
                    };
                    if goal_streak == SOLVED_SAMPLES {
                        break 'run TrainingEnd::Solved;
                    }
                }
                (last_t, last_steps) = (now, steps);
            }
        }
        TrainingEnd::BudgetReached
    };
    // One device sync after the loop: copy the policy (36 KiB) out for `watch`.
    let weights = ppo.policy_weights().map_err(|e| e.to_string())?;
    weights
        .save(save)
        .map_err(|e| format!("saving {}: {e}", save.display()))?;
    let _ = tx.send(Msg::Saved(save.to_path_buf()));
    Ok(end)
}

/// Everything the UI remembers between frames.
#[derive(Debug, Default)]
struct App {
    gpu: String,
    setup_s: Option<f64>,
    last: Option<Snap>,
    best_len: f64,
    reward: Series,
    sps: Series,
    end: Option<TrainingEnd>,
    saved: Option<PathBuf>,
    error: Option<String>,
}

impl App {
    fn apply(&mut self, msg: Msg) {
        match msg {
            Msg::Ready { gpu, setup_s } => {
                self.gpu = gpu;
                self.setup_s = Some(setup_s);
            }
            Msg::Tick(s) => {
                let x = s.steps as f64;
                if let Some(ep) = s.stats.episodes {
                    self.best_len = self.best_len.max(f64::from(ep.mean_len));
                    self.reward.push(x, f64::from(ep.mean_return));
                }
                self.sps.push(x, s.sps);
                self.last = Some(s);
            }
            Msg::Saved(path) => self.saved = Some(path),
            Msg::Done(end) => self.end = Some(end),
            Msg::Failed(e) => self.error = Some(e),
        }
    }
}

/// Bounded chart history with an exponential moving average alongside the raw values.
#[derive(Debug, Default)]
struct Series {
    raw: Vec<(f64, f64)>,
    ema: Vec<(f64, f64)>,
    ema_last: Option<f64>,
}

impl Series {
    fn push(&mut self, x: f64, y: f64) {
        if !y.is_finite() {
            return;
        }
        let e = self.ema_last.map_or(y, |e| e + EMA_ALPHA * (y - e));
        self.ema_last = Some(e);
        self.raw.push((x, y));
        self.ema.push((x, e));
        if self.raw.len() >= HISTORY_CAP {
            halve(&mut self.raw);
            halve(&mut self.ema);
        }
    }
}

/// Pairwise-averages points (length is always even here: called at `HISTORY_CAP`).
fn halve(v: &mut Vec<(f64, f64)>) {
    *v = v
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| (b.0, 0.5 * (a.1 + b.1)))
        .collect();
}

fn human(x: f64) -> String {
    match x.abs() {
        v if v >= 1e9 => format!("{:.2}B", x / 1e9),
        v if v >= 1e6 => format!("{:.2}M", x / 1e6),
        v if v >= 1e3 => format!("{:.1}k", x / 1e3),
        _ => format!("{x:.0}"),
    }
}

fn duration(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.1}s")
    } else if s < 3600.0 {
        format!("{}m {:02}s", (s / 60.0) as u64, (s % 60.0) as u64)
    } else {
        format!(
            "{}h {:02}m",
            (s / 3600.0) as u64,
            ((s % 3600.0) / 60.0) as u64
        )
    }
}

fn kv<'a>(k: &'a str, v: String) -> Line<'a> {
    kv_styled(k, v, Style::new().bold())
}

fn kv_styled<'a>(k: &'a str, v: String, style: Style) -> Line<'a> {
    Line::from(vec![format!(" {k:<14}").fg(LABEL), v.set_style(style)])
}

fn panel<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(BORDER)
        .title(title.into().fg(ACCENT).bold())
}

fn draw(f: &mut Frame<'_>, app: &App, cfg: &PpoConfig) {
    let title = if app.gpu.is_empty() {
        " Operant · PPO · CartPole ".into()
    } else {
        format!(" Operant · PPO · CartPole · {} ", app.gpu)
    };
    let footer = match (&app.error, app.end) {
        (Some(_), _) => " Failed · q to exit ".into(),
        (None, Some(end)) => format!(" {} · q to exit ", end.label()),
        (None, None) => " q stop ".into(),
    };
    let viewport = f.area();
    let width = viewport.width.min(DASHBOARD_WIDTH);
    let height = if app.last.is_none() && app.error.is_none() {
        viewport.height.min(6)
    } else {
        viewport.height.min(DASHBOARD_HEIGHT)
    };
    let bounds = Rect::new(
        viewport.x + (viewport.width - width) / 2,
        viewport.y,
        width,
        height,
    );
    let area = if bounds.height > 2 && bounds.width > 2 {
        let outer = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(FRAME)
            .title(title.bold().fg(ACCENT))
            .title_bottom(footer.fg(ACCENT));
        let area = outer.inner(bounds);
        f.render_widget(outer, bounds);
        area
    } else {
        bounds
    };

    if let Some(error) = &app.error {
        f.render_widget(
            Paragraph::new(format!("Training error: {error}").fg(ACCENT)).wrap(Wrap { trim: true }),
            area,
        );
        return;
    }

    let Some(s) = &app.last else {
        let msg = match (app.end.is_some(), app.setup_s) {
            (true, _) => "Training ended before the first metrics update.".into(),
            (false, None) => "Compiling CUDA kernels and capturing the training graph...".into(),
            (false, Some(t)) => {
                format!("Ready after {t:.1}s setup; waiting for the first iteration...")
            }
        };
        f.render_widget(Paragraph::new(msg).wrap(Wrap { trim: true }), area);
        return;
    };

    let total = cfg.total_timesteps as f64;
    let steps = format!("{} / {}", human(s.steps as f64), human(total));
    let (score, reward) = match s.stats.episodes {
        Some(ep) => (
            format!("{:.1}", ep.mean_len),
            format!("{:.1}", ep.mean_return),
        ),
        None => ("-".into(), "-".into()),
    };

    let [top, gauge, charts] = Layout::vertical([
        Constraint::Length(8),
        Constraint::Length(3),
        Constraint::Min(10),
    ])
    .areas(area);
    let [c1, c2, c3] = Layout::horizontal([Constraint::Ratio(1, 3); 3]).areas(top);

    let eta = if s.sps > 0.0 {
        (total - s.steps as f64).max(0.0) / s.sps
    } else {
        0.0
    };
    let eta = if app.end.is_some() {
        "done".into()
    } else {
        duration(eta)
    };
    let progress = vec![
        kv("Steps", steps),
        kv_styled("Steps/s", human(s.sps), Style::new().fg(CYAN).bold()),
        kv("Iteration", s.iter.to_string()),
        kv("Uptime", duration(s.uptime)),
        kv("ETA", eta.clone()),
        kv("Setup", app.setup_s.map_or("-".into(), duration)),
    ];
    let losses = vec![
        kv("Policy loss", format!("{:+.4}", s.stats.policy_loss)),
        kv("Value loss", format!("{:.4}", s.stats.value_loss)),
        kv("Entropy", format!("{:.4}", s.stats.entropy)),
        kv("Approx KL", format!("{:.5}", s.stats.approx_kl)),
    ];
    let episodes = vec![
        kv_styled("Score", score, Style::new().fg(GREEN).bold()),
        kv("Mean reward", reward),
        kv("Best score", format!("{:.1}", app.best_len)),
        kv("Max score", format!("{MAX_SCORE:.0}")),
        kv("Agents", cfg.agents.to_string()),
        kv("Minibatch", cfg.minibatch_size.to_string()),
    ];
    for (rect, name, lines) in [
        (c1, " Progress ", progress),
        (c2, " Losses ", losses),
        (c3, " Episodes ", episodes),
    ] {
        f.render_widget(Paragraph::new(lines).block(panel(name)), rect);
    }

    let ratio = (s.steps as f64 / total).clamp(0.0, 1.0);
    f.render_widget(
        Gauge::default()
            .block(panel(" Training "))
            .gauge_style(Style::new().fg(ACCENT).bg(TRACK))
            .use_unicode(true)
            .ratio(ratio)
            .label(
                format!(
                    "{:.1}%  ·  {} / {}  ·  ETA {eta}",
                    ratio * 100.0,
                    human(s.steps as f64),
                    human(total)
                )
                .fg(Color::White)
                .bold(),
            ),
        gauge,
    );

    let [reward_area, sps_area] =
        Layout::horizontal([Constraint::Percentage(64), Constraint::Percentage(36)]).areas(charts);
    let x_max = s.steps as f64;
    draw_reward_chart(f, reward_area, &app.reward, x_max);
    draw_sps_chart(f, sps_area, &app.sps, x_max);
}

fn x_axis<'a>(x_max: f64) -> Axis<'a> {
    let x_max = x_max.max(1.0);
    Axis::default()
        .bounds([0.0, x_max])
        .labels([
            "0".to_string(),
            human(x_max / 2.0),
            format!("{} steps", human(x_max)),
        ])
        .style(Style::new().fg(LABEL))
}

fn draw_reward_chart(f: &mut Frame<'_>, area: Rect, series: &Series, x_max: f64) {
    let target = [(0.0, MAX_SCORE - 1.0), (x_max.max(1.0), MAX_SCORE - 1.0)];
    let datasets = vec![
        Dataset::default()
            .marker(Marker::Dot)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(BORDER))
            .data(&target),
        Dataset::default()
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(ACCENT_DIM))
            .data(&series.raw),
        Dataset::default()
            .name("smoothed")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(ACCENT))
            .data(&series.ema),
    ];
    let title = Line::from(vec![
        " Mean episode reward ".fg(ACCENT).bold(),
        series
            .ema_last
            .map_or_else(String::new, |v| format!("{v:.1} "))
            .fg(Color::White)
            .bold(),
    ]);
    f.render_widget(
        Chart::new(datasets)
            .block(panel(title))
            .legend_position(None)
            .x_axis(x_axis(x_max))
            .y_axis(
                Axis::default()
                    .bounds([0.0, MAX_SCORE])
                    .labels(["0", "100", "200"])
                    .style(Style::new().fg(LABEL)),
            ),
        area,
    );
}

fn draw_sps_chart(f: &mut Frame<'_>, area: Rect, series: &Series, x_max: f64) {
    let peak = series.raw.iter().map(|p| p.1).fold(0.0, f64::max);
    let mean = if series.raw.is_empty() {
        0.0
    } else {
        series.raw.iter().map(|p| p.1).sum::<f64>() / series.raw.len() as f64
    };
    let y_max = (peak * 1.15).max(1.0);
    let datasets = vec![
        Dataset::default()
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(CYAN))
            .data(&series.raw),
    ];
    let title = Line::from(vec![
        " Steps/s ".fg(ACCENT).bold(),
        format!("mean {} · peak {} ", human(mean), human(peak)).fg(LABEL),
    ]);
    f.render_widget(
        Chart::new(datasets)
            .block(panel(title))
            .x_axis(x_axis(x_max).labels(Vec::<String>::new()))
            .y_axis(
                Axis::default()
                    .bounds([0.0, y_max])
                    .labels(["0".to_string(), human(y_max / 2.0), human(y_max)])
                    .style(Style::new().fg(LABEL)),
            ),
        area,
    );
}

fn open_log(path: &Path, cfg: PpoConfig) -> io::Result<BufWriter<File>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut log = BufWriter::new(File::create_new(path)?);
    writeln!(
        log,
        r#"{{"event":"run","environment":"CartPole","agents":{},"minibatch_size":{},"total_timesteps":{},"seed":{},"peak_lr":{}}}"#,
        cfg.agents, cfg.minibatch_size, cfg.total_timesteps, cfg.seed, cfg.lr
    )?;
    log.flush()?;
    Ok(log)
}

fn json_opt(v: Option<f32>) -> String {
    match v {
        Some(x) if x.is_finite() => x.to_string(),
        _ => "null".into(),
    }
}

fn drain_messages(
    rx: &Receiver<Msg>,
    app: &mut App,
    log: &mut Option<BufWriter<File>>,
) -> io::Result<()> {
    while let Ok(msg) = rx.try_recv() {
        if let (Some(log), Msg::Tick(s)) = (log.as_mut(), &msg) {
            let st = &s.stats;
            writeln!(
                log,
                r#"{{"event":"metrics","iteration":{},"total_steps":{},"elapsed_secs":{},"sps":{},"ep_len_mean":{},"ep_return_mean":{},"policy_loss":{},"value_loss":{},"entropy":{},"approx_kl":{}}}"#,
                s.iter,
                s.steps,
                s.uptime,
                s.sps,
                json_opt(st.episodes.map(|ep| ep.mean_len)),
                json_opt(st.episodes.map(|ep| ep.mean_return)),
                st.policy_loss,
                st.value_loss,
                st.entropy,
                st.approx_kl
            )?;
            log.flush()?;
        }
        app.apply(msg);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "Usage: cargo train [agents] [total_timesteps] [seed] [--log PATH] [--save PATH]";
    let mut cfg = PpoConfig {
        agents: 2048,
        minibatch_size: 8192,
        ent_coef: 0.003,
        total_timesteps: DEFAULT_STEPS,
        ..PpoConfig::default()
    };
    let mut args = std::env::args().skip(1);
    let mut positional = 0;
    let mut log_path = None;
    let mut save_path = PathBuf::from("checkpoints/cartpole.policy");
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "{usage}\nDefault: stop after {SOLVED_SAMPLES} scores of at least {SOLVED_SCORE} in a row \
                     or {DEFAULT_STEPS} steps. An explicit step budget runs for that budget."
                );
                return Ok(());
            }
            "--save" => {
                save_path = PathBuf::from(args.next().ok_or("--save requires a path")?);
            }
            "--log" => {
                log_path = Some(PathBuf::from(args.next().ok_or("--log requires a path")?));
            }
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
    let mut log = log_path
        .as_ref()
        .map(|path| {
            open_log(path, cfg)
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
        })
        .transpose()?;

    let mut terminal = ratatui::try_init()?;
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx): (Sender<Msg>, Receiver<Msg>) = mpsc::channel();
    let worker = {
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let res = train(cfg, stop_at_goal, &save_path, &tx, &stop);
            let _ = tx.send(match res {
                Ok(end) => Msg::Done(end),
                Err(e) => Msg::Failed(e),
            });
        })
    };

    let mut app = App::default();
    let result = (|| -> io::Result<()> {
        loop {
            drain_messages(&rx, &mut app, &mut log)?;
            terminal.draw(|f| draw(f, &app, &cfg))?;
            if event::poll(Duration::from_millis(100))?
                && let Event::Key(k) = event::read()?
                && (matches!(k.code, KeyCode::Char('q') | KeyCode::Esc)
                    || (k.code == KeyCode::Char('c')
                        && k.modifiers.contains(KeyModifiers::CONTROL)))
            {
                if app.end.is_some() || app.error.is_some() || stop.load(Ordering::Relaxed) {
                    return Ok(());
                }
                stop.store(true, Ordering::Relaxed);
            }
        }
    })();
    ratatui::restore();
    stop.store(true, Ordering::Relaxed);
    let _ = worker.join();
    result?;
    drain_messages(&rx, &mut app, &mut log)?;

    if let Some(e) = app.error {
        return Err(e.into());
    }
    if let Some(s) = app.last {
        let last_score = s
            .stats
            .episodes
            .map_or_else(|| "-".into(), |ep| format!("{:.1}", ep.mean_len));
        println!(
            "trained {} steps in {} | last score {last_score} | best {:.1} | {} steps/s",
            human(s.steps as f64),
            duration(s.uptime),
            app.best_len,
            human(s.sps)
        );
    }
    if let Some(path) = &app.saved {
        println!(
            "saved policy to {} | watch it: cargo run --release -p operant --example watch -- {}",
            path.display(),
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    #[test]
    fn series_history_stays_bounded_and_ordered() {
        let mut s = Series::default();
        for i in 0..100_000 {
            s.push(f64::from(i), f64::from(i % 7));
        }
        assert!(s.raw.len() < HISTORY_CAP && s.raw.len() == s.ema.len());
        assert!(s.raw.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(s.raw.last().map(|p| p.0), Some(99_999.0));
        s.push(1.0, f64::NAN);
        assert_eq!(s.raw.last().map(|p| p.1), Some(f64::from(99_999 % 7)));
    }

    #[test]
    fn dashboard_renders_startup_metrics_and_errors() {
        let cfg = PpoConfig::default();
        let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
        let mut app = App::default();
        let mut render = |app: &App| -> String {
            terminal.draw(|f| draw(f, app, &cfg)).unwrap();
            terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .map(|c| c.symbol())
                .collect()
        };
        assert!(render(&app).contains("Compiling CUDA kernels"));
        app.apply(Msg::Tick(Snap {
            iter: 1,
            steps: 131_072,
            uptime: 0.5,
            sps: 1_000_000.0,
            stats: PpoStats {
                episodes: Some(operant::ppo::EpisodeStats {
                    count: 10,
                    mean_len: 12.0,
                    mean_return: 11.0,
                }),
                ..PpoStats::default()
            },
        }));
        let frame = render(&app);
        assert!(frame.contains("Mean episode reward") && frame.contains("Policy loss"));
        assert_eq!(app.reward.raw, [(131_072.0, 11.0)]);
        app.apply(Msg::Failed("CUDA device error".into()));
        assert!(render(&app).contains("Training error: CUDA device error"));
    }
}
