//! Live interactive `ratatui` training dashboard (`Overview`, `Tables`, `Compare`, `PPO & Actions`).

pub mod state;
pub mod ui;

use std::io::{self, IsTerminal};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use operant::metrics::PpoStats;
use operant::{Error, Result};
use ratatui::crossterm::event::{self, Event};

use crate::sinks::{ConsoleReporter, RunSink};
pub use crate::tui::state::{Dashboard, KeyAction, RunPhase, Series, Tab};

/// Configuration for [`run`].
#[derive(Clone, Debug)]
pub struct TuiConfig {
    /// Run title shown in the dashboard header (e.g. `"rlcing — 4-Car Pack Self-Play"`).
    pub title: String,
    /// Optional subtitle shown alongside the title (e.g. architecture / batch size summary).
    pub subtitle: Option<String>,
    /// Expected total environment steps (drives the progress gauge and ETA).
    pub total_steps: Option<u64>,
    /// If `true`, exits the TUI immediately after training finishes instead of waiting for `q`.
    pub exit_on_complete: bool,
    /// UI refresh poll interval (default `50 ms` = 20 Hz).
    pub poll_interval: Duration,
}

impl TuiConfig {
    /// Creates a new [`TuiConfig`] with sensible defaults.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            total_steps: None,
            exit_on_complete: false,
            poll_interval: Duration::from_millis(50),
        }
    }

    /// Sets an optional subtitle shown in the dashboard header.
    #[must_use]
    pub fn subtitle(mut self, subtitle: impl Into<String>) -> Self {
        self.subtitle = Some(subtitle.into());
        self
    }

    /// Sets the target step budget used for the progress gauge and ETA calculation.
    #[must_use]
    pub fn total_steps(mut self, steps: u64) -> Self {
        self.total_steps = Some(steps);
        self
    }

    /// Controls whether the dashboard closes automatically when training finishes (default `false`).
    #[must_use]
    pub fn exit_on_complete(mut self, exit: bool) -> Self {
        self.exit_on_complete = exit;
        self
    }
}

#[derive(Debug)]
enum UiMsg {
    Status(String),
    Ready {
        gpu: String,
        setup_secs: f64,
    },
    Note(String),
    Stats(Box<PpoStats>),
    #[cfg(feature = "cuda")]
    Budget(u64),
    Done,
    Error(String),
}

enum ContextMode {
    Interactive {
        tx: Sender<UiMsg>,
        stop: Arc<AtomicBool>,
    },
    Headless {
        title: String,
    },
}

/// Handle passed into the training closure by [`run`].
pub struct TuiContext {
    mode: ContextMode,
}

impl TuiContext {
    /// Updates the startup/status message (e.g., `"Compiling cuTile kernels..."`).
    pub fn status(&self, msg: impl Into<String>) {
        let msg = msg.into();
        match &self.mode {
            ContextMode::Interactive { tx, .. } => {
                let _ = tx.send(UiMsg::Status(msg));
            }
            ContextMode::Headless { .. } => eprintln!("{msg}"),
        }
    }

    /// Marks kernel/graph setup complete with the GPU name and elapsed setup duration.
    pub fn ready(&self, gpu: impl Into<String>, setup_secs: f64) {
        let gpu = gpu.into();
        match &self.mode {
            ContextMode::Interactive { tx, .. } => {
                let _ = tx.send(UiMsg::Ready { gpu, setup_secs });
            }
            ContextMode::Headless { .. } => {
                eprintln!("Ready on {gpu} in {setup_secs:.2}s");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn set_total_steps(&self, steps: u64) {
        if let ContextMode::Interactive { tx, .. } = &self.mode {
            let _ = tx.send(UiMsg::Budget(steps));
        }
    }

    /// Posts a brief informational note to the dashboard (e.g., checkpoint or report path).
    pub fn note(&self, msg: impl Into<String>) {
        let msg = msg.into();
        match &self.mode {
            ContextMode::Interactive { tx, .. } => {
                let _ = tx.send(UiMsg::Note(msg));
            }
            ContextMode::Headless { .. } => eprintln!("{msg}"),
        }
    }

    /// Returns `true` once the user pressed `q` / `Esc` / `Ctrl-C` to stop training early.
    #[must_use]
    pub fn should_stop(&self) -> bool {
        match &self.mode {
            ContextMode::Interactive { stop, .. } => stop.load(Ordering::Relaxed),
            ContextMode::Headless { .. } => false,
        }
    }

    /// Returns a [`RunSink`] that streams [`PpoStats`] to the live TUI (or falls back to
    /// [`ConsoleReporter::stdout`] when running headless / non-TTY).
    #[must_use]
    pub fn sink(&self) -> TuiSink {
        let inner = match &self.mode {
            ContextMode::Interactive { tx, .. } => TuiSinkInner::Interactive(tx.clone()),
            ContextMode::Headless { title } => TuiSinkInner::Headless(
                ConsoleReporter::stdout()
                    .with_title(title.clone())
                    .with_max_tag_metrics(8),
            ),
        };
        TuiSink { inner }
    }
}

enum TuiSinkInner {
    Interactive(Sender<UiMsg>),
    Headless(ConsoleReporter<io::Stdout>),
}

/// [`RunSink`] feeding snapshots into the live [`tui`](crate::tui) dashboard.
pub struct TuiSink {
    inner: TuiSinkInner,
}

impl RunSink for TuiSink {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        match &mut self.inner {
            TuiSinkInner::Interactive(tx) => {
                let _ = tx.send(UiMsg::Stats(Box::new(stats.clone())));
                Ok(())
            }
            TuiSinkInner::Headless(console) => console.log(stats),
        }
    }

    fn finish(&mut self) -> Result<()> {
        match &mut self.inner {
            TuiSinkInner::Interactive(_) => Ok(()),
            TuiSinkInner::Headless(console) => console.finish(),
        }
    }
}

/// RAII guard guaranteeing `ratatui::restore()` runs even on early return or panic.
struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        ratatui::restore();
    }
}

/// Runs `train_fn` inside an interactive `ratatui` dashboard (or falls back cleanly to
/// [`ConsoleReporter`] when `stdout` is not a TTY).
///
/// The training closure executes on a scoped worker thread while the main thread renders the
/// dashboard at up to 20 Hz and handles keyboard navigation (`1–4`, `←/→`, `Tab`, `a`, `m`,
/// `s`, `e`, `q`). Pressing `q` sets [`TuiContext::should_stop`] so the trainer can finish its
/// current step and save checkpoints cleanly.
pub fn run<T, F>(cfg: TuiConfig, train_fn: F) -> Result<T>
where
    T: Send,
    F: FnOnce(&TuiContext) -> Result<T> + Send,
{
    if !io::stdout().is_terminal() {
        let ctx = TuiContext {
            mode: ContextMode::Headless {
                title: cfg.title.clone(),
            },
        };
        return train_fn(&ctx);
    }

    let mut terminal = ratatui::try_init()?;
    let _guard = TerminalGuard;

    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx): (Sender<UiMsg>, Receiver<UiMsg>) = mpsc::channel();
    let mut dash = Dashboard::new(cfg.title);
    dash.subtitle = cfg.subtitle;
    dash.total_steps = cfg.total_steps;

    let train_result: Result<T> = thread::scope(|scope| {
        let worker_tx = tx.clone();
        let worker_stop = Arc::clone(&stop);
        let worker = scope.spawn(move || {
            let ctx = TuiContext {
                mode: ContextMode::Interactive {
                    tx: worker_tx.clone(),
                    stop: worker_stop,
                },
            };
            let res = train_fn(&ctx);
            match &res {
                Ok(_) => {
                    let _ = worker_tx.send(UiMsg::Done);
                }
                Err(e) => {
                    let _ = worker_tx.send(UiMsg::Error(e.to_string()));
                }
            }
            res
        });

        let mut ui_err: Option<Error> = None;
        loop {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    UiMsg::Status(s) => dash.set_status(s),
                    UiMsg::Ready { gpu, setup_secs } => dash.mark_ready(gpu, setup_secs),
                    #[cfg(feature = "cuda")]
                    UiMsg::Budget(steps) => dash.total_steps = Some(steps),
                    UiMsg::Note(n) => dash.push_note(n),
                    UiMsg::Stats(st) => dash.apply_stats(*st),
                    UiMsg::Done => dash.mark_done(),
                    UiMsg::Error(e) => dash.mark_error(e),
                }
            }

            if let Err(e) = terminal.draw(|f| ui::render(f, &dash)) {
                ui_err = Some(Error::Io(e));
                stop.store(true, Ordering::Relaxed);
                break;
            }

            if cfg.exit_on_complete && matches!(dash.phase, RunPhase::Done | RunPhase::Error(_)) {
                break;
            }

            match event::poll(cfg.poll_interval) {
                Ok(true) => match event::read() {
                    Ok(Event::Key(key)) => match dash.handle_key(key) {
                        KeyAction::None => {}
                        KeyAction::RequestStop => stop.store(true, Ordering::Relaxed),
                        KeyAction::ExitNow => {
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                    },
                    Ok(_) => {}
                    Err(e) => {
                        ui_err = Some(Error::Io(e));
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                },
                Ok(false) => {}
                Err(e) => {
                    ui_err = Some(Error::Io(e));
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }

        let worker_res = match worker.join() {
            Ok(r) => r,
            Err(_) => Err(Error::Config("training worker thread panicked".into())),
        };
        if let Some(e) = ui_err {
            return Err(e);
        }
        worker_res
    });

    train_result
}
