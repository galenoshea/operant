//! Dashboard state, bounded time-series history, and interactive navigation controls.

use std::collections::BTreeMap;
use std::time::Instant;

use operant::metrics::PpoStats;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// Maximum points retained per series before pairwise downsampling keeps memory O(1).
const HISTORY_CAP: usize = 512;
const EMA_ALPHA: f64 = 0.20;

/// Active dashboard view tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    /// General line plots (return, length/SPS, reward dissection, PPO/metrics) + KPI summary.
    #[default]
    Overview,
    /// Structured tabular breakdown of global metrics and every `SlotTag` axis.
    Tables,
    /// Multi-line comparison plots slicing any metric across all labels of a `SlotTag` axis.
    Compare,
    /// Deep PPO health diagnostics (explained variance, KL, clip frac, losses) and action curves.
    Ppo,
}

impl Tab {
    /// All tabs in display order.
    pub const ALL: [Self; 4] = [Self::Overview, Self::Tables, Self::Compare, Self::Ppo];

    /// Short tab title shown in the header bar.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Overview => "1 Overview",
            Self::Tables => "2 Tables",
            Self::Compare => "3 Compare",
            Self::Ppo => "4 PPO & Actions",
        }
    }

    /// Index in `Self::ALL`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Overview => 0,
            Self::Tables => 1,
            Self::Compare => 2,
            Self::Ppo => 3,
        }
    }

    /// Next tab (wraps around).
    #[must_use]
    pub const fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    /// Previous tab (wraps around).
    #[must_use]
    pub const fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

/// Lifecycle phase of the supervised training run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunPhase {
    /// Initializing environment, JIT-compiling kernels, or capturing CUDA graphs.
    Setup(String),
    /// Actively training and receiving telemetry.
    Running,
    /// User requested graceful stop; waiting for the training closure to save and exit.
    Stopping,
    /// Training completed cleanly.
    Done,
    /// Training failed with an error message.
    Error(String),
}

/// Bounded time-series keeping raw and EMA-smoothed `(x, y)` points.
#[derive(Clone, Debug, Default)]
pub struct Series {
    pub raw: Vec<(f64, f64)>,
    pub ema: Vec<(f64, f64)>,
    pub last: Option<f64>,
    pub prev: Option<f64>,
    pub ema_last: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl Series {
    /// Appends `(x, y)` if `y` is finite, updating EMA and min/max bounds.
    pub fn push(&mut self, x: f64, y: f64) {
        if !y.is_finite() {
            return;
        }
        self.prev = self.last;
        self.last = Some(y);
        let e = self
            .ema_last
            .map_or(y, |prev| prev + EMA_ALPHA * (y - prev));
        self.ema_last = Some(e);
        self.min = Some(self.min.map_or(y, |m| m.min(y)));
        self.max = Some(self.max.map_or(y, |m| m.max(y)));
        self.raw.push((x, y));
        self.ema.push((x, e));
        if self.raw.len() >= HISTORY_CAP {
            halve(&mut self.raw);
            halve(&mut self.ema);
        }
    }

    /// Returns the change between the latest two samples (`None` if fewer than 2 samples exist).
    #[must_use]
    pub fn delta(&self) -> Option<f64> {
        Some(self.last? - self.prev?)
    }

    /// Returns either the EMA or raw points slice depending on `use_ema`.
    #[must_use]
    pub fn points(&self, use_ema: bool) -> &[(f64, f64)] {
        if use_ema { &self.ema } else { &self.raw }
    }
}

fn halve(v: &mut Vec<(f64, f64)>) {
    *v = v
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| (b.0, 0.5 * (a.1 + b.1)))
        .collect();
}

/// Action returned by [`Dashboard::handle_key`] to tell the event loop whether to request stop or exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyAction {
    /// Handled internally (tab switch, axis/metric/sort toggle, etc.) or ignored.
    None,
    /// User pressed quit while training is still running: signal `should_stop()` gracefully.
    RequestStop,
    /// User pressed quit after completion/error (or pressed quit a second time): exit UI now.
    ExitNow,
}

/// Per-group history for one `(axis, label)` pair.
#[derive(Clone, Debug, Default)]
pub struct GroupHistory {
    pub ep_return: Series,
    pub ep_len: Series,
    pub metrics: BTreeMap<String, Series>,
}

/// Per-axis history preserving declaration order of group labels.
#[derive(Clone, Debug, Default)]
pub struct AxisHistory {
    pub axis: String,
    pub labels: Vec<String>,
    pub groups: BTreeMap<String, GroupHistory>,
}

/// Stateful model driving the interactive Operant training TUI.
#[derive(Clone, Debug)]
pub struct Dashboard {
    pub title: String,
    pub subtitle: Option<String>,
    pub gpu: String,
    pub total_steps: Option<u64>,
    pub setup_secs: Option<f64>,
    pub started_at: Instant,
    pub finished_secs: Option<f64>,
    pub phase: RunPhase,
    pub notes: Vec<String>,

    pub tab: Tab,
    pub use_ema: bool,
    pub selected_axis: usize,
    pub selected_metric: usize,
    pub table_sort_col: usize,

    pub last: Option<PpoStats>,
    pub total_episodes: u64,
    pub best_return: Option<f64>,
    pub peak_sps: f64,

    // Global time-series
    pub ep_return: Series,
    pub ep_len: Series,
    pub sps: Series,
    pub policy_loss: Series,
    pub value_loss: Series,
    pub entropy: Series,
    pub approx_kl: Series,
    pub clip_frac: Series,
    pub explained_var: Series,
    pub lr: Series,

    // Ordered custom metric names and time-series
    pub metric_order: Vec<String>,
    pub metrics: BTreeMap<String, Series>,

    // Action share time-series
    pub action_labels: Vec<String>,
    pub action_series: Vec<Series>,

    // Multi-axis tag histories (in declaration order)
    pub axes: Vec<AxisHistory>,
}

impl Dashboard {
    /// Creates a new dashboard state in [`RunPhase::Setup`].
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            gpu: String::new(),
            total_steps: None,
            setup_secs: None,
            started_at: Instant::now(),
            finished_secs: None,
            phase: RunPhase::Setup("Initializing training...".into()),
            notes: Vec::new(),
            tab: Tab::Overview,
            use_ema: true,
            selected_axis: 0,
            selected_metric: 0,
            table_sort_col: 0,
            last: None,
            total_episodes: 0,
            best_return: None,
            peak_sps: 0.0,
            ep_return: Series::default(),
            ep_len: Series::default(),
            sps: Series::default(),
            policy_loss: Series::default(),
            value_loss: Series::default(),
            entropy: Series::default(),
            approx_kl: Series::default(),
            clip_frac: Series::default(),
            explained_var: Series::default(),
            lr: Series::default(),
            metric_order: Vec::new(),
            metrics: BTreeMap::new(),
            action_labels: Vec::new(),
            action_series: Vec::new(),
            axes: Vec::new(),
        }
    }

    /// Updates the status text shown during setup or evaluation.
    pub fn set_status(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        if matches!(self.phase, RunPhase::Setup(_)) {
            self.phase = RunPhase::Setup(msg);
        } else {
            self.push_note(msg);
        }
    }

    /// Marks kernel/graph setup complete and starts the training clock.
    pub fn mark_ready(&mut self, gpu: impl Into<String>, setup_secs: f64) {
        self.gpu = gpu.into();
        self.setup_secs = Some(setup_secs);
        self.started_at = Instant::now();
        if matches!(self.phase, RunPhase::Setup(_)) {
            self.phase = RunPhase::Running;
        }
    }

    /// Appends a status/telemetry note (keeps the last 4 notes).
    pub fn push_note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
        if self.notes.len() > 4 {
            self.notes.remove(0);
        }
    }

    /// Marks training as finished cleanly.
    pub fn mark_done(&mut self) {
        if self.finished_secs.is_none() {
            self.finished_secs = Some(self.started_at.elapsed().as_secs_f64());
        }
        self.phase = RunPhase::Done;
    }

    /// Marks training as failed with `err`.
    pub fn mark_error(&mut self, err: impl Into<String>) {
        if self.finished_secs.is_none() {
            self.finished_secs = Some(self.started_at.elapsed().as_secs_f64());
        }
        self.phase = RunPhase::Error(err.into());
    }

    /// Elapsed training time in seconds (frozen once finished).
    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        self.finished_secs
            .unwrap_or_else(|| self.started_at.elapsed().as_secs_f64())
    }

    /// Ingests one [`PpoStats`] snapshot and updates all global, metric, action, and per-tag series.
    pub fn apply_stats(&mut self, stats: PpoStats) {
        if matches!(self.phase, RunPhase::Setup(_)) {
            self.phase = RunPhase::Running;
            self.started_at = Instant::now();
        }
        let x = stats.total_steps as f64;
        if let Some(ep) = stats.episodes {
            self.total_episodes = self.total_episodes.saturating_add(ep.count);
            let ret = f64::from(ep.mean_return);
            if ret.is_finite() {
                self.best_return = Some(self.best_return.map_or(ret, |b| b.max(ret)));
            }
            self.ep_return.push(x, ret);
            self.ep_len.push(x, f64::from(ep.mean_len));
        }
        if stats.sps > 0.0 && stats.sps.is_finite() {
            self.peak_sps = self.peak_sps.max(stats.sps);
            self.sps.push(x, stats.sps);
        }
        self.policy_loss.push(x, f64::from(stats.policy_loss));
        self.value_loss.push(x, f64::from(stats.value_loss));
        self.entropy.push(x, f64::from(stats.entropy));
        self.approx_kl.push(x, f64::from(stats.approx_kl));
        self.clip_frac.push(x, f64::from(stats.clip_frac) * 100.0);
        self.explained_var.push(x, f64::from(stats.explained_var));
        self.lr.push(x, f64::from(stats.lr));

        for m in &stats.metrics {
            if !self.metrics.contains_key(&m.name) {
                self.metric_order.push(m.name.clone());
            }
            self.metrics
                .entry(m.name.clone())
                .or_default()
                .push(x, f64::from(m.value));
        }

        if !stats.action_dist.is_empty() {
            if self.action_series.len() != stats.action_dist.len() {
                self.action_labels = (0..stats.action_dist.len())
                    .map(|i| stats.action_label(i))
                    .collect();
                self.action_series = vec![Series::default(); stats.action_dist.len()];
            }
            for (idx, &frac) in stats.action_dist.iter().enumerate() {
                self.action_series[idx].push(x, f64::from(frac) * 100.0);
            }
        }

        for ax in &stats.tags {
            let ax_idx = match self.axes.iter().position(|a| a.axis == ax.axis) {
                Some(idx) => idx,
                None => {
                    self.axes.push(AxisHistory {
                        axis: ax.axis.clone(),
                        labels: Vec::new(),
                        groups: BTreeMap::new(),
                    });
                    self.axes.len() - 1
                }
            };
            let ax_entry = &mut self.axes[ax_idx];
            for g in &ax.groups {
                if !ax_entry.groups.contains_key(&g.label) {
                    ax_entry.labels.push(g.label.clone());
                }
                let gh = ax_entry.groups.entry(g.label.clone()).or_default();
                if let Some(ep) = g.episodes {
                    gh.ep_return.push(x, f64::from(ep.mean_return));
                    gh.ep_len.push(x, f64::from(ep.mean_len));
                }
                for mv in &g.metrics {
                    gh.metrics
                        .entry(mv.name.clone())
                        .or_default()
                        .push(x, f64::from(mv.value));
                }
            }
        }

        self.last = Some(stats);
    }

    /// Metric keys available in the `Compare` tab: `["ep_ret", "ep_len", <custom metrics...>]`.
    #[must_use]
    pub fn compare_metric_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(2 + self.metric_order.len());
        out.push("ep_ret".into());
        out.push("ep_len".into());
        out.extend(self.metric_order.iter().cloned());
        out
    }

    /// Handles a keyboard event and returns whether to request a stop or exit immediately.
    pub fn handle_key(&mut self, key: KeyEvent) -> KeyAction {
        if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return match self.phase {
                RunPhase::Done | RunPhase::Error(_) | RunPhase::Stopping => KeyAction::ExitNow,
                RunPhase::Setup(_) | RunPhase::Running => {
                    self.phase = RunPhase::Stopping;
                    KeyAction::RequestStop
                }
            };
        }

        match key.code {
            KeyCode::Char('1') => self.tab = Tab::Overview,
            KeyCode::Char('2') => self.tab = Tab::Tables,
            KeyCode::Char('3') => self.tab = Tab::Compare,
            KeyCode::Char('4') => self.tab = Tab::Ppo,
            KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => self.tab = self.tab.next(),
            KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => self.tab = self.tab.prev(),
            KeyCode::Char('e') => self.use_ema = !self.use_ema,
            KeyCode::Char('a') => {
                if !self.axes.is_empty() {
                    self.selected_axis = (self.selected_axis + 1) % self.axes.len();
                }
            }
            KeyCode::Char('m') => {
                let count = self.compare_metric_names().len();
                if count > 0 {
                    self.selected_metric = (self.selected_metric + 1) % count;
                }
            }
            KeyCode::Char('s') => {
                // 0 = declaration order, 1 = ep_ret desc, 2 = ep_len desc, 3.. = custom metric desc
                let cols = 3 + self.metric_order.len();
                self.table_sort_col = (self.table_sort_col + 1) % cols;
            }
            _ => {}
        }
        KeyAction::None
    }
}
