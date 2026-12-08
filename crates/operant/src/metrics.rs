//! Domain-defined GPU metrics, static multi-axis slot tags, and rich training snapshots.
//!
//! All types in this module are pure Rust with zero CUDA or external dependencies so host-side
//! reporters, log writers, and analysis tools work identically with `default-features = false`.

use crate::{Error, Result};

/// Maximum number of custom GPU environment metric channels supported per [`crate::env::Env`].
pub const MAX_METRICS: usize = 16;

/// Returns the power-of-two padded column width (`0`, `1`, `2`, `4`, `8`, or `16`) for `count`
/// custom environment metrics.
#[must_use]
pub const fn metric_stride(count: usize) -> usize {
    if count == 0 {
        0
    } else {
        count.next_power_of_two()
    }
}

/// How a custom per-step environment metric is aggregated over each completed episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetricAgg {
    /// Summed across steps of each episode and reported as the mean episode sum
    /// (e.g. reward components, overtakes, collisions, laps completed).
    Sum,
    /// Summed across steps of each episode and divided by completed episode length to report
    /// the per-step mean (e.g. average speed, throttle, slipstream ratio).
    Mean,
}

/// Static descriptor for one custom GPU environment metric channel written into `StepIo::metrics`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricSpec {
    /// Short metric name (e.g. `"speed_mps"`, `"rew_overtake"`, `"collisions"`).
    pub name: &'static str,
    /// Episode aggregation rule ([`MetricAgg::Sum`] or [`MetricAgg::Mean`]).
    pub agg: MetricAgg,
    /// Optional default reward weight.
    ///
    /// When any channel in an environment's `EnvSpec` sets `reward_weight` (via
    /// [`Self::reward`] or [`Self::reward_mean`]), Operant computes
    /// `StepIo::rewards[i] = sum_k StepIo::metrics[i, k] * weight[i, k]` on the GPU immediately
    /// after `Env::record_step`. Diagnostic-only channels (`None`) have weight `0.0`.
    pub reward_weight: Option<f32>,
}

impl MetricSpec {
    /// Declares a diagnostic metric summed over each episode and reported as the mean episode sum.
    #[must_use]
    pub const fn sum(name: &'static str) -> Self {
        Self {
            name,
            agg: MetricAgg::Sum,
            reward_weight: None,
        }
    }

    /// Declares a diagnostic metric averaged per step across completed episodes.
    #[must_use]
    pub const fn mean(name: &'static str) -> Self {
        Self {
            name,
            agg: MetricAgg::Mean,
            reward_weight: None,
        }
    }

    /// Declares a weighted reward term summed over each episode (`MetricAgg::Sum`) with
    /// initial weight `default_weight` (updatable live via `Ppo::set_reward_weights`).
    #[must_use]
    pub const fn reward(name: &'static str, default_weight: f32) -> Self {
        Self {
            name,
            agg: MetricAgg::Sum,
            reward_weight: Some(default_weight),
        }
    }

    /// Declares a weighted reward term reported as a per-step mean (`MetricAgg::Mean`) with
    /// initial per-step weight `default_weight` (updatable live via `Ppo::set_reward_weights`).
    #[must_use]
    pub const fn reward_mean(name: &'static str, default_weight: f32) -> Self {
        Self {
            name,
            agg: MetricAgg::Mean,
            reward_weight: Some(default_weight),
        }
    }

    /// Returns `true` when this channel participates in GPU weighted reward combination.
    #[must_use]
    pub const fn is_reward_term(&self) -> bool {
        self.reward_weight.is_some()
    }
}

/// Static grouping axis over environment slots used to slice episode stats and custom metrics.
///
/// For example, a multi-track self-play racing environment can attach both:
/// - axis `"map"` with labels `["alpine", "monza", "neon", "redrock"]`, and
/// - axis `"role"` with labels `["defender", "hunter", "diver", "closer"]`.
///
/// Aggregation runs on the host only when `read_stats()` is called, adding zero GPU hot-path cost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotTag {
    /// Axis name (e.g. `"map"`, `"role"`, `"curriculum"`).
    pub axis: String,
    /// Human-readable group labels indexed by `slot_ids`.
    pub labels: Vec<String>,
    /// Group label index (`0..labels.len()`) for each environment slot (`0..num_envs`).
    pub slot_ids: Vec<u16>,
}

impl SlotTag {
    /// Constructs a [`SlotTag`] from any string-like axis and label sequence.
    #[must_use]
    pub fn new(
        axis: impl Into<String>,
        labels: impl IntoIterator<Item = impl Into<String>>,
        slot_ids: Vec<u16>,
    ) -> Self {
        Self {
            axis: axis.into(),
            labels: labels.into_iter().map(Into::into).collect(),
            slot_ids,
        }
    }

    /// Validates that `axis` and `labels` are non-empty, `slot_ids.len() == num_envs`,
    /// and every slot ID indexes a valid label.
    pub fn validate(&self, num_envs: usize) -> Result<()> {
        if self.axis.is_empty() {
            return Err(Error::Config("SlotTag axis name must not be empty".into()));
        }
        if self.labels.is_empty() {
            return Err(Error::Config(format!(
                "SlotTag '{}' must declare at least one label",
                self.axis
            )));
        }
        if self.labels.iter().any(String::is_empty) {
            return Err(Error::Config(format!(
                "SlotTag '{}' contains an empty label",
                self.axis
            )));
        }
        if self.slot_ids.len() != num_envs {
            return Err(Error::Config(format!(
                "SlotTag '{}' has {} slot_ids, expected {num_envs}",
                self.axis,
                self.slot_ids.len()
            )));
        }
        let max_id = self.labels.len();
        if let Some((slot, &id)) = self
            .slot_ids
            .iter()
            .enumerate()
            .find(|&(_, &id)| usize::from(id) >= max_id)
        {
            return Err(Error::Config(format!(
                "SlotTag '{}' slot {slot} has label id {id}, but only {max_id} labels exist",
                self.axis
            )));
        }
        Ok(())
    }
}

/// Completed-episode summary over episodes finished since the previous `read_stats()` call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodeStats {
    /// Number of episodes completed in this window.
    pub count: u64,
    /// Mean completed episode length in environment steps.
    pub mean_len: f32,
    /// Mean completed undiscounted episode return.
    pub mean_return: f32,
}

/// Aggregated value of one custom environment metric over completed episodes in the window.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricValue {
    /// Metric name from [`MetricSpec::name`].
    pub name: String,
    /// Aggregation rule from [`MetricSpec::agg`].
    pub agg: MetricAgg,
    /// Mean episode sum ([`MetricAgg::Sum`]) or per-step mean ([`MetricAgg::Mean`]).
    pub value: f32,
}

/// Completed-episode and custom-metric summary for one label on a [`TagAxisStats`] axis.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TagGroupStats {
    /// Group label name (e.g. `"alpine"`, `"defender"`).
    pub label: String,
    /// Episode summary for slots in this group (`None` if no episodes finished in this window).
    pub episodes: Option<EpisodeStats>,
    /// Custom environment metrics for slots in this group (empty if none declared or no episodes finished).
    pub metrics: Vec<MetricValue>,
}

impl TagGroupStats {
    /// Looks up a custom metric value by name.
    #[must_use]
    pub fn metric(&self, name: &str) -> Option<f32> {
        self.metrics
            .iter()
            .find(|m| m.name == name)
            .map(|m| m.value)
    }
}

/// Per-group breakdown along a single [`SlotTag`] axis.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TagAxisStats {
    /// Axis name (e.g. `"map"`, `"role"`).
    pub axis: String,
    /// One entry per group label, in declaration order.
    pub groups: Vec<TagGroupStats>,
}

impl TagAxisStats {
    /// Looks up a group by label name.
    #[must_use]
    pub fn group(&self, label: &str) -> Option<&TagGroupStats> {
        self.groups.iter().find(|g| g.label == label)
    }
}

/// Complete training snapshot returned by `Ppo::read_stats()`.
///
/// Includes PPO diagnostics (`policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_frac`,
/// `explained_var`), throughput (`sps`, `lr`), live action distribution (`action_dist`),
/// completed-episode summaries (`episodes`), domain-defined GPU metrics (`metrics`), and
/// arbitrary multi-axis tag breakdowns (`tags`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PpoStats {
    /// Completed training iterations so far.
    pub iter: usize,
    /// Total environment steps executed so far (`iter * agents * horizon`).
    pub total_steps: u64,
    /// Throughput in environment steps per second since the previous `read_stats` (or trainer creation).
    pub sps: f64,
    /// Learning rate applied on the most recent iteration.
    pub lr: f32,
    /// `Some` when at least one episode completed since the previous `read_stats`; `None` otherwise.
    pub episodes: Option<EpisodeStats>,
    /// Policy loss of the last minibatch.
    pub policy_loss: f32,
    /// Value loss of the last minibatch.
    pub value_loss: f32,
    /// Policy entropy of the last minibatch.
    pub entropy: f32,
    /// Approximate KL divergence of the last minibatch.
    pub approx_kl: f32,
    /// Fraction of policy probability ratios clipped in the last minibatch (`0.0..=1.0`).
    pub clip_frac: f32,
    /// Critic explained variance `1 - Var(ret - v) / Var(ret)` on the last minibatch (`<= 1.0`).
    pub explained_var: f32,
    /// Optional human-readable names for discrete actions `0..n_actions`.
    pub action_names: Vec<String>,
    /// Empirical fraction of agents choosing each discrete action (`len == n_actions`).
    pub action_dist: Vec<f32>,
    /// Global custom environment metrics over completed episodes in this window.
    pub metrics: Vec<MetricValue>,
    /// Per-axis breakdowns for every [`SlotTag`] declared by the environment.
    pub tags: Vec<TagAxisStats>,
}

impl PpoStats {
    /// Looks up a global custom metric value by name.
    #[must_use]
    pub fn metric(&self, name: &str) -> Option<f32> {
        self.metrics
            .iter()
            .find(|m| m.name == name)
            .map(|m| m.value)
    }

    /// Looks up a tag axis breakdown by axis name.
    #[must_use]
    pub fn tag(&self, axis: &str) -> Option<&TagAxisStats> {
        self.tags.iter().find(|t| t.axis == axis)
    }

    /// Returns the display label for action index `idx`, falling back to `"a{idx}"`.
    #[must_use]
    pub fn action_label(&self, idx: usize) -> String {
        self.action_names
            .get(idx)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("a{idx}"))
    }

    /// Flattens every scalar in this snapshot into `(slash_key, value)` pairs.
    ///
    /// Designed for forwarding to external experiment trackers (W&B, TensorBoard, MLflow,
    /// Prometheus, CSV) with zero dependencies inside `operant`.
    ///
    /// Key schema:
    /// - `perf/sps`, `perf/lr`
    /// - `ppo/policy_loss`, `ppo/value_loss`, `ppo/entropy`, `ppo/approx_kl`,
    ///   `ppo/clip_frac`, `ppo/explained_var`
    /// - `ep/count`, `ep/mean_len`, `ep/mean_return` (when `episodes` is `Some`)
    /// - `action/<name_or_a{i}>`
    /// - `metric/<name>`
    /// - `tag/<axis>/<label>/ep/{count,mean_len,mean_return}`
    /// - `tag/<axis>/<label>/metric/<name>`
    #[must_use]
    pub fn flat_scalars(&self) -> Vec<(String, f64)> {
        let mut out = Vec::with_capacity(
            12 + self.action_dist.len() + self.metrics.len() + self.tags.len() * 8,
        );
        out.push(("perf/sps".into(), self.sps));
        out.push(("perf/lr".into(), f64::from(self.lr)));
        out.push(("ppo/policy_loss".into(), f64::from(self.policy_loss)));
        out.push(("ppo/value_loss".into(), f64::from(self.value_loss)));
        out.push(("ppo/entropy".into(), f64::from(self.entropy)));
        out.push(("ppo/approx_kl".into(), f64::from(self.approx_kl)));
        out.push(("ppo/clip_frac".into(), f64::from(self.clip_frac)));
        out.push(("ppo/explained_var".into(), f64::from(self.explained_var)));
        if let Some(ep) = self.episodes {
            out.push(("ep/count".into(), ep.count as f64));
            out.push(("ep/mean_len".into(), f64::from(ep.mean_len)));
            out.push(("ep/mean_return".into(), f64::from(ep.mean_return)));
        }
        for (idx, &frac) in self.action_dist.iter().enumerate() {
            out.push((
                format!("action/{}", self.action_label(idx)),
                f64::from(frac),
            ));
        }
        for m in &self.metrics {
            out.push((format!("metric/{}", m.name), f64::from(m.value)));
        }
        for axis in &self.tags {
            for g in &axis.groups {
                if let Some(ep) = g.episodes {
                    out.push((
                        format!("tag/{}/{}/ep/count", axis.axis, g.label),
                        ep.count as f64,
                    ));
                    out.push((
                        format!("tag/{}/{}/ep/mean_len", axis.axis, g.label),
                        f64::from(ep.mean_len),
                    ));
                    out.push((
                        format!("tag/{}/{}/ep/mean_return", axis.axis, g.label),
                        f64::from(ep.mean_return),
                    ));
                }
                for m in &g.metrics {
                    out.push((
                        format!("tag/{}/{}/metric/{}", axis.axis, g.label, m.name),
                        f64::from(m.value),
                    ));
                }
            }
        }
        out
    }
}
