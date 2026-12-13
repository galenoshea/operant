//! Seeded evaluation and optional replay for immutable policy snapshots.

use std::num::NonZeroUsize;
use std::sync::Arc;

use operant::policy::{HostPolicy, PolicyWeights};
use operant::rng::Xoshiro256PlusPlus;
use operant::{Error, Result};

/// The policies exported from one training iteration or loaded for offline evaluation.
#[derive(Clone, Debug)]
pub struct PolicySnapshot {
    /// Evaluation and checkpoint identifier within this run.
    pub iteration: usize,
    /// Policy labels in the same order as the weights.
    pub labels: Arc<[String]>,
    /// Frozen policy weights, including any opponents.
    pub weights: Arc<[PolicyWeights]>,
}

/// Action selection used by an evaluation backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActionSelection {
    /// Choose the highest-scoring action.
    #[default]
    Greedy,
    /// Sample actions using independent, reproducible randomness.
    Stochastic {
        /// Base seed for the action RNG, separate from simulator seeds.
        seed: u64,
    },
}

impl ActionSelection {
    /// Selects a scalar discrete action, honoring the optional legal-action mask.
    pub fn categorical(
        self,
        policy: &mut HostPolicy,
        observation: &[f32],
        reset: bool,
        legal: Option<&[bool]>,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<u32> {
        let weights = policy.weights();
        let count = weights.n_actions.max(2);
        if weights.continuous_dims != 0
            || !weights.action_branches.is_empty()
            || count >= 16
            || legal.is_some_and(|mask| mask.len() != count)
        {
            return Err(Error::Config(
                "invalid scalar evaluation action space or mask".into(),
            ));
        }
        let mut logits = [0.0; 15];
        policy.forward_into(observation, &mut logits[..count], reset);
        let allowed = |index| legal.is_none_or(|mask| mask[index]);
        let mut choices = logits[..count]
            .iter()
            .enumerate()
            .filter(|&(index, _)| allowed(index));
        let Some((greedy, &max)) = choices.clone().max_by(|(_, x), (_, y)| x.total_cmp(y)) else {
            return Err(Error::Config("evaluation mask has no legal actions".into()));
        };
        if choices.clone().any(|(_, &logit)| !logit.is_finite()) {
            return Err(Error::Config("nonfinite evaluation action logit".into()));
        }
        if self == Self::Greedy {
            return Ok(greedy as u32);
        }
        let sum = choices.clone().map(|(_, &logit)| (logit - max).exp()).sum();
        let mut draw = rng.uniform_f32(0.0, sum);
        let last = choices
            .clone()
            .next_back()
            .map_or(greedy, |(index, _)| index);
        Ok(choices
            .find(|&(_, &logit)| {
                draw -= (logit - max).exp();
                draw < 0.0
            })
            .map_or(last, |(index, _)| index) as u32)
    }
}

/// Seeds and episode limits for one evaluation pass. Use separate validation and final test sets.
#[derive(Clone, Debug)]
pub struct EvaluationConfig {
    /// Simulator seeds in execution order.
    pub seeds: Vec<u64>,
    /// Maximum transitions per evaluation episode.
    pub max_steps: NonZeroUsize,
    /// Action selection recorded in the resulting report.
    pub actions: ActionSelection,
}

/// Inputs supplied to the backend when starting an independent episode.
#[derive(Clone, Copy, Debug)]
pub struct EpisodeConfig {
    /// Seed for initializing the simulator.
    pub seed: u64,
    /// Maximum transitions before an evaluator-imposed cutoff.
    pub max_steps: NonZeroUsize,
    /// Action selection for this episode.
    pub actions: ActionSelection,
    /// Derived seed for action sampling. Keep this stream separate from the simulator RNG.
    pub action_seed: u64,
}

/// Why an evaluation episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeEnd {
    /// The simulator reached a terminal state.
    Terminated,
    /// The simulator hit its own time limit.
    Truncated,
    /// The evaluator reached its step budget.
    StepLimit,
}

/// Optional score assigned to a named role or team.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupScore {
    /// Role or team name, as reported by the simulator.
    pub name: String,
    /// Episode score for the named group.
    pub score: f32,
}

/// Outcome of one independent episode.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeResult {
    /// Raw episode return.
    pub return_sum: f32,
    /// Number of transitions.
    pub steps: usize,
    /// Episode completion reason.
    pub end: EpisodeEnd,
    /// Per-role or per-team scores, if the simulator reports them.
    pub groups: Vec<GroupScore>,
    /// Whether the evaluated side won, if applicable.
    pub won: Option<bool>,
}

impl EpisodeResult {
    pub(crate) fn has_finite_scores(&self) -> bool {
        self.return_sum.is_finite() && self.groups.iter().all(|group| group.score.is_finite())
    }
}

/// Raw evaluation results for one snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationReport {
    /// The evaluated snapshot's iteration.
    pub iteration: usize,
    /// Action selection used by the evaluator.
    pub actions: ActionSelection,
    /// Maximum episode length used by the evaluator.
    pub max_steps: NonZeroUsize,
    /// Raw results indexed by the simulator seeds, in execution order.
    pub episodes: Vec<(u64, EpisodeResult)>,
}

impl EvaluationReport {
    /// Mean episode return.
    #[must_use]
    pub fn mean_return(&self) -> Option<f32> {
        (!self.episodes.is_empty()).then(|| {
            let total: f64 = self
                .episodes
                .iter()
                .map(|(_, ep)| f64::from(ep.return_sum))
                .sum();
            (total / self.episodes.len() as f64) as f32
        })
    }

    /// Win fraction among episodes reporting a win or loss.
    #[must_use]
    pub fn win_rate(&self) -> Option<f32> {
        let outcomes = self.episodes.iter().filter_map(|(_, ep)| ep.won);
        let count = outcomes.clone().count();
        (count > 0).then(|| outcomes.filter(|won| *won).count() as f32 / count as f32)
    }
}

/// A backend receives this callback only when the caller requests replay frames.
pub type FrameSink<'a, F> = dyn FnMut(F) -> Result<()> + 'a;
/// A replay consumer receives the simulator seed and each frame in episode order.
pub type ReplaySink<'a, F> = dyn FnMut(u64, F) -> Result<()> + 'a;

/// Runs one independent episode per seed using a CPU or GPU backend.
///
/// The backend resets simulator and policy state per episode and honors the step budget.
/// Frames are delivered inline when requested, allowing the consumer to stream or store them.
pub fn evaluate<F>(
    snapshot: &PolicySnapshot,
    config: &EvaluationConfig,
    mut run_episode: impl FnMut(
        &PolicySnapshot,
        EpisodeConfig,
        Option<&mut FrameSink<'_, F>>,
    ) -> Result<EpisodeResult>,
    mut replay: Option<&mut ReplaySink<'_, F>>,
) -> Result<EvaluationReport> {
    if snapshot.weights.is_empty() || snapshot.labels.len() != snapshot.weights.len() {
        return Err(Error::Config(
            "evaluation requires a label for each policy".into(),
        ));
    }
    if config.seeds.is_empty() {
        return Err(Error::Config(
            "evaluation requires at least one seed".into(),
        ));
    }
    let mut episodes = Vec::with_capacity(config.seeds.len());
    for &seed in &config.seeds {
        let action_seed = match config.actions {
            ActionSelection::Greedy => 0,
            ActionSelection::Stochastic { seed: policy_seed } => {
                Xoshiro256PlusPlus::seed_from_u64(policy_seed ^ seed).next_u64()
            }
        };
        let episode = EpisodeConfig {
            seed,
            max_steps: config.max_steps,
            actions: config.actions,
            action_seed,
        };
        let result = if let Some(sink) = &mut replay {
            run_episode(snapshot, episode, Some(&mut |frame| sink(seed, frame)))?
        } else {
            run_episode(snapshot, episode, None)?
        };
        if !result.has_finite_scores()
            || result.steps > config.max_steps.get()
            || (result.end == EpisodeEnd::StepLimit && result.steps != config.max_steps.get())
        {
            return Err(Error::Config(format!(
                "invalid evaluation result for seed {seed}"
            )));
        }
        episodes.push((seed, result));
    }
    Ok(EvaluationReport {
        iteration: snapshot.iteration,
        actions: config.actions,
        max_steps: config.max_steps,
        episodes,
    })
}
