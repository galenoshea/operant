//! Unified TUI/headless run context and optional CUDA training session harness.
//!
//! [`RunContext`] eliminates `if let Some(ui) { .. } else { eprintln!(..) }` branching in callers.
//! With the opt-in `cuda` feature enabled, `Session` wraps CUDA setup, JIT caching, sinks
//! (TUI / console + JSONL + HTML), `operant::runner::run_ppo`, and [`operant::policy::PolicySet`]
//! checkpointing in one reusable entry point.

#[cfg(feature = "cuda")]
mod artifacts;
#[cfg(feature = "cuda")]
use artifacts::RunArtifacts;
#[cfg(feature = "cuda")]
pub use artifacts::RunMetadata;

#[cfg(feature = "tui")]
use crate::tui::TuiContext;

/// Unified status & cancellation handle backed by either the live TUI or headless stderr.
pub struct RunContext<'a> {
    #[cfg(feature = "cuda")]
    artifacts: Option<&'a RunArtifacts>,
    #[cfg(feature = "tui")]
    tui: Option<&'a TuiContext>,
    #[cfg(not(feature = "tui"))]
    _marker: core::marker::PhantomData<&'a ()>,
}

impl<'a> RunContext<'a> {
    /// Creates a headless context that prints status lines to stderr.
    #[must_use]
    pub const fn headless() -> Self {
        Self {
            #[cfg(feature = "cuda")]
            artifacts: None,
            #[cfg(feature = "tui")]
            tui: None,
            #[cfg(not(feature = "tui"))]
            _marker: core::marker::PhantomData,
        }
    }

    /// Wraps a live [`TuiContext`] handle.
    #[cfg(feature = "tui")]
    #[must_use]
    pub const fn from_tui(tui: &'a TuiContext) -> Self {
        Self {
            tui: Some(tui),
            #[cfg(feature = "cuda")]
            artifacts: None,
        }
    }

    /// Updates the startup / phase status message.
    pub fn status(&self, msg: impl Into<String>) {
        let msg = msg.into();
        #[cfg(feature = "tui")]
        if let Some(u) = self.tui {
            u.status(msg);
            return;
        }
        eprintln!("{msg}");
    }

    /// Signals that GPU setup/JIT compilation finished in `setup_secs`.
    pub fn ready(&self, gpu_name: impl Into<String>, setup_secs: f64) {
        let gpu_name = gpu_name.into();
        #[cfg(feature = "tui")]
        if let Some(u) = self.tui {
            u.ready(gpu_name, setup_secs);
            return;
        }
        eprintln!("Ready on {gpu_name} in {setup_secs:.2}s.");
    }

    /// Emits a timestamped event note (TUI notes bar or stderr).
    pub fn note(&self, msg: impl Into<String>) {
        let msg = msg.into();
        #[cfg(feature = "tui")]
        if let Some(u) = self.tui {
            u.note(msg);
            return;
        }
        eprintln!("{msg}");
    }

    /// Logs an application-defined, non-secret curriculum change. With logging disabled this
    /// succeeds without writing. Pass the current sample's iteration and total steps.
    #[cfg(feature = "cuda")]
    pub fn record_curriculum(
        &self,
        iter: usize,
        total_steps: u64,
        parameter: &str,
        value: &str,
    ) -> operant::Result<()> {
        if let Some(artifacts) = self.artifacts {
            artifacts.event(
                iter,
                total_steps,
                "curriculum",
                serde_json::json!({
                    "parameter": parameter, "value": value,
                }),
            )?;
        }
        Ok(())
    }

    /// Returns `true` when the user requested a graceful stop (e.g. pressing `q` in the TUI).
    #[must_use]
    pub fn should_stop(&self) -> bool {
        #[cfg(feature = "tui")]
        if let Some(u) = self.tui {
            return u.should_stop();
        }
        false
    }
}

#[cfg(feature = "cuda")]
mod evaluation_worker;

#[cfg(feature = "cuda")]
mod cuda_session {
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use operant::env::Env;
    use operant::metrics::PpoStats;
    use operant::policy::{Mlp, Policy, PolicySet, PolicyWeights};
    use operant::ppo::{Ppo, PpoConfig};
    use operant::runner::{RunControl, RunSummary, RunnerConfig, SampleCadence, run_ppo};
    use operant::{CudaContext, CudaStream, Result, enable_jit_cache};

    use super::artifacts::{self, LogLocation, RunArtifacts};
    use super::evaluation_worker::{Evaluated, EvaluationSetup, EvaluationWorker};
    use super::{RunContext, RunMetadata};
    use crate::evaluation::{EvaluationReport, PolicySnapshot};
    use crate::sinks::{ConsoleReporter, FileLogs, MultiSink, RunSink};
    #[cfg(feature = "tui")]
    use crate::tui::{TuiConfig, TuiContext};

    type BestScorer = Box<dyn FnMut(&PpoStats) -> Option<f32> + Send>;
    type EvaluationScorer = Box<dyn FnMut(&EvaluationReport) -> Option<f32> + Send>;
    type StopHook = Box<dyn FnMut(&PpoStats) -> bool + Send>;

    /// Context passed to environment and trainer factories inside [`Session`].
    #[derive(Clone, Debug)]
    pub struct EnvBuildContext {
        /// CUDA stream on which to allocate and initialize device tensors.
        pub stream: Arc<CudaStream>,
        /// Total parallel agent slots (`cfg.agents`).
        pub num_envs: usize,
        /// Deterministically derived environment seed (`cfg.seed.wrapping_add(1)`).
        pub seed: u64,
    }

    /// Result returned by [`Session::train`] / [`Session::train_ppo`].
    #[derive(Debug)]
    pub struct SessionOutcome {
        /// Final exported weights for all `num_policies` trained policies (`None` if no checkpoint
        /// path was set and the policy does not implement `PolicyState::export_weights`).
        pub weights: Option<Vec<PolicyWeights>>,
        /// Loop timing, step counts, throughput, and stop reason.
        pub summary: RunSummary,
        /// Highest checkpoint-selection score, if best-checkpoint selection was enabled.
        pub best_score: Option<f32>,
        /// Completed independent evaluations in snapshot order, including the final snapshot.
        pub evaluations: Vec<EvaluationReport>,
        /// Periodic evaluations skipped or coalesced while training advanced.
        pub skipped_evaluations: usize,
        /// Directory containing run artifacts, when logging is enabled.
        pub run_dir: Option<PathBuf>,
        /// Human-readable one-line completion summary.
        pub summary_line: String,
    }

    /// High-level GPU PPO training harness bundling CUDA setup, JIT caching, TUI/console/JSONL
    /// telemetry sinks, adaptive sampling, and [`PolicySet`] checkpointing.
    ///
    /// Defaults to [`Mlp::default`] (`obs_dim` in `1..=128`); swap policies with [`Self::policy`],
    /// add early stopping with [`Self::stop_when`], or use [`Self::train_ppo`] for `Ppo::builder`.
    pub struct Session<M: Policy = Mlp> {
        title: String,
        subtitle: String,
        compile_msg: String,
        use_tui: bool,
        log_dir: Option<LogLocation>,
        run_metadata: RunMetadata,
        cadence: SampleCadence,
        checkpoint: Option<PathBuf>,
        save_every: Option<usize>,
        keep_best: bool,
        best_scorer: Option<BestScorer>,
        evaluation: Option<EvaluationSetup>,
        evaluation_scorer: Option<EvaluationScorer>,
        stop_hook: Option<StopHook>,
        startup_notes: Vec<String>,
        console_max_tag_metrics: usize,
        policy: M,
    }

    impl<M: Policy> std::fmt::Debug for Session<M> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Session")
                .field("title", &self.title)
                .field("use_tui", &self.use_tui)
                .field("logging", &self.log_dir.is_some())
                .field("cadence", &self.cadence)
                .field("checkpoint", &self.checkpoint)
                .field("save_every", &self.save_every)
                .field("keep_best", &self.keep_best)
                .finish_non_exhaustive()
        }
    }

    impl Session<Mlp> {
        /// Creates a new training session with `title` (used in the TUI and console reporter),
        /// defaulting to [`Mlp::default`].
        #[must_use]
        pub fn new(title: impl Into<String>) -> Self {
            Self {
                title: title.into(),
                subtitle: String::new(),
                compile_msg: "Loading/compiling cuTile kernels & capturing CUDA graph...".into(),
                use_tui: cfg!(feature = "tui"),
                log_dir: None,
                run_metadata: RunMetadata::default(),
                cadence: SampleCadence::default(),
                checkpoint: None,
                save_every: None,
                keep_best: false,
                best_scorer: None,
                evaluation: None,
                evaluation_scorer: None,
                stop_hook: None,
                startup_notes: Vec::new(),
                console_max_tag_metrics: 8,
                policy: Mlp::default(),
            }
        }
    }

    impl<M: Policy + Send> Session<M> {
        /// Selects a built-in or custom [`Policy`] for [`Self::train`] (default: [`Mlp::default`]).
        #[must_use]
        pub fn policy<M2: Policy + Send>(self, policy: M2) -> Session<M2> {
            Session {
                title: self.title,
                subtitle: self.subtitle,
                compile_msg: self.compile_msg,
                use_tui: self.use_tui,
                log_dir: self.log_dir,
                run_metadata: self.run_metadata,
                cadence: self.cadence,
                checkpoint: self.checkpoint,
                save_every: self.save_every,
                keep_best: self.keep_best,
                best_scorer: self.best_scorer,
                evaluation: self.evaluation,
                evaluation_scorer: self.evaluation_scorer,
                stop_hook: self.stop_hook,
                startup_notes: self.startup_notes,
                console_max_tag_metrics: self.console_max_tag_metrics,
                policy,
            }
        }

        /// Stops training early as soon as `predicate(stats)` returns `true`.
        #[must_use]
        pub fn stop_when(
            mut self,
            predicate: impl FnMut(&PpoStats) -> bool + Send + 'static,
        ) -> Self {
            self.stop_hook = Some(Box::new(predicate));
            self
        }

        /// Sets an optional subtitle shown in the TUI header.
        #[must_use]
        pub fn subtitle(mut self, subtitle: impl Into<String>) -> Self {
            self.subtitle = subtitle.into();
            self
        }

        /// Customizes the startup status message displayed during kernel JIT & graph capture.
        #[must_use]
        pub fn compile_message(mut self, msg: impl Into<String>) -> Self {
            self.compile_msg = msg.into();
            self
        }

        /// Enables or disables the interactive TUI (falls back to `ConsoleReporter` when disabled).
        #[must_use]
        pub const fn tui(mut self, enabled: bool) -> Self {
            self.use_tui = enabled;
            self
        }

        /// Writes run artifacts to this exact directory when `Some`.
        /// Existing artifacts are preserved and attempting to reuse the directory returns an error.
        /// Use [`Self::log_runs_under`] to allocate a fresh directory per run.
        #[must_use]
        pub fn log_dir(mut self, dir: Option<impl Into<PathBuf>>) -> Self {
            self.log_dir = dir.map(|dir| LogLocation::Exact(dir.into()));
            self
        }

        /// Enables logging in a new per-run directory under `parent`.
        #[must_use]
        pub fn log_runs_under(mut self, parent: impl Into<PathBuf>) -> Self {
            self.log_dir = Some(LogLocation::Parent(parent.into()));
            self
        }

        /// Supplies application metadata for the run manifest.
        #[must_use]
        pub fn run_metadata(mut self, metadata: RunMetadata) -> Self {
            self.run_metadata = metadata;
            self
        }

        /// Sets the stats sampling cadence (default: adaptive ~500 ms wall-clock).
        #[must_use]
        pub const fn cadence(mut self, cadence: SampleCadence) -> Self {
            self.cadence = cadence;
            self
        }

        /// Saves trained policy checkpoint(s) to `path` on exit (and periodically / on best when enabled).
        ///
        /// Multi-policy runs save a bundle named by [`Ppo::policy_names`] at the requested path.
        #[must_use]
        pub fn checkpoint(mut self, path: impl Into<PathBuf>) -> Self {
            self.checkpoint = Some(path.into());
            self
        }

        /// Saves periodic checkpoints every `n` iterations when `Some(n)` (`n > 0`).
        #[must_use]
        pub const fn save_every(mut self, n: Option<usize>) -> Self {
            self.save_every = n;
            self
        }

        /// Tracks the highest score (default: `ep.mean_return`) and saves a sibling `_best`
        /// checkpoint set whenever improved.
        #[must_use]
        pub const fn keep_best(mut self, enabled: bool) -> Self {
            self.keep_best = enabled;
            self
        }

        /// Sets a custom score function for best-checkpoint selection (higher is better) and
        /// enables [`Self::keep_best`]. For example, a racing environment can track best checkpoints
        /// by custom `speed_mps` or circuit evaluation rather than raw episode return.
        #[must_use]
        pub fn best_by(
            mut self,
            scorer: impl FnMut(&PpoStats) -> Option<f32> + Send + 'static,
        ) -> Self {
            self.keep_best = true;
            self.best_scorer = Some(Box::new(scorer));
            self.evaluation_scorer = None;
            self
        }

        /// Evaluates snapshots in the background and waits for the final evaluation before returning.
        ///
        /// When periodic checkpointing is active, evaluation runs at the first stats sample at
        /// or after its interval. A busy evaluator keeps only the newest pending snapshot.
        /// With `keep_best(true)`, mean evaluation return selects the checkpoint unless
        /// `best_by` supplies a training-statistics score. Ties retain the earlier snapshot.
        #[must_use]
        pub fn evaluate_every(
            mut self,
            cadence: NonZeroUsize,
            evaluator: impl FnMut(&PolicySnapshot) -> Result<EvaluationReport> + Send + 'static,
        ) -> Self {
            self.evaluation = Some(EvaluationSetup {
                cadence,
                run: Box::new(evaluator),
            });
            self
        }

        /// Selects the highest-scoring evaluation for the best checkpoint.
        ///
        /// Configure [`Self::evaluate_every`] to supply independent evaluation reports.
        #[must_use]
        pub fn best_by_evaluation(
            mut self,
            scorer: impl FnMut(&EvaluationReport) -> Option<f32> + Send + 'static,
        ) -> Self {
            self.keep_best = true;
            self.best_scorer = None;
            self.evaluation_scorer = Some(Box::new(scorer));
            self
        }

        /// Appends a startup note shown once GPU setup completes (e.g. warm-start sources).
        #[must_use]
        pub fn note(mut self, msg: impl Into<String>) -> Self {
            self.startup_notes.push(msg.into());
            self
        }

        /// Maximum custom metric columns displayed in headless `ConsoleReporter` tag tables.
        #[must_use]
        pub const fn console_max_tag_metrics(mut self, max_cols: usize) -> Self {
            self.console_max_tag_metrics = max_cols;
            self
        }

        /// Trains `build_env` using `self.policy` (defaults to [`Mlp::default`]; customize with
        /// [`Self::policy`] and [`Self::stop_when`]).
        pub fn train<E, FEnv>(self, cfg: PpoConfig, build_env: FEnv) -> Result<SessionOutcome>
        where
            E: Env + 'static,
            M: Send + 'static,
            FEnv: FnOnce(&EnvBuildContext) -> Result<E> + Send,
        {
            let policy = self.policy;
            let session = Session {
                title: self.title,
                subtitle: self.subtitle,
                compile_msg: self.compile_msg,
                use_tui: self.use_tui,
                log_dir: self.log_dir,
                run_metadata: self.run_metadata,
                cadence: self.cadence,
                checkpoint: self.checkpoint,
                save_every: self.save_every,
                keep_best: self.keep_best,
                best_scorer: self.best_scorer,
                evaluation: self.evaluation,
                evaluation_scorer: self.evaluation_scorer,
                stop_hook: self.stop_hook,
                startup_notes: self.startup_notes,
                console_max_tag_metrics: self.console_max_tag_metrics,
                policy: Mlp::default(),
            };
            session.train_ppo(cfg, move |ctx| {
                let env = build_env(ctx)?;
                Ppo::with_policy(&ctx.stream, cfg, env, policy)
            })
        }

        /// Runs training with a custom [`Ppo`] factory (e.g. `Ppo::builder` for multi-role,
        /// unequal-group, or frozen-opponent training).
        pub fn train_ppo<E, M2, FPpo>(
            self,
            cfg: PpoConfig,
            build_ppo: FPpo,
        ) -> Result<SessionOutcome>
        where
            E: Env + 'static,
            M2: Policy + 'static,
            FPpo: FnOnce(&EnvBuildContext) -> Result<Ppo<E, M2>> + Send,
        {
            self.train_ppo_with(cfg, build_ppo, |_ctx, _ppo, _stats| {
                Ok(RunControl::Continue)
            })
        }

        /// Runs training with a custom [`Ppo`] factory and a per-sample hook (for live
        /// `ppo.set_reward_weights(...)` / `ppo.env_mut()` curriculum updates).
        pub fn train_ppo_with<E, M2, FPpo, FHook>(
            self,
            cfg: PpoConfig,
            build_ppo: FPpo,
            on_sample: FHook,
        ) -> Result<SessionOutcome>
        where
            E: Env + 'static,
            M2: Policy + 'static,
            FPpo: FnOnce(&EnvBuildContext) -> Result<Ppo<E, M2>> + Send,
            FHook: FnMut(&RunContext<'_>, &mut Ppo<E, M2>, &PpoStats) -> Result<RunControl> + Send,
        {
            #[cfg(feature = "tui")]
            if self.use_tui {
                let mut tui_cfg =
                    TuiConfig::new(self.title.clone()).total_steps(cfg.total_timesteps);
                if !self.subtitle.is_empty() {
                    tui_cfg = tui_cfg.subtitle(self.subtitle.clone());
                }
                return crate::tui::run(tui_cfg, |ui| {
                    self.execute_ppo(cfg, build_ppo, Some(ui), on_sample)
                });
            }
            self.execute_ppo(cfg, build_ppo, None, on_sample)
        }

        fn execute_ppo<E, M2, FPpo, FHook>(
            self,
            cfg: PpoConfig,
            build_ppo: FPpo,
            #[cfg(feature = "tui")] tui: Option<&TuiContext>,
            #[cfg(not(feature = "tui"))] _tui: Option<&()>,
            mut on_sample: FHook,
        ) -> Result<SessionOutcome>
        where
            E: Env + 'static,
            M2: Policy + 'static,
            FPpo: FnOnce(&EnvBuildContext) -> Result<Ppo<E, M2>>,
            FHook: FnMut(&RunContext<'_>, &mut Ppo<E, M2>, &PpoStats) -> Result<RunControl>,
        {
            #[cfg(feature = "tui")]
            let ctx_ui = match tui {
                Some(u) => RunContext::from_tui(u),
                None => RunContext::headless(),
            };
            #[cfg(not(feature = "tui"))]
            let ctx_ui = RunContext::headless();

            if self.evaluation_scorer.is_some() && self.evaluation.is_none() {
                return Err(operant::Error::Config(
                    "best_by_evaluation requires evaluate_every".into(),
                ));
            }
            let _ = enable_jit_cache();
            let cuda = CudaContext::new(0)?;
            let gpu_name = cuda.name().unwrap_or_else(|_| "CUDA GPU".into());
            let stream = cuda.new_stream()?;
            let build_ctx = EnvBuildContext {
                stream,
                num_envs: cfg.agents,
                seed: cfg.seed.wrapping_add(1),
            };

            ctx_ui.status(self.compile_msg);
            let t_setup = Instant::now();
            let mut ppo = build_ppo(&build_ctx)?;
            let cfg = ppo.config();
            #[cfg(feature = "tui")]
            if let Some(ui) = tui {
                ui.set_total_steps(cfg.total_timesteps);
            }
            ctx_ui.ready(&gpu_name, t_setup.elapsed().as_secs_f64());

            for note in self.startup_notes {
                ctx_ui.note(note);
            }

            let mut sink = MultiSink::new();
            #[cfg(feature = "tui")]
            if let Some(u) = tui {
                sink.push(u.sink());
            } else {
                sink.push(
                    ConsoleReporter::stdout()
                        .with_title(self.title.clone())
                        .with_max_tag_metrics(self.console_max_tag_metrics),
                );
            }
            #[cfg(not(feature = "tui"))]
            sink.push(
                ConsoleReporter::stdout()
                    .with_title(self.title.clone())
                    .with_max_tag_metrics(self.console_max_tag_metrics),
            );

            let log = self.log_dir.map(RunArtifacts::new).transpose()?;
            let ctx_ui = RunContext {
                artifacts: log.as_ref(),
                ..ctx_ui
            };
            if let Some(log) = &log {
                let manifest = artifacts::manifest(
                    log,
                    &ppo,
                    &self.run_metadata,
                    &gpu_name,
                    build_ctx.seed,
                    cfg.total_timesteps,
                );
                sink.push(FileLogs::start(log.initialize(&manifest)?)?);
                ctx_ui.note(format!("Run artifacts: {}", log.dir.display()));
            }
            let mut previous_rewards = log.as_ref().map(|_| artifacts::reward_weights(&ppo));
            let steps_per_iteration = cfg.steps_per_iteration();
            let policy_names: Arc<[String]> = ppo.policy_names().into();
            let label_refs: Vec<&str> = policy_names.iter().map(String::as_str).collect();
            let best_path = self
                .checkpoint
                .as_deref()
                .map(|p| PolicySet::suffixed_path(p, "best"));
            let mut best_score: Option<f32> = None;
            let mut best_scorer = self.best_scorer;
            let eval_period = self.evaluation.as_ref().map(|setup| setup.cadence.get());
            let eval_selects_best = eval_period.is_some() && best_scorer.is_none();
            let mut worker = self.evaluation.map(EvaluationWorker::start).transpose()?;
            let mut evaluations = Vec::new();
            let mut evaluation_best = None;
            let mut evaluation_scorer = self.evaluation_scorer;
            let mut last_eval_bucket = 0;
            let mut on_evaluation = |done: Evaluated| -> Result<()> {
                let evaluated_steps =
                    (done.report.iteration as u64).saturating_mul(steps_per_iteration);
                if let Some(log) = &log {
                    log.evaluation(&done.snapshot, &done.report, evaluated_steps)?;
                }
                let score = match &mut evaluation_scorer {
                    Some(score) => score(&done.report),
                    None => done.report.mean_return(),
                };
                if eval_selects_best
                    && self.keep_best
                    && let Some(bp) = best_path.as_deref()
                    && let Some(score) = score
                    && score.is_finite()
                    && evaluation_best.is_none_or(|best| score > best)
                {
                    PolicySet::save_labeled(bp, &done.snapshot.weights, &label_refs)?;
                    if let Some(log) = &log {
                        log.checkpoint(
                            done.report.iteration,
                            evaluated_steps,
                            "best_evaluation",
                            bp,
                        )?;
                    }
                    evaluation_best = Some(score);
                    ctx_ui.note(format!(
                        "Best evaluation {score:+.2} at iter {} → {}",
                        done.snapshot.iteration,
                        bp.display()
                    ));
                }
                evaluations.push(done.report);
                Ok(())
            };
            let mut stop_hook = self.stop_hook;
            let mut last_periodic_save = 0usize;

            let runner_cfg = RunnerConfig::from(&cfg)
                .with_cadence(self.cadence)
                .with_align_every(self.save_every.filter(|&n| n > 0).or(eval_period));
            let planned = runner_cfg.total_iters;
            let summary = run_ppo(
                &mut ppo,
                runner_cfg,
                || ctx_ui.should_stop(),
                |ppo, st| {
                    if let (Some(worker), Some(period)) = (&mut worker, eval_period) {
                        if let Some(done) = worker.poll()? {
                            on_evaluation(done)?;
                        }
                        let bucket = st.iter / period;
                        if bucket > last_eval_bucket {
                            worker.skipped += bucket - last_eval_bucket - 1;
                            last_eval_bucket = bucket;
                            worker.offer(PolicySnapshot {
                                iteration: st.iter,
                                labels: policy_names.clone(),
                                weights: ppo.all_policy_weights()?.into(),
                            });
                        }
                        worker.dispatch()?;
                    }
                    if self.keep_best
                        && !eval_selects_best
                        && let Some(bp) = best_path.as_deref()
                    {
                        let score = match best_scorer.as_mut() {
                            Some(f) => f(st),
                            None => st.episodes.map(|ep| ep.mean_return),
                        };
                        if let Some(s) = score
                            && s.is_finite()
                            && best_score.is_none_or(|b| s > b)
                        {
                            best_score = Some(s);
                            let all_w = ppo.all_policy_weights()?;
                            PolicySet::save_labeled(bp, &all_w, &label_refs)?;
                            if let Some(log) = &log {
                                log.checkpoint(st.iter, st.total_steps, "best_training", bp)?;
                            }
                            ctx_ui.note(format!("Best {s:+.2} → {}", bp.display()));
                        }
                    }
                    sink.log(st)?;
                    if let (Some(cp), Some(every)) = (self.checkpoint.as_deref(), self.save_every)
                        && every > 0
                        && st.iter < planned
                        && st.iter > last_periodic_save
                        && st.iter.is_multiple_of(every)
                    {
                        last_periodic_save = st.iter;
                        let all_w = ppo.all_policy_weights()?;
                        PolicySet::save_labeled(cp, &all_w, &label_refs)?;
                        if let Some(log) = &log {
                            log.checkpoint(st.iter, st.total_steps, "periodic", cp)?;
                        }
                        ctx_ui.note(format!(
                            "Saved iter {} ({} policies) → {}",
                            st.iter,
                            all_w.len(),
                            cp.display()
                        ));
                    }
                    if stop_hook.as_mut().is_some_and(|pred| pred(st)) {
                        return Ok(RunControl::Stop);
                    }
                    let control = on_sample(&ctx_ui, ppo, st)?;
                    if let (Some(log), Some(previous)) = (&log, &mut previous_rewards) {
                        let current = artifacts::reward_weights(ppo);
                        if current != *previous {
                            log.event(st.iter, st.total_steps, "reward_weights", current.clone())?;
                            *previous = current;
                        }
                    }
                    Ok(control)
                },
            )?;
            sink.finish()?;

            let (weights, summary_line) = if let Some(cp) = self.checkpoint.as_deref() {
                let w = ppo.all_policy_weights()?;
                PolicySet::save_labeled(cp, &w, &label_refs)?;
                if let Some(log) = &log {
                    log.checkpoint(summary.completed_iters, summary.total_steps, "final", cp)?;
                }
                let line = format_summary(cp, w.len(), summary);
                (Some(w), line)
            } else {
                let w = ppo.all_policy_weights().ok();
                let line = format!(
                    "Finished {}/{} iters in {:.2}s ({:.1}M SPS)",
                    summary.completed_iters,
                    summary.planned_iters,
                    summary.elapsed_secs,
                    summary.mean_sps / 1e6
                );
                (w, line)
            };
            let skipped_evaluations = if let Some(worker) = &mut worker {
                if worker.last_iteration != Some(summary.completed_iters) {
                    let weights = weights.as_ref().ok_or_else(|| {
                        operant::Error::Config(
                            "evaluation requires exportable policy weights".into(),
                        )
                    })?;
                    worker.offer(PolicySnapshot {
                        iteration: summary.completed_iters,
                        labels: policy_names.clone(),
                        weights: weights.clone().into(),
                    });
                }
                while let Some(done) = worker.drain_next()? {
                    on_evaluation(done)?;
                }
                if worker.skipped > 0 {
                    ctx_ui.note(format!(
                        "Skipped or coalesced {} periodic evaluations",
                        worker.skipped
                    ));
                }
                worker.skipped
            } else {
                0
            };
            let best_score = if eval_selects_best {
                evaluation_best
            } else {
                best_score
            };
            if let Some(log) = &log {
                log.event(
                    summary.completed_iters,
                    summary.total_steps,
                    "finished",
                    serde_json::json!({
                        "reason": format!("{:?}", summary.stop_reason),
                        "skipped_evaluations": skipped_evaluations,
                    }),
                )?;
            }
            ctx_ui.note(summary_line.clone());
            Ok(SessionOutcome {
                weights,
                summary,
                best_score,
                evaluations,
                skipped_evaluations,
                run_dir: log.as_ref().map(|log| log.dir.clone()),
                summary_line,
            })
        }
    }

    fn format_summary(cp: &Path, n_policies: usize, summary: RunSummary) -> String {
        let noun = if n_policies == 1 {
            "policy"
        } else {
            "independent policies"
        };
        format!(
            "Saved {n_policies} {noun} at {} ({}/{} iters, {:.2}s, {:.1}M SPS)",
            cp.display(),
            summary.completed_iters,
            summary.planned_iters,
            summary.elapsed_secs,
            summary.mean_sps / 1e6
        )
    }
}

#[cfg(feature = "cuda")]
pub use cuda_session::{EnvBuildContext, Session, SessionOutcome};
