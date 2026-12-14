//! GPU coverage for centralized value learning with decentralized actors.

#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use operant::env::{Env, EnvSpec, Scope, StepIo};
use operant::prelude::*;
use operant_envs::cooperative_switches::{CooperativeSwitches, evaluate_switches};
use std::sync::Arc;

#[test]
fn centralized_mlp_learns_payoffs_hidden_from_the_local_actors() {
    if !cuda::gpu_available("centralized_mlp_learns_payoffs_hidden_from_the_local_actors") {
        return;
    }
    enable_jit_cache().unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 1024,
        horizon: 16,
        lr: 0.02,
        ent_coef: 0.001,
        total_timesteps: 1024 * 16 * 80,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(1024);
    let run = |centralized| {
        let env = CooperativeSwitches::new(&stream, cfg.agents / 2, centralized).unwrap();
        let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(32)).unwrap();
        for _ in 0..80 {
            ppo.enqueue_iterate().unwrap();
        }
        ppo.synchronize().unwrap();
        ppo.policy_weights(0).unwrap()
    };
    let local = run(false);
    let central = run(true);
    let mut actor_only = central.clone();
    actor_only.critic = None;
    let mut deployed = HostPolicy::new(actor_only);
    let mut full = HostPolicy::new(central.clone());
    for cue in [-1.0, 1.0] {
        let observation = [cue, 1.0];
        assert_eq!(
            deployed.act_greedy(&observation, true),
            full.act_greedy(&observation, true)
        );
    }
    let (local_success, local_error) = evaluate_switches(local);
    let (central_success, central_error) = evaluate_switches(central);
    assert_eq!(local_success, 1.0);
    assert_eq!(central_success, 1.0);
    assert!(
        central_error < 0.05 && central_error < 0.25 * local_error,
        "central error {central_error}, local error {local_error}"
    );
}

struct MaskedSwitches(CooperativeSwitches);

impl Env for MaskedSwitches {
    fn spec(&self) -> EnvSpec {
        self.0.spec().masked()
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        self.0.reset(stream, io)
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        // Both actions are legal in every state, so the default all-ones mask is correct.
        self.0.record_step(scope, io)
    }
}

#[test]
fn async_mappo_warm_starts_each_role_and_preserves_a_frozen_checkpoint() {
    if !cuda::gpu_available("async_mappo_warm_starts_each_role_and_preserves_a_frozen_checkpoint") {
        return;
    }
    enable_jit_cache().unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 512,
        horizon: 16,
        precision: Precision::Bf16,
        execution: Execution::Async,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);

    let env = MaskedSwitches(CooperativeSwitches::new(&stream, cfg.agents / 2, true).unwrap());
    let mut ppo = Ppo::builder(&stream, cfg, env)
        .policy_per_role(Mlp::with_hidden(32))
        .build()
        .unwrap();
    let initial = ppo.all_policy_weights().unwrap();
    ppo.iterate().unwrap();
    let trained = ppo.all_policy_weights().unwrap();
    for (before, after) in initial.iter().zip(&trained) {
        assert!(after.critic.is_some());
        assert_ne!(after.critic, before.critic);
    }
    drop(ppo);

    let env = MaskedSwitches(CooperativeSwitches::new(&stream, cfg.agents / 2, true).unwrap());
    let mut frozen = trained[0].clone();
    frozen.critic.as_mut().unwrap().obs_dim += 1;
    let mut resumed = Ppo::builder(&stream, cfg, env)
        .frozen("LEFT", frozen.clone())
        .policy(
            "RIGHT",
            Mlp::with_hidden(32).with_initial_weights(vec![trained[1].clone()]),
        )
        .build()
        .unwrap();
    assert_eq!(
        resumed.all_policy_weights().unwrap(),
        [frozen.clone(), trained[1].clone()]
    );
    resumed.iterate().unwrap();
    let after = resumed.all_policy_weights().unwrap();
    assert_eq!(after[0], frozen);
    assert_ne!(after[1].critic, trained[1].critic);
}

#[test]
fn session_publishes_periodic_best_and_final_policy_sets() {
    if !cuda::gpu_available("session_publishes_periodic_best_and_final_policy_sets") {
        return;
    }
    use operant::policy::PolicySet;
    use operant_monitor::Session;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("switches.policy");
    let best = PolicySet::suffixed_path(&path, "best");
    let labels = ["LEFT", "RIGHT"];
    let cfg = PpoConfig {
        agents: 512,
        horizon: 16,
        total_timesteps: 512 * 16 * 2,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let env = CooperativeSwitches::new(&stream, cfg.agents / 2, true).unwrap();
    let seed_policy = Ppo::with_policy(&stream, cfg, env, Mlp::default())
        .unwrap()
        .policy_weights(0)
        .unwrap();
    let mut periodic = None;
    let result = Session::new("Policy set test")
        .tui(false)
        .checkpoint(&path)
        .save_every(Some(1))
        .best_by(|st| Some(-(st.iter as f32)))
        .train_ppo_with(
            cfg,
            |ctx| {
                let env = CooperativeSwitches::new(&ctx.stream, cfg.agents / 2, true)?;
                Ppo::builder(&ctx.stream, cfg, env)
                    .frozen("LEFT", seed_policy.clone())
                    .policy("RIGHT", Mlp::default())
                    .build()
            },
            |_, ppo, st| {
                if st.iter == 1 {
                    let loaded = PolicySet::load_labeled(&path, &labels, &[])?.0;
                    assert_eq!(loaded, ppo.all_policy_weights()?);
                    assert_eq!(loaded, PolicySet::load_labeled(&best, &labels, &[])?.0);
                    periodic = Some(loaded);
                }
                Ok(RunControl::Continue)
            },
        )
        .unwrap();
    let final_weights = PolicySet::load_labeled(&path, &labels, &[]).unwrap().0;
    let periodic = periodic.unwrap();
    assert_eq!(final_weights, result.weights.unwrap());
    assert_eq!(final_weights[0], seed_policy);
    assert!(final_weights.iter().all(|policy| policy.critic.is_some()));
    assert_ne!(final_weights[1], periodic[1]);
    assert_eq!(
        PolicySet::load_labeled(&best, &labels, &[]).unwrap().0,
        periodic
    );
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

struct TimeoutSwitches(CooperativeSwitches);

impl Env for TimeoutSwitches {
    fn spec(&self) -> EnvSpec {
        let spec = self.0.spec();
        if spec.critic_obs_dim == 0 {
            EnvSpec::continuous(spec.num_envs, spec.obs_dim, 1).final_observations()
        } else {
            spec.masked().final_observations()
        }
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        self.0.reset(stream, io)
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        use cutile::prelude::*;
        // Every action times out and resets to the original switch cues.
        let final_obs = io
            .final_critic_obs
            .as_deref_mut()
            .or(io.final_obs.as_deref_mut())
            .ok_or_else(|| {
                operant::Error::Config("timeout fixture requires final observations".into())
            })?;
        // SAFETY: both the critic and flag tensors have one row per slot, with 16 slots per block.
        unsafe {
            scope.record(timeout_fixture::timeout(
                final_obs.partition([16, 16]),
                io.terminated.partition([16, 1]),
                io.truncated.partition([16, 1]),
                io.rewards.partition([16, 1]),
            ))?;
        }
        Ok(())
    }
}

#[cutile::module]
mod timeout_fixture {
    use cutile::core::*;

    #[cutile::entry(unchecked_accesses = true)]
    pub(super) unsafe fn timeout(
        final_obs: &mut Tensor<f32, { [16, 16] }>,
        term: &mut Tensor<f32, { [16, 1] }>,
        trunc: &mut Tensor<f32, { [16, 1] }>,
        reward: &mut Tensor<f32, { [16, 1] }>,
    ) {
        let cols: Tile<i32, { [16] }> = iota(shape![16]);
        let cols: Tile<i32, { [1, 16] }> = cols.reshape(shape![1, 16]);
        let cols: Tile<i32, { [16, 16] }> = cols.broadcast(shape![16, 16]);
        let zero: Tile<f32, { [16, 16] }> = constant(0.0f32, shape![16, 16]);
        let four: Tile<f32, { [16, 16] }> = constant(4.0f32, shape![16, 16]);
        let first: Tile<i32, { [16, 16] }> = constant(0i32, shape![16, 16]);
        let observation: Tile<f32, { [16, 16] }> = select(eq_tile(cols, first), four, zero);
        final_obs.store(observation);
        let zero: Tile<f32, { [16, 1] }> = constant(0.0f32, shape![16, 1]);
        let one: Tile<f32, { [16, 1] }> = constant(1.0f32, shape![16, 1]);
        term.store(zero);
        trunc.store(one);
        reward.store(one);
    }
}

#[test]
fn continuous_local_critic_values_pre_reset_observations() {
    if !cuda::gpu_available("continuous_local_critic_values_pre_reset_observations") {
        return;
    }
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 256,
        horizon: 16,
        lr: 0.0,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let env = TimeoutSwitches(CooperativeSwitches::new(&stream, cfg.agents / 2, false).unwrap());
    let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::default()).unwrap();
    let mut actor = HostPolicy::new(ppo.policy_weights(0).unwrap());
    let mut value = |obs: [f32; 2]| actor.act_continuous_into(&obs, &mut [0.0]).unwrap();
    let target = 1.0 + cfg.gamma * value([4.0, 0.0]);
    let expected =
        0.25 * ((value([-1.0, 1.0]) - target).powi(2) + (value([1.0, 1.0]) - target).powi(2));
    ppo.iterate().unwrap();
    let actual = ppo.read_stats().unwrap().value_loss;
    assert!(
        (actual - expected).abs() < 5e-4,
        "GPU {actual}, CPU {expected}"
    );
}

#[test]
fn async_centralized_critic_values_the_final_global_observation() {
    if !cuda::gpu_available("async_centralized_critic_values_the_final_global_observation") {
        return;
    }
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let cfg = PpoConfig {
        agents: 256,
        horizon: 16,
        lr: 0.0,
        execution: Execution::Async,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let env = TimeoutSwitches(CooperativeSwitches::new(&stream, cfg.agents / 2, true).unwrap());
    let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::default()).unwrap();
    let weights = ppo.policy_weights(0).unwrap();
    let mut critic = HostPolicy::new(*weights.critic.unwrap());
    let final_value = critic.forward_into(&[4.0, 0.0, 0.0, 0.0], &mut [], true);
    let target = 1.0 + cfg.gamma * final_value;
    let expected = (0..8)
        .map(|world| {
            let (cues, payoff) = operant_envs::cooperative_switches::switch_world(world);
            (0..2)
                .map(|seat| {
                    let value = critic.forward_into(
                        &[cues[seat], cues[1 - seat], payoff, 1.0],
                        &mut [],
                        true,
                    );
                    0.5 * (value - target).powi(2)
                })
                .sum::<f32>()
        })
        .sum::<f32>()
        / 16.0;
    for _ in 0..3 {
        ppo.iterate().unwrap();
    }
    let stats = ppo.read_stats().unwrap();
    assert!(
        (stats.value_loss - expected).abs() < 5e-4,
        "GPU {}, CPU {expected}",
        stats.value_loss
    );
    assert!((stats.value_loss - 0.5).abs() > 1e-4);
}

#[test]
fn delayed_evaluation_saves_the_winning_snapshot_and_coalesces_pending_work() {
    if !cuda::gpu_available(
        "delayed_evaluation_saves_the_winning_snapshot_and_coalesces_pending_work",
    ) {
        return;
    }
    use std::fs;
    use std::num::NonZeroUsize;
    use std::sync::mpsc;
    use std::time::Duration;

    use operant::policy::PolicySet;
    use operant_monitor::evaluation::{
        ActionSelection, EpisodeEnd, EpisodeResult, EvaluationConfig, PolicySnapshot, evaluate,
    };
    use operant_monitor::{RunMetadata, Session};

    fn score(
        snapshot: &PolicySnapshot,
        seed: u64,
    ) -> Result<operant_monitor::evaluation::EvaluationReport> {
        let config = EvaluationConfig {
            seeds: vec![seed],
            max_steps: NonZeroUsize::MIN,
            actions: ActionSelection::Greedy,
        };
        evaluate::<()>(
            snapshot,
            &config,
            |snapshot, episode, _| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(episode.seed);
                let (cues, payoff) =
                    operant_envs::cooperative_switches::switch_world((rng.next_u64() & 7) as usize);
                let mut won = true;
                for (actor, cue) in snapshot.weights.iter().zip(cues) {
                    let picked =
                        HostPolicy::new(actor.clone()).try_act_greedy(&[cue, 1.0], true)?;
                    won &= picked == u32::from(cue > 0.0);
                }
                Ok(EpisodeResult {
                    return_sum: if won { payoff } else { 0.0 },
                    steps: 1,
                    end: EpisodeEnd::Terminated,
                    groups: vec![],
                    won: Some(won),
                })
            },
            None,
        )
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("switches.policy");
    let cfg = PpoConfig {
        agents: 512,
        horizon: 16,
        total_timesteps: 512 * 16 * 3,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    let (finished_training, training_barrier) = mpsc::channel();
    let mut first = None;
    let result = Session::new("Delayed evaluation")
        .tui(false)
        .checkpoint(&path)
        .log_runs_under(dir.path().join("runs"))
        .run_metadata(RunMetadata {
            environment: Some("operant-envs/CooperativeSwitches".into()),
            parameters: [("variant".into(), "centralized".into())].into(),
            revision: Some("test-revision".into()),
            cuda_toolkit: None,
        })
        .evaluate_every(NonZeroUsize::MIN, move |snapshot| {
            if snapshot.iteration == 1 {
                training_barrier
                    .recv_timeout(Duration::from_secs(30))
                    .map_err(|err| operant::Error::Config(err.to_string()))?;
            }
            score(snapshot, 909)
        })
        .best_by_evaluation(|report| Some(1.0 / report.iteration as f32))
        .train_ppo_with(
            cfg,
            |ctx| {
                let effective = PpoConfig {
                    horizon: 32,
                    total_timesteps: 512 * 32 * 3,
                    ..cfg
                }
                .with_minibatch_agents(256);
                let env = CooperativeSwitches::new(&ctx.stream, cfg.agents / 2, true)?;
                Ppo::builder(&ctx.stream, effective, env)
                    .policy_per_role(Mlp::default())
                    .build()
            },
            |run, ppo, stats| {
                if stats.iter == 1 {
                    first = Some(ppo.all_policy_weights()?);
                    run.record_curriculum(stats.iter, stats.total_steps, "layout", "two roles")?;
                }
                if stats.iter == 3 {
                    finished_training.send(()).unwrap();
                }
                Ok(RunControl::Continue)
            },
        )
        .unwrap();
    let labels = ["LEFT", "RIGHT"];
    let best = PolicySet::suffixed_path(&path, "best");
    let winner = PolicySet::load_labeled(&best, &labels, &[]).unwrap().0;
    assert_eq!(winner, first.unwrap());
    assert_ne!(winner, result.weights.unwrap());
    assert_eq!(result.best_score, Some(1.0));
    assert_eq!(result.skipped_evaluations, 1);
    assert_eq!(
        result
            .evaluations
            .iter()
            .map(|report| report.iteration)
            .collect::<Vec<_>>(),
        [1, 3]
    );

    let run_dir = result.run_dir.unwrap();
    let read_json = |name| -> serde_json::Value {
        serde_json::from_reader(fs::File::open(run_dir.join(name)).unwrap()).unwrap()
    };
    let manifest = read_json("run.json");
    assert_eq!(manifest["schema_version"], 1);
    assert_eq!(
        manifest["environment"]["id"],
        "operant-envs/CooperativeSwitches"
    );
    assert_eq!(
        manifest["environment"]["parameters"]["variant"],
        "centralized"
    );
    assert_eq!(manifest["environment"]["seed"], cfg.seed + 1);
    assert_eq!(manifest["ppo"]["seed"], cfg.seed);
    assert_eq!(manifest["roles"][0]["name"], "LEFT");
    assert_eq!(manifest["policies"][1]["name"], "RIGHT");
    let metrics = fs::read_to_string(run_dir.join("metrics.jsonl")).unwrap();
    let events = fs::read_to_string(run_dir.join("events.jsonl")).unwrap();
    let parse = |line: &str| serde_json::from_str::<serde_json::Value>(line).unwrap();
    for record in metrics.lines().chain(events.lines()).map(parse) {
        assert_eq!(record["run_id"], manifest["run_id"]);
    }
    assert!(
        events
            .lines()
            .map(parse)
            .any(|event| event["event"] == "curriculum"
                && event["iter"] == 1
                && event["data"]["parameter"] == "layout")
    );
    let evaluation = events
        .lines()
        .map(parse)
        .find(|event| event["event"] == "evaluation" && event["iter"] == 1)
        .unwrap();
    assert_eq!(evaluation["data"]["max_steps"], 1);
    assert_eq!(evaluation["total_steps"], 512 * 32);
    assert_eq!(manifest["ppo"]["horizon"], 32);
    assert_eq!(manifest["runner_target_steps"], 512 * 32 * 3);
    assert_eq!(result.summary.completed_iters, 3);
    assert_eq!(result.summary.total_steps, 512 * 32 * 3);
    let checkpoint = run_dir.join(evaluation["data"]["checkpoint"].as_str().unwrap());
    let weights = PolicySet::load_labeled(&checkpoint, &labels, &[])
        .unwrap()
        .0;
    assert_eq!(weights, winner);
    let snapshot = PolicySnapshot {
        iteration: 1,
        labels: labels.map(str::to_owned).into(),
        weights: weights.into(),
    };
    let replayed = score(
        &snapshot,
        evaluation["data"]["episodes"][0]["seed"].as_u64().unwrap(),
    )
    .unwrap();
    assert_eq!(replayed, result.evaluations[0]);
}
