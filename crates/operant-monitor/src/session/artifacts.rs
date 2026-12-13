//! Versioned run metadata and independent evaluation artifacts.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use operant::env::Env;
use operant::policy::{Policy, PolicySet};
use operant::ppo::{Ppo, PpoConfig};
use operant::{Error, Result};
use serde_json::{Value, json};

use crate::evaluation::{ActionSelection, EvaluationReport, PolicySnapshot};
use crate::sinks::JsonlWriter;

static RUN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Non-secret metadata supplied by the application for a reproducible run.
#[derive(Clone, Debug, Default)]
pub struct RunMetadata {
    /// Stable environment identifier. The Rust type name is used when absent.
    pub environment: Option<String>,
    /// Simulator parameters needed to reconstruct an environment, as names and values.
    pub parameters: BTreeMap<String, String>,
    /// Source revision when known.
    pub revision: Option<String>,
    /// CUDA Toolkit version when known. Prefer a version string to a machine path.
    pub cuda_toolkit: Option<String>,
}

pub(super) enum LogLocation {
    Parent(PathBuf),
    Exact(PathBuf),
}

pub(super) struct RunArtifacts {
    pub(super) id: String,
    pub(super) dir: PathBuf,
    events: RefCell<BufWriter<File>>,
}

impl RunArtifacts {
    pub(super) fn new(location: LogLocation) -> Result<Self> {
        let id = run_id();
        let dir = match location {
            LogLocation::Parent(parent) => {
                fs::create_dir_all(&parent)?;
                let dir = parent.join(&id);
                create_private_dir(&dir)?;
                dir
            }
            LogLocation::Exact(dir) => {
                match fs::symlink_metadata(&dir) {
                    Ok(meta) if meta.is_dir() => {}
                    Ok(_) => {
                        return Err(Error::Config(
                            "exact run path must be a directory, without a symlink".into(),
                        ));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                            fs::create_dir_all(parent)?;
                        }
                        create_private_dir(&dir)?;
                    }
                    Err(err) => return Err(err.into()),
                }
                dir
            }
        };
        let events = RefCell::new(BufWriter::new(create_new(&dir.join("events.jsonl"))?));
        Ok(Self { id, dir, events })
    }

    pub(super) fn initialize(&self, manifest: &Value) -> Result<JsonlWriter<BufWriter<File>>> {
        write_json(&mut create_new(&self.dir.join("run.json"))?, manifest)?;
        create_private_dir(&self.dir.join("snapshots"))?;
        let file = create_new(&self.dir.join("metrics.jsonl"))?;
        Ok(JsonlWriter::from_writer(BufWriter::new(file)).with_run_id(self.id.clone()))
    }

    pub(super) fn event(&self, iter: usize, steps: u64, kind: &str, data: Value) -> Result<()> {
        write_json(
            &mut *self.events.borrow_mut(),
            &json!({
                "run_id": self.id, "timestamp_ms": timestamp_ms(), "iter": iter,
                "total_steps": steps, "event": kind, "data": data,
            }),
        )
    }

    pub(super) fn evaluation(
        &self,
        snapshot: &PolicySnapshot,
        report: &EvaluationReport,
        steps: u64,
    ) -> Result<()> {
        let path = PathBuf::from("snapshots").join(format!("iter-{}.policy", snapshot.iteration));
        let labels: Vec<_> = snapshot.labels.iter().map(String::as_str).collect();
        PolicySet::save_labeled(&self.dir.join(&path), &snapshot.weights, &labels)?;
        let actions = match report.actions {
            ActionSelection::Greedy => json!({"kind": "greedy"}),
            ActionSelection::Stochastic { seed } => json!({"kind": "stochastic", "seed": seed}),
        };
        let episodes: Vec<_> = report
            .episodes
            .iter()
            .map(|(seed, ep)| {
                let groups: Vec<_> = ep
                    .groups
                    .iter()
                    .map(|group| json!({"name": group.name, "score": group.score}))
                    .collect();
                json!({"seed": seed, "steps": ep.steps, "return": ep.return_sum,
                "end": format!("{:?}", ep.end), "groups": groups, "won": ep.won})
            })
            .collect();
        self.event(
            report.iteration,
            steps,
            "evaluation",
            json!({
                "checkpoint": path, "policies": labels, "actions": actions, "episodes": episodes,
                "max_steps": report.max_steps.get(),
                "mean_return": report.mean_return(), "win_rate": report.win_rate(),
            }),
        )
    }

    pub(super) fn checkpoint(
        &self,
        iter: usize,
        steps: u64,
        kind: &str,
        path: &Path,
    ) -> Result<()> {
        self.event(
            iter,
            steps,
            "checkpoint",
            json!({"kind": kind, "path": path.to_string_lossy()}),
        )
    }
}

pub(super) fn manifest<E: Env, M: Policy>(
    artifacts: &RunArtifacts,
    ppo: &Ppo<E, M>,
    metadata: &RunMetadata,
    gpu: &str,
    environment_seed: u64,
    runner_steps: u64,
) -> Value {
    let layout = ppo.env_layout();
    let roles: Vec<_> = ppo
        .roles()
        .iter()
        .map(|role| json!({"name": role.name, "offset": role.offset, "count": role.count}))
        .collect();
    let policies: Vec<_> = ppo.policy_assignments()
        .map(|(name, slots, frozen)| json!({"name": name, "start": slots.start, "end": slots.end, "frozen": frozen}))
        .collect();
    let cfg = ppo.config();
    json!({
        "schema_version": 1,
        "run_id": artifacts.id,
        "timestamp_ms": timestamp_ms(),
        "operant_version": env!("CARGO_PKG_VERSION"),
        "revision": metadata.revision,
        "runtime": {"device": gpu, "cuda_toolkit": metadata.cuda_toolkit,
            "features": {"cuda": true, "tui": cfg!(feature = "tui")}},
        "environment": {
            "id": metadata.environment.as_deref().unwrap_or(core::any::type_name::<E>()),
            "parameters": metadata.parameters,
            "seed": environment_seed,
            "slots": layout.num_envs, "obs_dim": layout.obs_dim, "critic_obs_dim": layout.critic_obs_dim,
            "discrete_actions": layout.n_actions, "continuous_dims": layout.continuous_dims,
            "action_branches": layout.action_branches.sizes().collect::<Vec<_>>(),
            "uses_action_mask": layout.uses_action_mask, "uses_final_observations": layout.uses_final_observations,
        },
        "ppo": ppo_config(cfg),
        "runner_target_steps": runner_steps,
        "policy_type": core::any::type_name::<M>(),
        "roles": roles,
        "policies": policies,
        "reward_weights": reward_weights(ppo),
    })
}

fn ppo_config(cfg: PpoConfig) -> Value {
    json!({
        "agents": cfg.agents, "minibatch_size": cfg.minibatch_size, "horizon": cfg.horizon,
        "update_epochs": cfg.update_epochs, "lr": cfg.lr, "min_lr_ratio": cfg.min_lr_ratio,
        "momentum": cfg.momentum, "clip": cfg.clip, "vf_clip": cfg.vf_clip, "vf_coef": cfg.vf_coef,
        "ent_coef": cfg.ent_coef, "max_grad_norm": cfg.max_grad_norm, "gamma": cfg.gamma,
        "gae_lambda": cfg.gae_lambda, "total_timesteps": cfg.total_timesteps, "seed": cfg.seed,
        "precision": format!("{:?}", cfg.precision), "execution": format!("{:?}", cfg.execution),
    })
}

pub(super) fn reward_weights<E: Env, M: Policy>(ppo: &Ppo<E, M>) -> Value {
    let entries = |slot| ppo.reward_terms(slot).collect::<BTreeMap<_, _>>();
    if ppo.roles().is_empty() {
        return json!([{"role": null, "terms": entries(0)}]);
    }
    json!(
        ppo.roles()
            .iter()
            .map(|role| json!({
                "role": role.name, "terms": entries(role.offset),
            }))
            .collect::<Vec<_>>()
    )
}

fn timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_millis() as u64)
}

fn run_id() -> String {
    // Atomic creation, rather than the timestamp, prevents reuse of an existing directory.
    let tick = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_nanos());
    let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("run-{tick}-{}-{seq}", std::process::id())
}

fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn create_new(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn write_json(writer: &mut impl Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(|error| Error::Io(std::io::Error::other(error)))?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_share_a_parent_without_reusing_files() {
        let parent = tempfile::tempdir().unwrap();
        let first = RunArtifacts::new(LogLocation::Parent(parent.path().into())).unwrap();
        let second = RunArtifacts::new(LogLocation::Parent(parent.path().into())).unwrap();
        first.initialize(&json!({"run_id": first.id})).unwrap();
        second.initialize(&json!({"run_id": second.id})).unwrap();
        first
            .event(1, 100, "curriculum", json!({"difficulty": 2}))
            .unwrap();
        second
            .event(2, 200, "curriculum", json!({"difficulty": 3}))
            .unwrap();
        assert_ne!(first.dir, second.dir);
        assert!(RunArtifacts::new(LogLocation::Exact(first.dir.clone())).is_err());
        for (run, expected) in [(&first, 2), (&second, 3)] {
            let event: Value =
                serde_json::from_reader(File::open(run.dir.join("events.jsonl")).unwrap()).unwrap();
            assert_eq!(event["run_id"], run.id);
            assert_eq!(event["data"]["difficulty"], expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_a_symlink_for_an_exact_run_directory_or_artifact() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("keep");
        fs::create_dir(&target).unwrap();
        let symlink_path = parent.path().join("redirect");
        symlink(&target, &symlink_path).unwrap();
        assert!(RunArtifacts::new(LogLocation::Exact(symlink_path)).is_err());
        let log = RunArtifacts::new(LogLocation::Parent(parent.path().into())).unwrap();
        assert_eq!(
            log.dir.metadata().unwrap().permissions().mode() & 0o777,
            0o700
        );
        let outside = target.join("untouched");
        fs::write(&outside, "keep").unwrap();
        symlink(&outside, log.dir.join("run.json")).unwrap();
        assert!(log.initialize(&json!({})).is_err());
        assert_eq!(fs::read_to_string(outside).unwrap(), "keep");
    }
}
