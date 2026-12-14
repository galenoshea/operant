//! One owning thread per CUDA trainer. Only complete training requests cross the boundary.
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use operant::prelude::*;
use operant_envs::{
    CartPole, LunarLander, cooperative_switches::CooperativeSwitches, pendulum::Pendulum,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{CpuPolicy, error};

type Reply<T> = SyncSender<Result<T>>;

enum Command {
    Train(u64, Option<f32>, Reply<(RunSummary, PpoStats)>),
    Snapshot(Reply<PolicyWeights>),
}

struct Worker {
    requests: SyncSender<Command>,
    handle: JoinHandle<()>,
}

impl Worker {
    fn start(env: String, cfg: PpoConfig, device: usize) -> Result<Self> {
        let (requests, rx) = sync_channel(0);
        let (ready, result) = sync_channel(1);
        let handle = thread::Builder::new()
            .name("operant-ppo".into())
            .spawn(move || {
                if let Err(e) = initialize(&env, cfg, device, &ready, rx) {
                    let _ = ready.send(Err(e));
                }
            })?;
        result.recv().map_err(|_| stopped())??;
        Ok(Self { requests, handle })
    }

    fn request<T>(&self, command: impl FnOnce(Reply<T>) -> Command) -> Result<T> {
        let (tx, rx) = sync_channel(1);
        self.requests.send(command(tx)).map_err(|_| stopped())?;
        rx.recv().map_err(|_| stopped())?
    }
}

fn stopped() -> Error {
    Error::Io(std::io::Error::other("Operant trainer worker stopped"))
}

fn initialize(
    env: &str,
    cfg: PpoConfig,
    device: usize,
    ready: &Reply<()>,
    rx: Receiver<Command>,
) -> Result<()> {
    enable_jit_cache()?;
    let stream = CudaContext::new(device)?.new_stream()?;
    let seed = cfg.seed.wrapping_add(1);
    let n = cfg.agents;
    match env {
        "CartPole" => serve(
            Ppo::new(&stream, cfg, CartPole::new(&stream, n, seed)?)?,
            ready,
            rx,
        ),
        "LunarLander" => serve(
            Ppo::new(&stream, cfg, LunarLander::new(&stream, n, seed)?)?,
            ready,
            rx,
        ),
        "Pendulum" => serve(
            Ppo::with_policy(
                &stream,
                cfg,
                Pendulum::new(&stream, n, seed)?,
                Mlp::default(),
            )?,
            ready,
            rx,
        ),
        "CooperativeSwitches" => serve(
            Ppo::with_policy(
                &stream,
                cfg,
                CooperativeSwitches::new(&stream, n / 2, true)?,
                Mlp::with_hidden(32),
            )?,
            ready,
            rx,
        ),
        _ => Err(Error::Config(format!("unknown environment {env}"))),
    }
}

fn serve<E: Env, M: Policy>(
    mut ppo: Ppo<E, M>,
    ready: &Reply<()>,
    rx: Receiver<Command>,
) -> Result<()> {
    ready.send(Ok(())).map_err(|_| stopped())?;
    for command in rx {
        match command {
            Command::Train(steps, target_kl, reply) => {
                let mut config = RunnerConfig::from_budget(
                    steps,
                    ppo.steps_per_iteration(),
                    BudgetRounding::Ceil,
                );
                if target_kl.is_some() {
                    config.cadence = SampleCadence::FixedIters(1);
                }
                let mut last = PpoStats::default();
                let result = run_ppo(
                    &mut ppo,
                    config,
                    || false,
                    |_, stats| {
                        last.clone_from(stats);
                        Ok(if target_kl.is_some_and(|limit| stats.approx_kl > limit) {
                            RunControl::Stop
                        } else {
                            RunControl::Continue
                        })
                    },
                )
                .map(|summary| (summary, last));
                let failed = result.is_err();
                if reply.send(result).is_err() || failed {
                    break;
                }
            }
            Command::Snapshot(reply) => {
                if reply.send(ppo.policy_weights(0)).is_err() {
                    break;
                }
            }
        }
    }
    Ok(())
}

/// GPU-native PPO. The owning Rust thread keeps CUDA graphs, RNG and optimizer state live.
#[pyclass(name = "PPO", module = "operant")]
pub(super) struct Trainer {
    worker: Option<Worker>,
}

impl Trainer {
    fn worker(&self) -> PyResult<&Worker> {
        self.worker
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("trainer is closed"))
    }
}

#[pymethods]
impl Trainer {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (env="CartPole", *, agents=4096, seed=73, precision="bf16", execution="sync", device=0, total_timesteps=None, lr=None, gamma=0.99, gae_lambda=0.95, horizon=None, minibatch_agents=None, update_epochs=None))]
    fn new(
        py: Python<'_>,
        env: &str,
        agents: usize,
        seed: u64,
        precision: &str,
        execution: &str,
        device: usize,
        total_timesteps: Option<u64>,
        lr: Option<f32>,
        gamma: f32,
        gae_lambda: f32,
        horizon: Option<usize>,
        minibatch_agents: Option<usize>,
        update_epochs: Option<usize>,
    ) -> PyResult<Self> {
        let mut cfg = match env {
            "CartPole" => PpoConfig::default(),
            "LunarLander" => PpoConfig {
                horizon: 64,
                lr: 0.015,
                total_timesteps: 80_000_000,
                min_lr_ratio: 0.05,
                vf_clip: 5.0,
                ent_coef: 0.02,
                ..PpoConfig::default()
            },
            "Pendulum" => PpoConfig {
                lr: 0.003,
                total_timesteps: 8_388_608,
                update_epochs: 4,
                vf_coef: 0.5,
                ent_coef: 0.002,
                ..PpoConfig::default()
            },
            "CooperativeSwitches" => PpoConfig {
                horizon: 16,
                lr: 0.02,
                ent_coef: 0.001,
                ..PpoConfig::default()
            },
            _ => {
                return Err(PyValueError::new_err(
                    "env must be CartPole, LunarLander, Pendulum or CooperativeSwitches",
                ));
            }
        };
        cfg.seed = seed;
        cfg.agents = agents;
        cfg.gamma = gamma;
        cfg.gae_lambda = gae_lambda;
        cfg.lr = lr.unwrap_or(cfg.lr);
        cfg.total_timesteps = total_timesteps.unwrap_or(cfg.total_timesteps);
        cfg.horizon = horizon.unwrap_or(cfg.horizon);
        cfg.update_epochs = update_epochs.unwrap_or(cfg.update_epochs);
        cfg.precision = match precision {
            "bf16" => Precision::Bf16,
            "fp32" => Precision::Fp32,
            _ => return Err(PyValueError::new_err("precision must be bf16 or fp32")),
        };
        cfg.execution = match execution {
            "sync" => Execution::Sync,
            "async" => Execution::Async,
            _ => return Err(PyValueError::new_err("execution must be sync or async")),
        };
        let default_mb = if env == "CartPole" && agents.is_multiple_of(512) {
            512
        } else {
            256
        };
        cfg = cfg.with_minibatch_agents(minibatch_agents.unwrap_or(default_mb));
        cfg.validate().map_err(error)?;
        let env = env.to_owned();
        let worker = py
            .detach(move || Worker::start(env, cfg, device))
            .map_err(error)?;
        Ok(Self {
            worker: Some(worker),
        })
    }

    /// Train for at least steps additional transitions, rounded up to complete rollouts.
    /// With target_kl, stop at the first iteration whose last minibatch exceeds the limit.
    #[pyo3(signature = (steps, *, target_kl=None))]
    fn train<'py>(
        &mut self,
        py: Python<'py>,
        steps: u64,
        target_kl: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if steps == 0 || target_kl.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err(
                "steps and target_kl must be positive and finite",
            ));
        }
        let worker = self.worker()?;
        let (summary, stats) = py
            .detach(|| worker.request(|reply| Command::Train(steps, target_kl, reply)))
            .map_err(error)?;
        let out = PyDict::new(py);
        for (name, value) in stats.flat_scalars() {
            out.set_item(name, value)?;
        }
        out.set_item("steps", summary.total_steps)?;
        out.set_item("total_steps", stats.total_steps)?;
        out.set_item("iterations", stats.iter)?;
        out.set_item("elapsed_secs", summary.elapsed_secs)?;
        out.set_item("sps", summary.mean_sps)?;
        out.set_item(
            "stopped_by_kl",
            summary.stop_reason == StopReason::CallbackStopped,
        )?;
        Ok(out)
    }

    /// Take an independent CPU inference snapshot of the current actor.
    fn policy(&self, py: Python<'_>) -> PyResult<CpuPolicy> {
        let worker = self.worker()?;
        py.detach(|| worker.request(Command::Snapshot))
            .map(CpuPolicy::new)
            .map_err(error)
    }

    /// Atomically save weights for CPU inference or warm starts.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        self.policy(py)?.save(py, path)
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(worker) = self.worker.take() {
            py.detach(move || {
                drop(worker.requests);
                worker.handle.join().map_err(|_| stopped())
            })
            .map_err(error)?;
        }
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _err: &Bound<'_, PyAny>,
        _tb: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}
