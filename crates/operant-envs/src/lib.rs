//! Reference GPU-native and CPU-parity reinforcement learning environments for [`operant`].
//!
//! - With the default `cuda` feature enabled, each environment provides a batched GPU `operant::env::Env`
//!   implementation (pure Rust cuTile kernels) alongside its exact CPU step function.
//! - With `default-features = false`, the crate exposes pure-CPU physics and state helpers with **zero CUDA
//!   dependencies** for cross-platform viewers and evaluation.
//!
//! # Quickstart (CPU inference, zero CUDA deps)
//!
//! ```no_run
//! use std::path::Path;
//! use std::sync::Arc;
//! use operant::policy::{HostPolicy, PolicyWeights};
//! use operant_envs::cartpole_step;
//!
//! # fn main() -> operant::Result<()> {
//! let weights = Arc::new(PolicyWeights::load(Path::new("checkpoints/cartpole.policy"))?);
//! let mut policy = HostPolicy::from_shared(Arc::clone(&weights));
//! let mut obs = [0.01_f32, -0.01, 0.02, -0.02];
//! let mut reset = false;
//! for _ in 0..200 {
//!     let action = policy.act_greedy(&obs, reset);
//!     let (next, done) = cartpole_step(obs, action);
//!     obs = next;
//!     reset = done;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Quickstart (GPU training via `Session`, `run_ppo`, and `EnvHarness`)
//!
//! ```no_run
//! # #[cfg(feature = "cuda")]
//! # fn demo() -> operant::Result<()> {
//! use std::path::Path;
//! use operant::env::EnvHarness;
//! use operant::prelude::*;
//! use operant_envs::{CartPole, LunarLander};
//! use operant_monitor::Session;
//!
//! // 1. One-call managed session (defaults to `Mlp::default()`, works for obs_dim 1..=128):
//! let cfg = PpoConfig { agents: 2048, total_timesteps: 2_883_584, ..PpoConfig::default() }
//!     .with_minibatch_agents(256);
//! let _out = Session::new("CartPole")
//!     .checkpoint("checkpoints/cartpole.policy")
//!     .keep_best(true)
//!     .train(cfg, |ctx| CartPole::new(&ctx.stream, ctx.num_envs, ctx.seed))?;
//!
//! // 2. Direct `run_ppo` orchestration:
//! let ctx = CudaContext::new(0)?;
//! let stream = ctx.new_stream()?;
//! let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1)?;
//! let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(64))?;
//! run_ppo(&mut ppo, RunnerConfig::from(&cfg), || false, |_ppo, _st| Ok(RunControl::Continue))?;
//! ppo.policy_weights(0)?.save(Path::new("checkpoints/cartpole_mlp.policy"))?;
//!
//! // 3. Custom-env contract & parity check with `EnvHarness`:
//! let mut harness = EnvHarness::new(stream.clone(), LunarLander::new(&stream, 32, 1234)?)?;
//! let snap = harness.step(&vec![0.0; 32])?;
//! assert!(snap.obs_padding(0).iter().all(|&v| v == 0.0));
//! # Ok(())
//! # }
//! ```

pub mod cartpole;
pub mod cooperative_switches;
pub mod lunar_lander;

pub use cartpole::{CARTPOLE_MAX_STEPS, cartpole_step};
#[cfg(feature = "cuda")]
pub use cartpole::{CartPole, cartpole_kernels};

pub use lunar_lander::{
    LUNAR_LANDER_ACTIONS, LUNAR_LANDER_MAX_STEPS, LUNAR_LANDER_OBS_DIM, LUNAR_LANDER_PAD_HALF_W,
    LanderAction, LanderOutcome, LunarLanderState, lunar_lander_step, lunar_lander_terrain_y,
};
#[cfg(feature = "cuda")]
pub use lunar_lander::{LunarLander, lander_kernels};

pub mod pendulum;
