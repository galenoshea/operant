//! Reference GPU-native and CPU-parity reinforcement learning environments for [`operant`].
//!
//! - With the default `cuda` feature enabled, each environment provides a batched GPU `operant::env::Env`
//!   implementation (pure Rust cuTile kernels) alongside its exact CPU step function.
//! - With `default-features = false`, the crate exposes pure-CPU physics and state helpers with **zero CUDA
//!   dependencies** for cross-platform viewers and evaluation.

pub mod cartpole;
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
