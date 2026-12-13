//! # Operant
//!
//! GPU-resident reinforcement learning in pure Rust on [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust):
//! - With the default `cuda` feature enabled, every GPU kernel runs in pure Rust JIT-compiled by cuTile (`bf16`/`f32`
//!   Tensor Core `mma`, recompute-fused MinGRU / MLP forward/backward, vectorized GAE/PPO, parallel Muon).
//! - With `default-features = false`, the crate exposes pure-CPU [`policy::HostPolicy`], [`policy::PolicyWeights`],
//!   [`policy::PolicySet`], and [`rng`] with **zero CUDA dependencies**, so trained checkpoints run natively on
//!   macOS, Windows, or non-CUDA Linux machines.
//!
//! ## Core Mental Model
//!
//! ```text
//! Env (one batched GPU simulation, N slots)
//!  └─ spec() -> EnvSpec: N slots · obs_dim · n_actions · masks · metrics · tags · roles
//!
//! Ppo::with_policy(stream, cfg, env, Mlp::default())          // one shared policy
//! Ppo::builder(stream, cfg, env)                              // multi-role / self-play
//!    .policy("DEFENDER", MinGru::with_hidden(64))             // independent policy
//!    .policy(["HUNTER", "CLOSER"], MinGru::with_hidden(64))   // shared policy across roles
//!    .frozen("OLD", PolicyWeights::load(path)?)               // frozen league opponent
//!    .build()?
//! ```
//!
//! See `operant-envs/examples/quickstart.rs` for a complete custom cuTile environment from
//! `EnvHarness` → `Session::train` → saved `.policy` → CPU `HostPolicy`.

mod action_branches;
pub use action_branches::ActionBranches;

#[cfg(feature = "cuda")]
pub mod env;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub mod kernels;
pub mod metrics;
pub mod policy;
#[cfg(feature = "cuda")]
pub mod ppo;
pub mod rng;
#[cfg(feature = "cuda")]
pub mod runner;

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
pub use cuda_core::{Context as CudaContext, Stream as CudaStream};
#[cfg(feature = "cuda")]
pub use cutile;
#[cfg(feature = "cuda")]
pub use cutile::jit_cache;
#[cfg(feature = "cuda")]
pub use cutile::prelude::CudaGraph;
#[cfg(feature = "cuda")]
pub use cutile::tensor::Tensor as GpuTensor;

#[cfg(feature = "cuda")]
use cutile::prelude::*;

/// Convenient re-exports for building environments, policies, and trainers on Operant.
pub mod prelude {
    pub use crate::metrics::{
        EpisodeStats, MetricAgg, MetricSpec, MetricValue, PpoStats, SlotTag, TagAxisStats,
        TagGroupStats,
    };
    pub use crate::policy::{HostPolicy, ModelKind, PolicySet, PolicyWeights};
    pub use crate::rng::Xoshiro256PlusPlus;
    pub use crate::{ActionBranches, Error, Result};

    #[cfg(feature = "cuda")]
    pub use crate::cutile::prelude::{
        DeviceOp, IntoPartition, Partition, PartitionMut, PartitionOp, TileKernel,
    };
    #[cfg(feature = "cuda")]
    pub use crate::env::{
        DeviceError, Env, EnvHarness, EnvLayout, EnvSpec, ROW, RoleRange, Scope, SlotGrid, StepIo,
        StepSnapshot, copy_tensor_2d,
    };
    #[cfg(feature = "cuda")]
    pub use crate::policy::{MinGru, Mlp, Policy};
    #[cfg(feature = "cuda")]
    pub use crate::ppo::{Execution, Ppo, PpoBuilder, PpoConfig, Precision, RoleSelector};
    #[cfg(feature = "cuda")]
    pub use crate::runner::{
        BudgetRounding, RunControl, RunSummary, RunnerConfig, SampleCadence, StopReason, run_ppo,
    };
    #[cfg(feature = "cuda")]
    pub use crate::{
        CudaContext, CudaGraph, CudaStream, GpuTensor, enable_jit_cache, generics,
        is_cuda_available, tensor_from_host, tensor_to_host, zeros,
    };
}

/// Builds the `Vec<String>` generic-argument list expected by cuTile kernel launchers.
///
/// Accepts any mix of `usize`, `i32`, `&str`, and `bool` expressions, e.g.
/// `generics![A::TILE_NAME, A::TF32, BM, H, true]`.
#[macro_export]
macro_rules! generics {
    ($($x:expr),* $(,)?) => {
        vec![$(::std::string::ToString::to_string(&$x)),*]
    };
}

/// Errors returned by the trainer, envs, reporters and helpers.
#[derive(Debug)]
pub enum Error {
    /// A CUDA driver, allocation, JIT-compile or graph operation failed.
    #[cfg(feature = "cuda")]
    Device(cuda_async::error::DeviceError),
    /// Invalid configuration, shape or input.
    Config(String),
    /// A filesystem or stream I/O operation failed.
    Io(std::io::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cuda")]
            Self::Device(e) => write!(f, "CUDA error: {e}"),
            Self::Config(m) => write!(f, "invalid config: {m}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(feature = "cuda")]
impl From<cuda_async::error::DeviceError> for Error {
    fn from(err: cuda_async::error::DeviceError) -> Self {
        Self::Device(err)
    }
}

#[cfg(feature = "cuda")]
impl From<cuda_core::DriverError> for Error {
    fn from(err: cuda_core::DriverError) -> Self {
        Self::Device(cuda_async::error::DeviceError::Driver(err))
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Device(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::Config(_) => None,
        }
    }
}

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

/// Returns `true` if a CUDA device is available.
#[cfg(feature = "cuda")]
#[must_use]
pub fn is_cuda_available() -> bool {
    CudaContext::new(0).is_ok()
}

/// Enables cuTile's persistent, content-addressed on-disk cubin cache (`~/.cache/cutile/kernels`).
///
/// Idempotent: leaves any already-installed cache store untouched. Subsequent launches reuse
/// cached cubins keyed by Tile IR bytecode + GPU target + `tileiras` binary fingerprint.
#[cfg(feature = "cuda")]
pub fn enable_jit_cache() -> Result<()> {
    if !cutile::jit_cache::is_enabled() {
        cutile::jit_cache::enable_default()?;
    }
    Ok(())
}

/// Allocates a zero-filled device tensor on `stream`.
#[cfg(feature = "cuda")]
pub fn zeros<T: cuda_core::DType + cuda_core::DeviceCopy>(
    stream: &Arc<CudaStream>,
    shape: &[usize],
) -> Result<GpuTensor<T>> {
    Ok(cutile::api::zeros::<T>(shape).sync_on(stream)?)
}

/// Copies a device tensor back to the host on `stream` without consuming it.
#[cfg(feature = "cuda")]
pub fn tensor_to_host<T: cuda_core::DType>(
    tensor: &GpuTensor<T>,
    stream: &Arc<CudaStream>,
) -> Result<Vec<T>> {
    Ok(tensor.dup().to_host_vec().sync_on(stream)?)
}

/// Uploads a host slice into a device tensor of the given `shape` on `stream`.
#[cfg(feature = "cuda")]
pub fn tensor_from_host<T: cuda_core::DType + cuda_core::DeviceCopy>(
    stream: &Arc<CudaStream>,
    data: &[T],
    shape: &[usize],
) -> Result<GpuTensor<T>> {
    // cuTile computes contiguous strides from the last dimension using i32.
    let expected = shape
        .iter()
        .rev()
        .try_fold(1_i32, |stride, &dim| {
            stride.checked_mul(i32::try_from(dim).ok()?)
        })
        .ok_or_else(|| {
            Error::Config(format!(
                "tensor_from_host: shape {shape:?} exceeds i32 limits"
            ))
        })?;
    if expected as usize != data.len() {
        return Err(Error::Config(format!(
            "tensor_from_host: shape {shape:?} needs {expected} values, got {}",
            data.len()
        )));
    }
    let buf = cuda_core::DeviceBuffer::from_host(stream, data)?;
    Ok(GpuTensor::from_buffer(
        buf,
        shape.iter().map(|&d| d as i32).collect(),
    ))
}
