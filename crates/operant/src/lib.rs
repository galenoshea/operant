//! # Operant
//!
//! GPU-resident reinforcement learning in pure Rust on [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust):
//! - With the default `cuda` feature enabled, every GPU kernel runs in pure Rust JIT-compiled by cuTile (`bf16`/`f32`
//!   Tensor Core `mma`, recompute-fused MinGRU / MLP forward/backward, vectorized GAE/PPO, parallel Muon).
//! - With `default-features = false`, the crate exposes pure-CPU [`policy::HostPolicy`], [`policy::PolicyWeights`],
//!   and [`rng`] with **zero CUDA dependencies**, so trained checkpoints can run natively on macOS,
//!   Windows, or non-CUDA Linux machines.

#[cfg(feature = "cuda")]
pub mod env;
#[cfg(feature = "cuda")]
pub mod kernels;
pub mod metrics;
pub mod policy;
#[cfg(feature = "cuda")]
pub mod ppo;
pub mod rng;

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
pub use cuda_core::{Context as CudaContext, Stream as CudaStream};
#[cfg(feature = "cuda")]
pub use cutile::jit_cache;
#[cfg(feature = "cuda")]
pub use cutile::prelude::CudaGraph;
#[cfg(feature = "cuda")]
pub use cutile::tensor::Tensor as GpuTensor;

#[cfg(feature = "cuda")]
use cutile::prelude::*;

/// Errors returned by the trainer, envs, reporters and helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A CUDA driver, allocation, JIT-compile or graph operation failed.
    Cuda(String),
    /// Invalid configuration, shape or input.
    Config(String),
    /// A filesystem or stream I/O operation failed.
    Io(String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cuda(m) => write!(f, "CUDA error: {m}"),
            Self::Config(m) => write!(f, "invalid config: {m}"),
            Self::Io(m) => write!(f, "I/O error: {m}"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl core::error::Error for Error {}

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

/// Maps a `cuda_core` / `cutile` error into [`Error::Cuda`].
#[cfg(feature = "cuda")]
pub fn map_cuda_err(err: impl core::fmt::Display) -> Error {
    Error::Cuda(err.to_string())
}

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
    cutile::api::zeros::<T>(shape)
        .sync_on(stream)
        .map_err(map_cuda_err)
}

/// Copies a device tensor back to the host on `stream` without consuming it.
#[cfg(feature = "cuda")]
pub fn tensor_to_host<T: cuda_core::DType>(
    tensor: &GpuTensor<T>,
    stream: &Arc<CudaStream>,
) -> Result<Vec<T>> {
    tensor
        .dup()
        .to_host_vec()
        .sync_on(stream)
        .map_err(map_cuda_err)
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
    let buf = cuda_core::DeviceBuffer::from_host(stream, data).map_err(map_cuda_err)?;
    Ok(GpuTensor::from_buffer(
        buf,
        shape.iter().map(|&d| d as i32).collect(),
    ))
}
