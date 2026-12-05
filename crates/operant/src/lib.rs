//! # Operant
//!
//! GPU-only reinforcement learning in pure Rust on [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust):
//! - Every GPU kernel ([`kernels`], [`env::cartpole_kernels`]) is Rust, JIT-compiled by cuTile (`bf16`/`f32` Tensor
//!   Core `mma`, recompute-fused MinGRU forward/backward, vectorized GAE/PPO, parallel Muon, `select` physics).
//! - Envs implement [`env::Env`]; [`ppo::Ppo`] captures rollout + learner into CUDA graphs, either strictly
//!   on-policy or double-buffered across two streams (`0` PCIe bytes per rollout step).

pub mod env;
pub mod kernels;
pub mod policy;
pub mod ppo;
pub mod rng;

use std::sync::Arc;

pub use cuda_core::{Context as CudaContext, Stream as CudaStream};
pub use cutile::prelude::CudaGraph;
pub use cutile::tensor::Tensor as GpuTensor;

use cutile::prelude::*;

/// Errors returned by the trainer, envs and helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A CUDA driver, allocation, JIT-compile or graph operation failed.
    Cuda(String),
    /// Invalid configuration, shape or input.
    Config(String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cuda(m) => write!(f, "CUDA error: {m}"),
            Self::Config(m) => write!(f, "invalid config: {m}"),
        }
    }
}

impl core::error::Error for Error {}

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

/// Maps a `cuda_core` / `cutile` error into [`Error::Cuda`].
pub fn map_cuda_err(err: impl core::fmt::Display) -> Error {
    Error::Cuda(err.to_string())
}

/// Returns `true` if a CUDA device is available.
#[must_use]
pub fn is_cuda_available() -> bool {
    CudaContext::new(0).is_ok()
}

/// Allocates a zero-filled device tensor on `stream`.
pub fn zeros<T: cuda_core::DType + cuda_core::DeviceCopy>(
    stream: &Arc<CudaStream>,
    shape: &[usize],
) -> Result<GpuTensor<T>> {
    cutile::api::zeros::<T>(shape)
        .sync_on(stream)
        .map_err(map_cuda_err)
}

/// Copies a device tensor back to the host on `stream` without consuming it.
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
