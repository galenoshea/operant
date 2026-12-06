//! Policy traits, built-in GPU architectures (when `cuda` is enabled), and pure-CPU checkpoint / evaluation helpers.
//!
//! [`HostPolicy`] and [`PolicyWeights`] require no CUDA and work on any platform for running trained checkpoints.

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use tempfile::NamedTempFile;

use crate::{Error, Result};

const ROW: usize = 16;

/// Default recurrent hidden width.
pub const HIDDEN: usize = 32;
#[cfg(test)]
const ENC_LEN: usize = 16 * HIDDEN;
#[cfg(test)]
const GRU_LEN: usize = 2 * HIDDEN * 128;
#[cfg(test)]
const DEC_LEN: usize = HIDDEN * 16;
const MAGIC: &[u8; 8] = b"OPRNTPOL";
const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;
const HEADER_LEN_V1: usize = 16;
const HEADER_LEN_V2: usize = 20;

/// Trained MinGRU policy weights in the trainer's padded device layouts.
///
/// Supports `hidden ∈ {32, 64, 128}` and `obs_stride ∈ {16, 32, 64, 128}` (`obs_stride <= hidden`).
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyWeights {
    /// Recurrent hidden width (`32`, `64`, or `128`).
    pub hidden: usize,
    /// Power-of-two padded observation stride (`16`, `32`, `64`, or `128`).
    pub obs_stride: usize,
    /// Encoder `[obs_stride, hidden]`.
    pub enc: Vec<f32>,
    /// MinGRU `[2, hidden, 4 * hidden]`: per layer, columns `0..H` hidden, `H..2H` gate, `2H..3H` projection.
    pub gru: Vec<f32>,
    /// Decoder `[hidden, 16]`: columns `0..n_actions` action logits, column `n_actions` value.
    pub dec: Vec<f32>,
}

impl PolicyWeights {
    /// Validates default-width (`hidden = 32`, `obs_stride = 16`) tensor sizes.
    pub fn new(enc: Vec<f32>, gru: Vec<f32>, dec: Vec<f32>) -> Result<Self> {
        Self::with_dims(HIDDEN, ROW, enc, gru, dec)
    }

    /// Validates tensor sizes for explicit `(hidden, obs_stride)`.
    pub fn with_dims(
        hidden: usize,
        obs_stride: usize,
        enc: Vec<f32>,
        gru: Vec<f32>,
        dec: Vec<f32>,
    ) -> Result<Self> {
        if !matches!(hidden, 32 | 64 | 128) || !matches!(obs_stride, 16 | 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "unsupported PolicyWeights dims (hidden = {hidden}, obs_stride = {obs_stride})"
            )));
        }
        let enc_len = obs_stride * hidden;
        let gru_len = 2 * hidden * (4 * hidden);
        let dec_len = hidden * ROW;
        if enc.len() != enc_len || gru.len() != gru_len || dec.len() != dec_len {
            return Err(Error::Config(format!(
                "policy weight sizes {}/{}/{} != {enc_len}/{gru_len}/{dec_len}",
                enc.len(),
                gru.len(),
                dec.len()
            )));
        }
        Ok(Self {
            hidden,
            obs_stride,
            enc,
            gru,
            dec,
        })
    }

    /// Writes a binary checkpoint atomically via a temp file.
    ///
    /// Uses `v1` (`MAGIC | 1u32 | 32u32 | floats`) when `(hidden, obs_stride) == (32, 16)`, and
    /// `v2` (`MAGIC | 2u32 | hidden u32 | obs_stride u32 | floats`) otherwise.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let enc_len = self.obs_stride * self.hidden;
        let gru_len = 2 * self.hidden * (4 * self.hidden);
        let dec_len = self.hidden * ROW;
        if !matches!(self.hidden, 32 | 64 | 128)
            || !matches!(self.obs_stride, 16 | 32 | 64 | 128)
            || (self.enc.len(), self.gru.len(), self.dec.len()) != (enc_len, gru_len, dec_len)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid policy weight sizes",
            ));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let is_v1 = self.hidden == HIDDEN && self.obs_stride == ROW;
        let header_len = if is_v1 { HEADER_LEN_V1 } else { HEADER_LEN_V2 };
        let mut buf =
            Vec::with_capacity(header_len + size_of::<f32>() * (enc_len + gru_len + dec_len));
        buf.extend_from_slice(MAGIC);
        if is_v1 {
            buf.extend_from_slice(&VERSION_V1.to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        } else {
            buf.extend_from_slice(&VERSION_V2.to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_stride as u32).to_le_bytes());
        }
        for v in self.enc.iter().chain(&self.gru).chain(&self.dec) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut tmp = NamedTempFile::new_in(parent)?;
        tmp.write_all(&buf)?;
        tmp.persist(path)?;
        Ok(())
    }

    /// Loads and validates a `v1` or `v2` checkpoint written by [`Self::save`].
    pub fn load(path: &Path) -> Result<Self> {
        // Max v2 checkpoint size (hidden = 128, obs_stride = 128): ~600 KiB.
        const MAX_BYTES: u64 = 1024 * 1024;
        let mut bytes = Vec::new();
        fs::File::open(path)
            .and_then(|file| file.take(MAX_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        if bytes.len() < HEADER_LEN_V1 {
            return Err(Error::Config("checkpoint truncated".into()));
        }
        if &bytes[..8] != MAGIC {
            return Err(Error::Config(format!(
                "{} is not an Operant policy checkpoint",
                path.display()
            )));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let hidden = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let (obs_stride, body) = match version {
            VERSION_V1 => {
                if hidden != HIDDEN {
                    return Err(Error::Config(format!(
                        "unsupported v1 checkpoint hidden width {hidden}"
                    )));
                }
                (ROW, &bytes[HEADER_LEN_V1..])
            }
            VERSION_V2 => {
                if bytes.len() < HEADER_LEN_V2 {
                    return Err(Error::Config("v2 checkpoint truncated".into()));
                }
                let obs_stride =
                    u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
                (obs_stride, &bytes[HEADER_LEN_V2..])
            }
            other => {
                return Err(Error::Config(format!(
                    "unsupported checkpoint version {other}"
                )));
            }
        };
        if !matches!(hidden, 32 | 64 | 128) || !matches!(obs_stride, 16 | 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "unsupported checkpoint dims (hidden {hidden}, obs_stride {obs_stride})"
            )));
        }
        let enc_len = obs_stride * hidden;
        let gru_len = 2 * hidden * (4 * hidden);
        let dec_len = hidden * ROW;
        let (floats, rest) = body.as_chunks::<4>();
        if !rest.is_empty() || floats.len() != enc_len + gru_len + dec_len {
            return Err(Error::Config("checkpoint has the wrong size".into()));
        }
        let mut all = floats.iter().map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| all.by_ref().take(n).collect::<Vec<_>>();
        let (enc, gru, dec) = (take(enc_len), take(gru_len), take(dec_len));
        Self::with_dims(hidden, obs_stride, enc, gru, dec)
    }
}

/// Single-agent recurrent policy state (pure CPU, supports any `MinGru` hidden width and `1..=128` observations).
#[derive(Clone, Debug)]
pub struct HostPolicy {
    w: PolicyWeights,
    h1: Vec<f32>,
    h2: Vec<f32>,
    enc_buf: Vec<f32>,
    x1_buf: Vec<f32>,
    x2_buf: Vec<f32>,
}

/// Output of one [`HostPolicy::forward`] step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyOut {
    /// Action logits (`0` = push left, `1` = push right).
    pub logits: [f32; 2],
    /// Value estimate.
    pub value: f32,
}

impl PolicyOut {
    /// Most likely action.
    #[must_use]
    pub fn greedy(&self) -> u32 {
        u32::from(self.logits[1] > self.logits[0])
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

impl HostPolicy {
    /// Fresh policy with zeroed recurrent state.
    #[must_use]
    pub fn new(weights: PolicyWeights) -> Self {
        let h = weights.hidden;
        Self {
            w: weights,
            h1: vec![0.0; h],
            h2: vec![0.0; h],
            enc_buf: vec![0.0; h],
            x1_buf: vec![0.0; h],
            x2_buf: vec![0.0; h],
        }
    }

    /// Sets the recurrent state (e.g. to match a GPU rollout).
    pub fn set_hidden(&mut self, h1: [f32; HIDDEN], h2: [f32; HIDDEN]) {
        if self.w.hidden == HIDDEN {
            self.h1.copy_from_slice(&h1);
            self.h2.copy_from_slice(&h2);
        }
    }

    /// One step for 4-feature binary observations. `terminated` clears the recurrent state (truncation does not).
    pub fn forward(&mut self, obs: [f32; 4], terminated: bool) -> PolicyOut {
        let (logits, value) = self.forward_slice(&obs, 2, terminated);
        PolicyOut {
            logits: [logits[0], logits[1]],
            value,
        }
    }

    /// Generalized single-agent forward pass for `1..=obs_stride` observations and `2..=15` discrete actions.
    pub fn forward_slice(
        &mut self,
        obs: &[f32],
        n_actions: usize,
        terminated: bool,
    ) -> (Vec<f32>, f32) {
        let h = self.w.hidden;
        if terminated {
            self.h1.fill(0.0);
            self.h2.fill(0.0);
        }
        let d = obs.len().min(self.w.obs_stride);
        for (j, e) in self.enc_buf.iter_mut().enumerate() {
            *e = (0..d).map(|k| obs[k] * self.w.enc[k * h + j]).sum();
        }
        min_gru_into(
            &self.w.gru,
            h,
            0,
            &self.enc_buf,
            &mut self.h1,
            &mut self.x1_buf,
        );
        min_gru_into(
            &self.w.gru,
            h,
            1,
            &self.x1_buf,
            &mut self.h2,
            &mut self.x2_buf,
        );
        let x2 = &self.x2_buf;
        let dec = &self.w.dec;
        let dot = |col: usize| (0..h).map(|k| x2[k] * dec[k * ROW + col]).sum();
        let act = n_actions.min(ROW - 1);
        let logits = (0..act).map(dot).collect();
        (logits, dot(act))
    }
}

// ---------------------------------------------------------------------------
// GPU Policy trait + built-in MinGru and Mlp architectures (Muon-only)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu {
    use std::sync::Arc;

    use cuda_async::cuda_graph::Scope;
    use cuda_async::error::DeviceError;
    use cutile::core::bf16;
    use cutile::prelude::*;
    use cutile::tile_kernel::CompileOptions;

    use super::{HIDDEN, PolicyWeights};
    use crate::env::ROW;
    use crate::kernels::{
        copy_row, copy_w_all, dec_bwd, dec_fwd, enc_gru1_fwd, gru1_enc_bwd_fused, gru2_bwd_fused,
        gru2_fwd, mingru_infer, mlp_bwd, mlp_fwd, mlp_infer, mlp_muon_mat, mlp_reduce_mat,
        muon_step_all, policy_step_bin, reduce_all_grads,
    };
    use crate::rng::Xoshiro256PlusPlus;
    use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host, tensor_to_host, zeros};

    mod sealed {
        pub trait Sealed {}
        impl Sealed for f32 {}
        impl Sealed for cutile::core::bf16 {}
    }

    /// Activation element type supported by GPU policies ([`f32`] or [`bf16`]).
    pub trait Elem:
        sealed::Sealed + cuda_core::DType + cuda_core::DeviceCopy + Send + 'static
    {
        /// cuTile element type name (`"f32"` or `"bf16"`).
        const TILE_NAME: &'static str;
        /// Whether Tensor Core `mma` converts operands to `tf32` (`"true"` for `f32`, `"false"` for `bf16`).
        const TF32: &'static str;
        /// Rollout policy kernel occupancy target (`2` for `f32`, `4` for `bf16`).
        const POL_OCC: i32;
        /// Optional occupancy target for `dec_bwd` (`Some(2)` for `f32`, `None` for `bf16`).
        const DEC_BWD_OCC: Option<i32>;
        /// Whether this activation type maintains a separate shadow weight buffer (`true` for `bf16`).
        const NEEDS_SHADOW: bool;
        /// Converts a host `f32` value into `Self`.
        fn from_f32(v: f32) -> Self;
        /// Selects the weight tensor read by rollout / forward / backward kernels (`master` for `f32`, `shadow` for `bf16`).
        fn active_weights<'a>(
            master: &'a GpuTensor<f32>,
            shadow: &'a GpuTensor<Self>,
        ) -> &'a GpuTensor<Self>;
    }

    impl Elem for f32 {
        const TILE_NAME: &'static str = "f32";
        const TF32: &'static str = "true";
        const POL_OCC: i32 = 2;
        const DEC_BWD_OCC: Option<i32> = Some(2);
        const NEEDS_SHADOW: bool = false;

        fn from_f32(v: f32) -> Self {
            v
        }

        fn active_weights<'a>(
            master: &'a GpuTensor<f32>,
            _shadow: &'a GpuTensor<Self>,
        ) -> &'a GpuTensor<Self> {
            master
        }
    }

    impl Elem for bf16 {
        const TILE_NAME: &'static str = "bf16";
        const TF32: &'static str = "false";
        const POL_OCC: i32 = 4;
        const DEC_BWD_OCC: Option<i32> = None;
        const NEEDS_SHADOW: bool = true;

        fn from_f32(v: f32) -> Self {
            bf16::from_f32(v)
        }

        fn active_weights<'a>(
            _master: &'a GpuTensor<f32>,
            shadow: &'a GpuTensor<Self>,
        ) -> &'a GpuTensor<Self> {
            shadow
        }
    }

    /// Static dimensions and optimizer constants passed to [`Policy::build`].
    #[derive(Clone, Copy, Debug)]
    pub struct PolicyBuildSpec {
        /// Index of this policy (`0..num_policies`) when training multiple independent policies.
        pub policy_index: usize,
        /// Total parallel agents.
        pub agents: usize,
        /// Rollout horizon `T` (`16`, `32`, or `64`).
        pub horizon: usize,
        /// Block-time-major groups (`4` agents each) per minibatch.
        pub nb: usize,
        /// Weight-gradient partial chunks per minibatch (`64` or `128`).
        pub ch: usize,
        /// Active observation dimensions (`1..=128`).
        pub obs_dim: usize,
        /// Power-of-two padded observation stride (`16`, `32`, `64`, or `128`).
        pub obs_stride: usize,
        /// Discrete actions (`2..=15`).
        pub n_actions: usize,
        /// Whether the environment writes dynamic legal-action masks to `StepIo::mask`.
        pub uses_action_mask: bool,
        /// Number of rollout slots (`1` for sync, `2` for async).
        pub num_slots: usize,
        /// Whether async rollout weight snapshotting is active.
        pub async_rollout: bool,
        /// Weight initialization seed.
        pub seed: u64,
        /// Global gradient-norm clip threshold.
        pub max_grad_norm: f32,
        /// Muon Nesterov momentum.
        pub momentum: f32,
    }

    /// Device buffers passed into [`PolicyState::record_fused_rollout_step`] for fused rollout fast paths.
    #[derive(Debug)]
    pub struct FusedRolloutCtx<'a, A: Elem> {
        /// Rollout step index (`0..horizon`).
        pub t: i32,
        /// Block-time-major rollout observations `[A/4, TB, O]`.
        pub slot_obs: &'a mut GpuTensor<A>,
        /// Block-time-major rollout aux `[A/4, TB, 8]`.
        pub slot_aux: &'a mut GpuTensor<f32>,
        /// Block-time-major rollout terminal flags `[A/4, TB, 1]`.
        pub slot_term: &'a mut GpuTensor<A>,
        /// Sampled actions `[A, 1]`.
        pub act: &'a mut GpuTensor<f32>,
        /// Compact per-agent episode stats `[A, 8]`.
        pub pst: &'a mut GpuTensor<f32>,
        /// Current env observations `[A, O]`.
        pub obs: &'a GpuTensor<f32>,
        /// Previous step rewards `[A, 1]`.
        pub rew: &'a GpuTensor<f32>,
        /// Previous step terminal flags `[A, 1]`.
        pub term: &'a GpuTensor<f32>,
        /// Previous step truncation flags `[A, 1]`.
        pub trunc: &'a GpuTensor<f32>,
        /// Legal-action mask `[A, 16]`.
        pub mask: &'a GpuTensor<f32>,
    }

    /// Device buffers passed into [`PolicyState::record_forward`].
    #[derive(Debug)]
    pub struct ForwardCtx<'a, A: Elem> {
        /// Rollout slot index (`0` for sync, `0` or `1` for async).
        pub slot_idx: usize,
        /// Starting block-time-major group index for this minibatch.
        pub a0b: i32,
        /// Rollout observations `[A/4, TB, O]`.
        pub slot_obs: &'a GpuTensor<A>,
        /// Rollout terminal flags `[A/4, TB, 1]`.
        pub slot_term: &'a GpuTensor<A>,
        /// Output logits + value `[NB, TB, 16]` (`f32`).
        pub dec_out: &'a mut GpuTensor<f32>,
    }

    /// Device buffers passed into [`PolicyState::record_backward_and_step`].
    #[derive(Debug)]
    pub struct BackwardCtx<'a, A: Elem> {
        /// Starting block-time-major group index for this minibatch.
        pub a0b: i32,
        /// Rollout observations `[A/4, TB, O]`.
        pub slot_obs: &'a GpuTensor<A>,
        /// Rollout terminal flags `[A/4, TB, 1]`.
        pub slot_term: &'a GpuTensor<A>,
        /// Loss gradient w.r.t. decoder outputs `[NB, TB, 16]`.
        pub gdec: &'a GpuTensor<A>,
        /// Current learning rate scalar `[1]` (`f32`).
        pub lr: &'a GpuTensor<f32>,
    }

    /// Specification for a GPU policy network trained by [`crate::ppo::Ppo`].
    ///
    /// Built-in policies: [`MinGru`] (2-layer recurrent MinGRU) and [`Mlp`] (2-layer feedforward SiLU MLP).
    pub trait Policy: Sized + 'static {
        /// Allocated device state (weights, Muon momentum, recurrent state, scratch) for activation type `A`.
        type State<A: Elem>: PolicyState<A>;

        /// Allocates and initializes device state on `stream`.
        fn build<A: Elem>(
            &self,
            stream: &Arc<CudaStream>,
            spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>>;
    }

    /// Device-resident policy state recorded into [`crate::ppo::Ppo`]'s CUDA graphs.
    pub trait PolicyState<A: Elem>: 'static {
        /// Copies active learner weights into the async rollout weight snapshot (called only in `Execution::Async`).
        fn record_sync_rollout_weights(
            &mut self,
            scope: &Scope,
        ) -> core::result::Result<(), DeviceError>;

        /// Saves initial recurrent state for `slot_idx` before a rollout begins (default: no-op for feedforward models).
        fn record_save_rollout_state(
            &mut self,
            _scope: &Scope,
            _slot_idx: usize,
        ) -> core::result::Result<(), DeviceError> {
            Ok(())
        }

        /// Returns `true` if [`Self::record_fused_rollout_step`] handles rollout steps without calling
        /// `Ppo`'s generic categorical sampler (allows skipping the rollout mask buffer on unmasked binary fast paths).
        fn uses_fused_rollout(&self) -> bool {
            false
        }

        /// Optional single-kernel fused rollout step (inference + sampling + stats + recording).
        /// Returning `None` runs [`Self::record_infer`] followed by `Ppo`'s built-in masked categorical sampler.
        fn record_fused_rollout_step(
            &mut self,
            _scope: &Scope,
            _ctx: FusedRolloutCtx<'_, A>,
        ) -> Option<core::result::Result<(), DeviceError>> {
            None
        }

        /// Single-step policy inference during rollout: reads `obs [A, O]` and `term [A, 1]`, updates any recurrent
        /// state (clearing on `term > 0.5`), and writes `[A, 16]` logits + value into `dec_out`.
        fn record_infer(
            &mut self,
            scope: &Scope,
            obs: &GpuTensor<f32>,
            term: &GpuTensor<f32>,
            dec_out: &mut GpuTensor<f32>,
        ) -> core::result::Result<(), DeviceError>;

        /// Minibatch forward pass writing `[NB, TB, 16]` `f32` logits + value into `ctx.dec_out`.
        fn record_forward(
            &mut self,
            scope: &Scope,
            ctx: ForwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError>;

        /// Backward pass from `ctx.gdec`, global gradient-norm clip, and Muon weight update using `ctx.lr`.
        fn record_backward_and_step(
            &mut self,
            scope: &Scope,
            ctx: BackwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError>;

        /// Exports trained weights as [`PolicyWeights`] when supported (e.g. `MinGru` with `hidden == 32`).
        fn export_weights(&self, _stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
            Err(Error::Config(
                "PolicyWeights export is only supported for MinGru(hidden = 32, obs_dim <= 16)"
                    .into(),
            ))
        }

        /// Debug helper for exporting slot-0 initial recurrent states (`f32` only).
        #[doc(hidden)]
        fn debug_slot0_states(&self, _stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 2]> {
            Err(Error::Config(
                "debug_slot0_states requires recurrent f32 policy".into(),
            ))
        }
    }

    fn ge(dtype: &str, v: &[usize]) -> Vec<String> {
        let mut out = Vec::with_capacity(v.len() + 1);
        out.push(dtype.to_string());
        out.extend(v.iter().map(ToString::to_string));
        out
    }

    fn ge_mma(dtype: &str, tf32: &str, v: &[usize]) -> Vec<String> {
        let mut out = Vec::with_capacity(v.len() + 2);
        out.push(dtype.to_string());
        out.push(tf32.to_string());
        out.extend(v.iter().map(ToString::to_string));
        out
    }

    fn g(v: &[usize]) -> Vec<String> {
        v.iter().map(ToString::to_string).collect()
    }

    fn init_shadow<A: Elem>(
        stream: &Arc<CudaStream>,
        master: &[f32],
        shape: &[usize],
    ) -> Result<GpuTensor<A>> {
        if A::NEEDS_SHADOW {
            let data: Vec<A> = master.iter().map(|&v| A::from_f32(v)).collect();
            tensor_from_host(stream, &data, shape)
        } else {
            zeros(stream, shape)
        }
    }

    const RBM: usize = 16;
    const B_BLK: usize = 4;

    /// 2-layer recurrent MinGRU policy (`Encoder -> 2× MinGRU(hidden) -> Decoder`, no biases, Muon optimizer).
    #[derive(Clone, Debug, PartialEq)]
    pub struct MinGru {
        /// Recurrent hidden width (`32`, `64`, or `128`; default `32`).
        pub hidden: usize,
        /// Optional initial checkpoints used to warm-start policy `0..num_policies` instead of
        /// random initialization (when shorter than `num_policies`, falls back to index `0`).
        pub initial_weights: Vec<PolicyWeights>,
    }

    impl Default for MinGru {
        fn default() -> Self {
            Self {
                hidden: HIDDEN,
                initial_weights: Vec::new(),
            }
        }
    }

    impl MinGru {
        /// Creates a `MinGru` policy with the given hidden width (`32`, `64`, or `128`).
        #[must_use]
        pub const fn with_hidden(hidden: usize) -> Self {
            Self {
                hidden,
                initial_weights: Vec::new(),
            }
        }

        /// Warm-starts training from saved [`PolicyWeights`] instead of random initialization.
        ///
        /// Pass one checkpoint to seed all policies, or one per independent policy (`0..num_policies`).
        #[must_use]
        pub fn with_initial_weights(mut self, weights: Vec<PolicyWeights>) -> Self {
            self.initial_weights = weights;
            self
        }
    }

    /// Packs exported [`PolicyWeights`] back into the `[16, H, H]` device weight layout.
    fn pack_mingru_weights(w: &PolicyWeights, h: usize, obs_stride: usize) -> Result<Vec<f32>> {
        if w.hidden != h || w.obs_stride != obs_stride {
            return Err(Error::Config(format!(
                "warm-start PolicyWeights dims (hidden={}, obs_stride={}) do not match policy (hidden={h}, obs_stride={obs_stride})",
                w.hidden, w.obs_stride
            )));
        }
        let mut out = vec![0.0_f32; 16 * h * h];
        let mut set = |slot: usize, k: usize, j: usize, val: f32| {
            out[(slot * h + k) * h + j] = val;
        };
        for k in 0..obs_stride {
            for j in 0..h {
                set(8, k, j, w.enc[k * h + j]);
            }
        }
        let gru_cols = 4 * h;
        for layer in 0..2 {
            for k in 0..h {
                let row = (layer * h + k) * gru_cols;
                for j in 0..(3 * h) {
                    set(layer * 4 + j / h, k, j % h, w.gru[row + j]);
                }
            }
        }
        for k in 0..h {
            for j in 0..ROW {
                set(12, k, j, w.dec[k * ROW + j]);
            }
        }
        Ok(out)
    }

    /// Device state for [`MinGru`].
    pub struct MinGruState<A: Elem> {
        spec: PolicyBuildSpec,
        h: usize,
        tb: usize,
        tc: usize,
        dec_r: usize,
        dec_nr: usize,
        scale_enc: f32,
        scale_gru: f32,
        w_all: GpuTensor<f32>,
        m_all: GpuTensor<f32>,
        shadow: GpuTensor<A>,
        rollout_w: Option<GpuTensor<A>>,
        h1: GpuTensor<A>,
        h2: GpuTensor<A>,
        slot_st1: Vec<GpuTensor<A>>,
        slot_st2: Vec<GpuTensor<A>>,
        enc: GpuTensor<A>,
        hp1: GpuTensor<A>,
        x1: GpuTensor<A>,
        hp2: GpuTensor<A>,
        x2: GpuTensor<A>,
        gx1: GpuTensor<A>,
        gx2: GpuTensor<A>,
        dwe: GpuTensor<f32>,
        dwg1: [GpuTensor<f32>; 3],
        dwg2: [GpuTensor<f32>; 3],
        dwd: GpuTensor<f32>,
        g_all: GpuTensor<f32>,
        norm_parts: GpuTensor<f32>,
    }

    impl<A: Elem> MinGruState<A> {}

    fn init_mingru_weights(seed: u64, h: usize, obs_dim: usize, n_act: usize) -> Vec<f32> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut w = vec![0.0_f32; 16 * h * h];
        let at = |slot: usize, k: usize, j: usize| (slot * h + k) * h + j;
        let b_enc = core::f32::consts::SQRT_2 / (obs_dim as f32).sqrt();
        for k in 0..obs_dim {
            for j in 0..h {
                w[at(8, k, j)] = rng.uniform_f32(-b_enc, b_enc);
            }
        }
        let b_gru = 1.0 / (h as f32).sqrt();
        for layer in 0..2 {
            for k in 0..h {
                for j in 0..3 * h {
                    w[at(layer * 4 + j / h, k, j % h)] = rng.uniform_f32(-b_gru, b_gru);
                }
            }
        }
        for k in 0..h {
            for j in 0..=n_act {
                w[at(12, k, j)] = rng.uniform_f32(-b_gru, b_gru);
            }
        }
        w
    }

    impl Policy for MinGru {
        type State<A: Elem> = MinGruState<A>;

        fn build<A: Elem>(
            &self,
            stream: &Arc<CudaStream>,
            spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>> {
            let h = self.hidden;
            if !matches!(h, 32 | 64 | 128) {
                return Err(Error::Config(format!(
                    "MinGru hidden must be 32, 64, or 128, got {h}"
                )));
            }
            if spec.obs_stride > h {
                return Err(Error::Config(format!(
                    "MinGru requires obs_dim ({}, stride {}) <= hidden ({h}); increase MinGru::with_hidden or use Mlp",
                    spec.obs_dim, spec.obs_stride
                )));
            }
            let tb = spec.horizon * B_BLK;
            let tc = spec.horizon / 4;
            let dec_r = tb.min(128);
            let dec_nr = tb / dec_r;
            let w_host = if let Some(init_w) = self
                .initial_weights
                .get(spec.policy_index)
                .or_else(|| self.initial_weights.first())
            {
                pack_mingru_weights(init_w, h, spec.obs_stride)?
            } else {
                init_mingru_weights(spec.seed, h, spec.obs_dim, spec.n_actions)
            };
            let act = || zeros(stream, &[spec.nb, tb, h]);
            let dw = || zeros(stream, &[spec.ch, h, h]);
            let mut slot_st1 = Vec::with_capacity(spec.num_slots);
            let mut slot_st2 = Vec::with_capacity(spec.num_slots);
            for _ in 0..spec.num_slots {
                slot_st1.push(zeros(stream, &[spec.agents, h])?);
                slot_st2.push(zeros(stream, &[spec.agents, h])?);
            }
            Ok(MinGruState {
                spec,
                h,
                tb,
                tc,
                dec_r,
                dec_nr,
                scale_enc: (h as f32 / spec.obs_dim as f32).sqrt(),
                scale_gru: 3.0_f32.sqrt(),
                w_all: tensor_from_host(stream, &w_host, &[16, h, h])?,
                m_all: zeros(stream, &[16, h, h])?,
                shadow: init_shadow(stream, &w_host, &[16, h, h])?,
                rollout_w: if spec.async_rollout {
                    Some(zeros(stream, &[16, h, h])?)
                } else {
                    None
                },
                h1: zeros(stream, &[spec.agents, h])?,
                h2: zeros(stream, &[spec.agents, h])?,
                slot_st1,
                slot_st2,
                enc: act()?,
                hp1: act()?,
                x1: act()?,
                hp2: act()?,
                x2: act()?,
                gx1: act()?,
                gx2: act()?,
                dwe: zeros(stream, &[spec.ch, spec.obs_stride, h])?,
                dwg1: [dw()?, dw()?, dw()?],
                dwg2: [dw()?, dw()?, dw()?],
                dwd: zeros(stream, &[spec.ch, h, ROW])?,
                g_all: zeros(stream, &[8, h, h])?,
                norm_parts: zeros(stream, &[8, h / 4])?,
            })
        }
    }

    impl<A: Elem> PolicyState<A> for MinGruState<A> {
        fn record_sync_rollout_weights(
            &mut self,
            scope: &Scope,
        ) -> core::result::Result<(), DeviceError> {
            let Some(dst) = &mut self.rollout_w else {
                return Ok(());
            };
            let src = A::active_weights(&self.w_all, &self.shadow);
            // SAFETY: both `dst` and `src` have shape `[16, h, h]`.
            let op = unsafe { copy_w_all(dst.partition([1, self.h, self.h]), src) };
            scope.record(op.generics(ge(A::TILE_NAME, &[self.h])))?;
            Ok(())
        }

        fn record_save_rollout_state(
            &mut self,
            scope: &Scope,
            slot_idx: usize,
        ) -> core::result::Result<(), DeviceError> {
            // SAFETY: `slot_st1`/`slot_st2` and `h1`/`h2` have shape `[agents, h]` with `agents % RBM == 0`.
            unsafe {
                scope.record(
                    copy_row(
                        (&mut self.slot_st1[slot_idx]).partition([RBM, self.h]),
                        &self.h1,
                    )
                    .generics(ge(A::TILE_NAME, &[RBM, self.h])),
                )?;
                scope.record(
                    copy_row(
                        (&mut self.slot_st2[slot_idx]).partition([RBM, self.h]),
                        &self.h2,
                    )
                    .generics(ge(A::TILE_NAME, &[RBM, self.h])),
                )?;
            }
            Ok(())
        }

        fn uses_fused_rollout(&self) -> bool {
            self.spec.n_actions == 2
                && !self.spec.uses_action_mask
                && self.spec.obs_stride == ROW
                && self.h == HIDDEN
        }

        fn record_fused_rollout_step(
            &mut self,
            scope: &Scope,
            ctx: FusedRolloutCtx<'_, A>,
        ) -> Option<core::result::Result<(), DeviceError>> {
            if !self.uses_fused_rollout() {
                return None;
            }
            let bg = RBM / B_BLK;
            let w = self
                .rollout_w
                .as_ref()
                .unwrap_or_else(|| A::active_weights(&self.w_all, &self.shadow));
            // SAFETY: validated `agents % RBM == 0`, `obs_stride == ROW == 16`, `h == 32`, `n_actions == 2`.
            let res = unsafe {
                scope.record(
                    policy_step_bin(
                        ctx.slot_obs.partition([bg, self.tb, ROW]),
                        ctx.slot_aux.partition([bg, self.tb, 8]),
                        ctx.slot_term.partition([bg, self.tb, 1]),
                        ctx.act.partition([RBM, 1]),
                        ctx.pst.partition([RBM, 8]),
                        (&mut self.h1).partition([RBM, self.h]),
                        (&mut self.h2).partition([RBM, self.h]),
                        ctx.obs,
                        ctx.rew,
                        ctx.term,
                        ctx.trunc,
                        ctx.mask,
                        w,
                        ctx.t,
                    )
                    .generics(ge_mma(
                        A::TILE_NAME,
                        A::TF32,
                        &[RBM, bg, B_BLK, self.tb, self.h, ROW, ROW],
                    ))
                    .compile_options(CompileOptions::new().occupancy(A::POL_OCC)),
                )
            };
            Some(res.map(|_| ()))
        }

        fn record_infer(
            &mut self,
            scope: &Scope,
            obs: &GpuTensor<f32>,
            term: &GpuTensor<f32>,
            dec_out: &mut GpuTensor<f32>,
        ) -> core::result::Result<(), DeviceError> {
            let w = self
                .rollout_w
                .as_ref()
                .unwrap_or_else(|| A::active_weights(&self.w_all, &self.shadow));
            // SAFETY: `agents % RBM == 0`, `obs` is `[agents, obs_stride]`, `h1`/`h2` are `[agents, h]`, `w` is `[16, h, h]`.
            let op = unsafe {
                mingru_infer(
                    dec_out.partition([RBM, ROW]),
                    (&mut self.h1).partition([RBM, self.h]),
                    (&mut self.h2).partition([RBM, self.h]),
                    obs,
                    term,
                    w,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[RBM, self.h, self.spec.obs_stride],
                ))
            };
            if self.h == HIDDEN {
                scope.record(op.compile_options(CompileOptions::new().occupancy(A::POL_OCC)))?;
            } else {
                scope.record(op)?;
            }
            Ok(())
        }

        fn record_forward(
            &mut self,
            scope: &Scope,
            ctx: ForwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError> {
            let w = A::active_weights(&self.w_all, &self.shadow);
            let st1 = &self.slot_st1[ctx.slot_idx];
            let st2 = &self.slot_st2[ctx.slot_idx];
            let occ2 = || CompileOptions::new().occupancy(2);
            // SAFETY: all tensor shapes match `MinGru::build` and `PolicyBuildSpec` tiling contracts.
            unsafe {
                let op1 = enc_gru1_fwd(
                    (&mut self.enc).partition([1, self.tb, self.h]),
                    (&mut self.hp1).partition([1, self.tb, self.h]),
                    (&mut self.x1).partition([1, self.tb, self.h]),
                    ctx.slot_obs,
                    ctx.slot_term,
                    st1,
                    w,
                    ctx.a0b,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[B_BLK, self.tb, self.tc, self.h, self.spec.obs_stride],
                ));
                if self.h == HIDDEN {
                    scope.record(op1.compile_options(occ2()))?;
                } else {
                    scope.record(op1)?;
                }

                let op2 = gru2_fwd(
                    (&mut self.hp2).partition([1, self.tb, self.h]),
                    (&mut self.x2).partition([1, self.tb, self.h]),
                    &self.x1,
                    ctx.slot_term,
                    st2,
                    w,
                    ctx.a0b,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[B_BLK, self.tb, self.tc, self.h],
                ));
                if self.h == HIDDEN {
                    scope.record(op2.compile_options(occ2()))?;
                } else {
                    scope.record(op2)?;
                }

                scope.record(
                    dec_fwd(ctx.dec_out.partition([1, self.tb, ROW]), &self.x2, w).generics(
                        ge_mma(
                            A::TILE_NAME,
                            A::TF32,
                            &[self.tb, self.dec_r, self.dec_nr, self.h],
                        ),
                    ),
                )?;
            }
            Ok(())
        }

        fn record_backward_and_step(
            &mut self,
            scope: &Scope,
            ctx: BackwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError> {
            let ni = self.spec.nb / self.spec.ch;
            let occ2 = || CompileOptions::new().occupancy(2);
            let w = A::active_weights(&self.w_all, &self.shadow);
            // SAFETY: all tensor shapes match `MinGru::build` and `PolicyBuildSpec` tiling contracts.
            unsafe {
                let dec_bwd_op = dec_bwd(
                    (&mut self.gx2).partition([ni, self.tb, self.h]),
                    (&mut self.dwd).partition([1, self.h, ROW]),
                    ctx.gdec,
                    &self.x2,
                    w,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[self.tb, self.dec_r, self.dec_nr, self.h, ni],
                ));
                if self.h == HIDDEN
                    && let Some(occ) = A::DEC_BWD_OCC
                {
                    scope
                        .record(dec_bwd_op.compile_options(CompileOptions::new().occupancy(occ)))?;
                } else {
                    scope.record(dec_bwd_op)?;
                }

                let [d2h, d2g, d2p] = &mut self.dwg2;
                let op_g2 = gru2_bwd_fused(
                    (&mut self.gx1).partition([ni, self.tb, self.h]),
                    d2h.partition([1, self.h, self.h]),
                    d2g.partition([1, self.h, self.h]),
                    d2p.partition([1, self.h, self.h]),
                    &self.gx2,
                    &self.x1,
                    &self.hp2,
                    ctx.slot_term,
                    w,
                    ctx.a0b,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[B_BLK, self.tb, self.tc, self.h, ni],
                ));
                if self.h == HIDDEN {
                    scope.record(op_g2.compile_options(occ2()))?;
                } else {
                    scope.record(op_g2)?;
                }

                let [d1h, d1g, d1p] = &mut self.dwg1;
                let op_g1 = gru1_enc_bwd_fused(
                    d1h.partition([1, self.h, self.h]),
                    d1g.partition([1, self.h, self.h]),
                    d1p.partition([1, self.h, self.h]),
                    (&mut self.dwe).partition([1, self.spec.obs_stride, self.h]),
                    &self.gx1,
                    &self.enc,
                    &self.hp1,
                    ctx.slot_obs,
                    ctx.slot_term,
                    w,
                    ctx.a0b,
                    self.spec.obs_dim as i32,
                )
                .generics(ge_mma(
                    A::TILE_NAME,
                    A::TF32,
                    &[B_BLK, self.tb, self.tc, self.h, self.spec.obs_stride, ni],
                ));
                if self.h == HIDDEN {
                    scope.record(op_g1.compile_options(occ2()))?;
                } else {
                    scope.record(op_g1)?;
                }

                let ([d1h, d1g, d1p], [d2h, d2g, d2p]) = (&self.dwg1, &self.dwg2);
                scope.record(
                    reduce_all_grads(
                        (&mut self.g_all).partition([1, 4, self.h]),
                        (&mut self.norm_parts).partition([1, 1]),
                        d1h,
                        d1g,
                        d1p,
                        d2h,
                        d2g,
                        d2p,
                        &self.dwe,
                        &self.dwd,
                    )
                    .generics(g(&[
                        self.spec.ch,
                        self.spec.ch / 64,
                        self.h,
                        self.spec.obs_stride,
                    ])),
                )?;

                scope.record(
                    muon_step_all(
                        (&mut self.w_all).partition([4, self.h, self.h]),
                        (&mut self.m_all).partition([4, self.h, self.h]),
                        (&mut self.shadow).partition([4, self.h, self.h]),
                        &self.g_all,
                        &self.norm_parts,
                        ctx.lr,
                        self.spec.max_grad_norm,
                        self.scale_gru,
                        self.scale_enc,
                        self.spec.momentum,
                    )
                    .generics(ge_mma(
                        A::TILE_NAME,
                        A::TF32,
                        &[self.h, self.h / 4],
                    )),
                )?;
            }
            Ok(())
        }

        fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
            let h = self.h;
            let obs_stride = self.spec.obs_stride;
            let w = tensor_to_host(&self.w_all, stream)?;
            let at = |slot: usize, k: usize, j: usize| w[(slot * h + k) * h + j];
            let enc = (0..obs_stride)
                .flat_map(|k| (0..h).map(move |j| at(8, k, j)))
                .collect();
            let gru_cols = 4 * h;
            let gru = (0..2)
                .flat_map(|layer| (0..h).map(move |k| (layer, k)))
                .flat_map(|(layer, k)| {
                    (0..gru_cols).map(move |j| {
                        if j < 3 * h {
                            at(layer * 4 + j / h, k, j % h)
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let dec = (0..h)
                .flat_map(|k| (0..ROW).map(move |j| at(12, k, j)))
                .collect();
            PolicyWeights::with_dims(h, obs_stride, enc, gru, dec)
        }

        fn debug_slot0_states(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 2]> {
            if A::NEEDS_SHADOW {
                return Err(Error::Config(
                    "debug_slot0_states requires Precision::Fp32".into(),
                ));
            }
            let st1_any: &dyn core::any::Any = &self.slot_st1[0];
            let st2_any: &dyn core::any::Any = &self.slot_st2[0];
            let (Some(s1), Some(s2)) = (
                st1_any.downcast_ref::<GpuTensor<f32>>(),
                st2_any.downcast_ref::<GpuTensor<f32>>(),
            ) else {
                return Err(Error::Config("expected f32 recurrent states".into()));
            };
            Ok([tensor_to_host(s1, stream)?, tensor_to_host(s2, stream)?])
        }
    }

    /// 2-layer feedforward SiLU MLP policy (`obs -> H -> H -> 16`, no biases, Muon optimizer).
    ///
    /// Faster than [`MinGru`] on Markov environments that don't need recurrence, and supports any `obs_dim` in `1..=128`
    /// regardless of `hidden`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Mlp {
        /// Hidden width for both layers (`32`, `64`, or `128`; default `64`).
        pub hidden: usize,
    }

    impl Default for Mlp {
        fn default() -> Self {
            Self { hidden: 64 }
        }
    }

    impl Mlp {
        /// Creates an `Mlp` policy with the given hidden width (`32`, `64`, or `128`).
        #[must_use]
        pub const fn with_hidden(hidden: usize) -> Self {
            Self { hidden }
        }
    }

    /// Device state for [`Mlp`].
    pub struct MlpState<A: Elem> {
        spec: PolicyBuildSpec,
        h: usize,
        tb: usize,
        r: usize,
        nr: usize,
        scale_w1: f32,
        w1: GpuTensor<f32>,
        w2: GpuTensor<f32>,
        w3: GpuTensor<f32>,
        m1: GpuTensor<f32>,
        m2: GpuTensor<f32>,
        m3: GpuTensor<f32>,
        sh1: GpuTensor<A>,
        sh2: GpuTensor<A>,
        sh3: GpuTensor<A>,
        rollout_w: Option<[GpuTensor<A>; 3]>,
        z1: GpuTensor<A>,
        z2: GpuTensor<A>,
        dw1: GpuTensor<f32>,
        dw2: GpuTensor<f32>,
        dw3: GpuTensor<f32>,
        g1: GpuTensor<f32>,
        g2: GpuTensor<f32>,
        g3: GpuTensor<f32>,
        n1: GpuTensor<f32>,
        n2: GpuTensor<f32>,
        n3: GpuTensor<f32>,
    }

    impl Policy for Mlp {
        type State<A: Elem> = MlpState<A>;

        fn build<A: Elem>(
            &self,
            stream: &Arc<CudaStream>,
            spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>> {
            let h = self.hidden;
            if !matches!(h, 32 | 64 | 128) {
                return Err(Error::Config(format!(
                    "Mlp hidden must be 32, 64, or 128, got {h}"
                )));
            }
            let o = spec.obs_stride;
            let tb = spec.horizon * B_BLK;
            let r = tb.min(128);
            let nr = tb / r;
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(spec.seed);
            let mut w1_h = vec![0.0_f32; o * h];
            let b1 = core::f32::consts::SQRT_2 / (spec.obs_dim as f32).sqrt();
            for k in 0..spec.obs_dim {
                for j in 0..h {
                    w1_h[k * h + j] = rng.uniform_f32(-b1, b1);
                }
            }
            let b2 = core::f32::consts::SQRT_2 / (h as f32).sqrt();
            let w2_h: Vec<f32> = (0..h * h).map(|_| rng.uniform_f32(-b2, b2)).collect();
            let b3 = 1.0 / (h as f32).sqrt();
            let mut w3_h = vec![0.0_f32; h * ROW];
            for k in 0..h {
                for j in 0..=spec.n_actions {
                    w3_h[k * ROW + j] = rng.uniform_f32(-b3, b3);
                }
            }
            let rollout_w = if spec.async_rollout {
                Some([
                    zeros(stream, &[o, h])?,
                    zeros(stream, &[h, h])?,
                    zeros(stream, &[h, ROW])?,
                ])
            } else {
                None
            };
            Ok(MlpState {
                spec,
                h,
                tb,
                r,
                nr,
                scale_w1: (h as f32 / spec.obs_dim as f32).sqrt().max(1.0),
                w1: tensor_from_host(stream, &w1_h, &[o, h])?,
                w2: tensor_from_host(stream, &w2_h, &[h, h])?,
                w3: tensor_from_host(stream, &w3_h, &[h, ROW])?,
                m1: zeros(stream, &[o, h])?,
                m2: zeros(stream, &[h, h])?,
                m3: zeros(stream, &[h, ROW])?,
                sh1: init_shadow(stream, &w1_h, &[o, h])?,
                sh2: init_shadow(stream, &w2_h, &[h, h])?,
                sh3: init_shadow(stream, &w3_h, &[h, ROW])?,
                rollout_w,
                z1: zeros(stream, &[spec.nb, tb, h])?,
                z2: zeros(stream, &[spec.nb, tb, h])?,
                dw1: zeros(stream, &[spec.ch, o, h])?,
                dw2: zeros(stream, &[spec.ch, h, h])?,
                dw3: zeros(stream, &[spec.ch, h, ROW])?,
                g1: zeros(stream, &[o, h])?,
                g2: zeros(stream, &[h, h])?,
                g3: zeros(stream, &[h, ROW])?,
                n1: zeros(stream, &[o / 4])?,
                n2: zeros(stream, &[h / 4])?,
                n3: zeros(stream, &[h / 4])?,
            })
        }
    }

    impl<A: Elem> PolicyState<A> for MlpState<A> {
        fn record_sync_rollout_weights(
            &mut self,
            scope: &Scope,
        ) -> core::result::Result<(), DeviceError> {
            let Some([rw1, rw2, rw3]) = &mut self.rollout_w else {
                return Ok(());
            };
            let a1 = A::active_weights(&self.w1, &self.sh1);
            let a2 = A::active_weights(&self.w2, &self.sh2);
            let a3 = A::active_weights(&self.w3, &self.sh3);
            // SAFETY: `o`, `h`, and `ROW` are multiples of `16`, matching `copy_row` partitions.
            unsafe {
                scope.record(
                    copy_row(rw1.partition([16, self.h]), a1)
                        .generics(ge(A::TILE_NAME, &[16, self.h])),
                )?;
                scope.record(
                    copy_row(rw2.partition([16, self.h]), a2)
                        .generics(ge(A::TILE_NAME, &[16, self.h])),
                )?;
                scope.record(
                    copy_row(rw3.partition([16, ROW]), a3).generics(ge(A::TILE_NAME, &[16, ROW])),
                )?;
            }
            Ok(())
        }

        fn record_infer(
            &mut self,
            scope: &Scope,
            obs: &GpuTensor<f32>,
            _term: &GpuTensor<f32>,
            dec_out: &mut GpuTensor<f32>,
        ) -> core::result::Result<(), DeviceError> {
            let (w1, w2, w3) = match &self.rollout_w {
                Some([rw1, rw2, rw3]) => (rw1, rw2, rw3),
                None => (
                    A::active_weights(&self.w1, &self.sh1),
                    A::active_weights(&self.w2, &self.sh2),
                    A::active_weights(&self.w3, &self.sh3),
                ),
            };
            // SAFETY: `agents % RBM == 0` and weights have shapes `[O, H]`, `[H, H]`, `[H, 16]`.
            unsafe {
                scope.record(
                    mlp_infer(dec_out.partition([RBM, ROW]), obs, w1, w2, w3).generics(ge_mma(
                        A::TILE_NAME,
                        A::TF32,
                        &[RBM, self.h, self.spec.obs_stride],
                    )),
                )?;
            }
            Ok(())
        }

        fn record_forward(
            &mut self,
            scope: &Scope,
            ctx: ForwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError> {
            let w1 = A::active_weights(&self.w1, &self.sh1);
            let w2 = A::active_weights(&self.w2, &self.sh2);
            let w3 = A::active_weights(&self.w3, &self.sh3);
            // SAFETY: tensor shapes match `Mlp::build` and `PolicyBuildSpec` contracts.
            unsafe {
                scope.record(
                    mlp_fwd(
                        (&mut self.z1).partition([1, self.tb, self.h]),
                        (&mut self.z2).partition([1, self.tb, self.h]),
                        ctx.dec_out.partition([1, self.tb, ROW]),
                        ctx.slot_obs,
                        w1,
                        w2,
                        w3,
                        ctx.a0b,
                    )
                    .generics(ge_mma(
                        A::TILE_NAME,
                        A::TF32,
                        &[self.tb, self.r, self.nr, self.h, self.spec.obs_stride],
                    )),
                )?;
            }
            Ok(())
        }

        fn record_backward_and_step(
            &mut self,
            scope: &Scope,
            ctx: BackwardCtx<'_, A>,
        ) -> core::result::Result<(), DeviceError> {
            let ni = self.spec.nb / self.spec.ch;
            let o = self.spec.obs_stride;
            let w2 = A::active_weights(&self.w2, &self.sh2);
            let w3 = A::active_weights(&self.w3, &self.sh3);
            let nc = self.spec.ch / 64;
            let (n1, n2, n3) = (o / 4, self.h / 4, self.h / 4);
            let muon_gen = |m: usize, n: usize| {
                let tall = if m > n { "true" } else { "false" };
                vec![
                    A::TILE_NAME.into(),
                    A::TF32.into(),
                    m.to_string(),
                    n.to_string(),
                    n1.to_string(),
                    n2.to_string(),
                    n3.to_string(),
                    tall.into(),
                ]
            };
            // SAFETY: tensor shapes match `Mlp::build` and `PolicyBuildSpec` contracts.
            unsafe {
                scope.record(
                    mlp_bwd(
                        (&mut self.dw1).partition([1, o, self.h]),
                        (&mut self.dw2).partition([1, self.h, self.h]),
                        (&mut self.dw3).partition([1, self.h, ROW]),
                        ctx.gdec,
                        &self.z1,
                        &self.z2,
                        ctx.slot_obs,
                        w2,
                        w3,
                        ctx.a0b,
                        self.spec.obs_dim as i32,
                    )
                    .generics(ge_mma(
                        A::TILE_NAME,
                        A::TF32,
                        &[self.tb, self.r, self.nr, self.h, o, ni],
                    )),
                )?;
                scope.record(
                    mlp_reduce_mat(
                        (&mut self.g1).partition([4, self.h]),
                        (&mut self.n1).partition([1]),
                        &self.dw1,
                    )
                    .generics(g(&[self.spec.ch, nc, o, self.h])),
                )?;
                scope.record(
                    mlp_reduce_mat(
                        (&mut self.g2).partition([4, self.h]),
                        (&mut self.n2).partition([1]),
                        &self.dw2,
                    )
                    .generics(g(&[self.spec.ch, nc, self.h, self.h])),
                )?;
                scope.record(
                    mlp_reduce_mat(
                        (&mut self.g3).partition([4, ROW]),
                        (&mut self.n3).partition([1]),
                        &self.dw3,
                    )
                    .generics(g(&[self.spec.ch, nc, self.h, ROW])),
                )?;
                scope.record(
                    mlp_muon_mat(
                        (&mut self.w1).partition([o, self.h]),
                        (&mut self.m1).partition([o, self.h]),
                        (&mut self.sh1).partition([o, self.h]),
                        &self.g1,
                        &self.n1,
                        &self.n2,
                        &self.n3,
                        ctx.lr,
                        self.spec.max_grad_norm,
                        self.scale_w1,
                        self.spec.momentum,
                    )
                    .generics(muon_gen(o, self.h)),
                )?;
                scope.record(
                    mlp_muon_mat(
                        (&mut self.w2).partition([self.h, self.h]),
                        (&mut self.m2).partition([self.h, self.h]),
                        (&mut self.sh2).partition([self.h, self.h]),
                        &self.g2,
                        &self.n1,
                        &self.n2,
                        &self.n3,
                        ctx.lr,
                        self.spec.max_grad_norm,
                        1.0,
                        self.spec.momentum,
                    )
                    .generics(muon_gen(self.h, self.h)),
                )?;
                scope.record(
                    mlp_muon_mat(
                        (&mut self.w3).partition([self.h, ROW]),
                        (&mut self.m3).partition([self.h, ROW]),
                        (&mut self.sh3).partition([self.h, ROW]),
                        &self.g3,
                        &self.n1,
                        &self.n2,
                        &self.n3,
                        ctx.lr,
                        self.spec.max_grad_norm,
                        1.0,
                        self.spec.momentum,
                    )
                    .generics(muon_gen(self.h, ROW)),
                )?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
pub use gpu::{
    BackwardCtx, Elem, ForwardCtx, FusedRolloutCtx, MinGru, MinGruState, Mlp, MlpState, Policy,
    PolicyBuildSpec, PolicyState,
};

/// MinGRU layer with a gated residual: `h += z * (h~ - h)`, `out = s * h + (1 - s) * x`.
fn min_gru_into(w: &[f32], h_dim: usize, layer: usize, x: &[f32], h: &mut [f32], out: &mut [f32]) {
    let cols = 4 * h_dim;
    let mm = |part: usize, j: usize| -> f32 {
        (0..h_dim)
            .map(|k| x[k] * w[(layer * h_dim + k) * cols + part * h_dim + j])
            .sum()
    };
    for j in 0..h_dim {
        let (hid, gate, proj) = (mm(0, j), mm(1, j), mm(2, j));
        let h_tilde = if hid >= 0.0 { hid + 0.5 } else { sigmoid(hid) };
        h[j] += sigmoid(gate) * (h_tilde - h[j]);
        let s = sigmoid(proj);
        out[j] = s * h[j] + (1.0 - s) * x[j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip_and_validation() {
        let w = PolicyWeights::new(
            (0..ENC_LEN).map(|i| i as f32 * 0.5).collect(),
            (0..GRU_LEN).map(|i| -(i as f32)).collect(),
            vec![0.25; DEC_LEN],
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.policy");
        let other_file = dir.path().join("p.tmp");
        fs::write(&other_file, b"keep this file").unwrap();
        w.save(&path).unwrap();
        assert_eq!(PolicyWeights::load(&path).unwrap(), w);
        assert_eq!(fs::read(&other_file).unwrap(), b"keep this file");
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"extra")
            .unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        w.save(&path).unwrap();
        assert_eq!(PolicyWeights::load(&path).unwrap(), w);

        // v2 checkpoint with hidden = 64, obs_stride = 64.
        let w64 = PolicyWeights::with_dims(
            64,
            64,
            vec![0.01; 64 * 64],
            vec![-0.02; 2 * 64 * 256],
            vec![0.03; 64 * 16],
        )
        .unwrap();
        let path64 = dir.path().join("p64.policy");
        w64.save(&path64).unwrap();
        let loaded64 = PolicyWeights::load(&path64).unwrap();
        assert_eq!(loaded64, w64);
        let mut pol64 = HostPolicy::new(loaded64);
        let (logits, val) = pol64.forward_slice(&[0.5; 48], 9, true);
        assert_eq!(logits.len(), 9);
        assert!(logits.iter().all(|v| v.is_finite()) && val.is_finite());

        fs::write(&path, b"OPRNTPOL\x01\0\0\0 \0\0\0short").unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        fs::write(&path, b"not a checkpoint at all").unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        assert!(PolicyWeights::new(vec![], vec![], vec![]).is_err());
    }
}
