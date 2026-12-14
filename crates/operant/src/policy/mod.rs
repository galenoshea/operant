//! Policy traits, built-in GPU architectures (when `cuda` is enabled), and pure-CPU checkpoint / evaluation helpers.
//!
//! [`HostPolicy`], [`PolicyWeights`], and [`PolicySet`] require no CUDA and work on any platform for running trained checkpoints.

mod checkpoint;
mod host;
#[cfg(feature = "cuda")]
mod mingru;
#[cfg(feature = "cuda")]
mod mlp;

pub use checkpoint::{ModelKind, PolicySet, PolicyWeights};
pub use host::HostPolicy;

/// Maximum continuous action dimensions in the 16-column Gaussian MLP head.
pub const MAX_CONTINUOUS_DIMS: usize = 7;

#[cfg(feature = "cuda")]
mod gpu {
    use std::sync::Arc;

    use cuda_async::cuda_graph::Scope;
    use cuda_async::error::DeviceError;
    use cutile::core::bf16;

    use super::checkpoint::PolicyWeights;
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
        /// Converts a `Self` element back into host `f32`.
        fn to_f32(self) -> f32;
        /// Copies a device tensor of `Self` to host `Vec<f32>` (used by diagnostic/parity helpers).
        fn tensor_to_f32(t: &GpuTensor<Self>, stream: &Arc<CudaStream>) -> Result<Vec<f32>> {
            Ok(tensor_to_host(t, stream)?
                .into_iter()
                .map(Self::to_f32)
                .collect())
        }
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

        fn to_f32(self) -> f32 {
            self
        }

        fn tensor_to_f32(t: &GpuTensor<Self>, stream: &Arc<CudaStream>) -> Result<Vec<f32>> {
            tensor_to_host(t, stream)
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

        fn to_f32(self) -> f32 {
            self.to_f32()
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
        /// Independent categorical branches packed into the decoder action columns.
        pub action_branches: crate::ActionBranches,
        /// Continuous action dimensions, or zero for discrete actions.
        pub continuous_dims: usize,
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
        /// Row-block offset (`row_start / RBM`) into the shared env I/O tensors.
        pub row_b0: i32,
        /// Per-policy 32-bit exploration RNG seed derived from `PpoConfig::seed` and policy index.
        pub rng_seed: i32,
        /// Block-time-major rollout observations `[A_p/4, TB, O]`.
        pub slot_obs: &'a mut GpuTensor<A>,
        /// Block-time-major rollout aux `[A_p/4, TB, 8]`.
        pub slot_aux: &'a mut GpuTensor<f32>,
        /// Block-time-major rollout terminal flags `[A_p/4, TB, 1]`.
        pub slot_term: &'a mut GpuTensor<A>,
        /// Shared sampled actions buffer `[A, 1]` (this policy writes rows starting at `row_b0 * RBM`).
        pub act: &'a mut GpuTensor<f32>,
        /// Compact per-agent episode stats `[A_p, 8]`.
        pub pst: &'a mut GpuTensor<f32>,
        /// Exact per-agent integer step counter `[A_p, 1]` (`i32`) for rollout RNG hashing.
        pub step_ctr: &'a mut GpuTensor<i32>,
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

    /// Completed transition whose value must be recorded before the next environment step.
    #[derive(Debug)]
    pub struct TimeoutValue<'a> {
        pub(crate) obs: &'a GpuTensor<f32>,
        pub(crate) aux: &'a mut GpuTensor<f32>,
        pub(crate) t: i32,
        pub(crate) column: usize,
    }

    /// Device buffers passed into [`PolicyState::record_infer`].
    #[derive(Debug)]
    pub struct InferCtx<'a> {
        /// Row-block offset (`row_start / RBM`) into the shared env tensors.
        pub row_b0: i32,
        /// Current env observations `[A, O]`.
        pub obs: &'a GpuTensor<f32>,
        /// Previous step terminal flags `[A, 1]`.
        pub term: &'a GpuTensor<f32>,
        /// Previous step truncation flags `[A, 1]`.
        pub trunc: &'a GpuTensor<f32>,
        /// Output logits + value `[A_p, 16]`.
        pub dec_out: &'a mut GpuTensor<f32>,
        /// Persist updated recurrent state (`false` for read-only end-of-rollout value bootstrapping).
        pub update_state: bool,
        /// Actual terminal and truncation flags for optional block skipping during final value inference.
        /// In this mode `term` and `trunc` are zero so a custom policy preserves pre-reset history.
        pub cutoff: Option<(&'a GpuTensor<f32>, &'a GpuTensor<f32>)>,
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
    /// Built-in policies: [`super::MinGru`] (2-layer recurrent MinGRU) and [`super::Mlp`] (2-layer feedforward SiLU MLP).
    pub trait Policy: Sized + 'static {
        /// Allocated device state (weights, Muon momentum, recurrent state, scratch) for activation type `A`.
        type State<A: Elem>: PolicyState<A>;

        /// Opts into the Gaussian decoder layout used for continuous actions.
        ///
        /// The decoder writes means starting at column 0, log-scale parameters starting at
        /// column 8, and the value at column 15.
        fn supports_continuous_actions(&self) -> bool {
            false
        }

        /// Opts into concatenated categorical logits, one group per multi-discrete branch.
        fn supports_multi_discrete_actions(&self) -> bool {
            false
        }

        /// Opts into training with a separate centralized critic.
        ///
        /// The actor must export MLP-compatible weights so the checkpoint can store both networks.
        fn supports_centralized_critic(&self) -> bool {
            false
        }

        /// Validates that this policy architecture is compatible with `layout` before allocation/JIT.
        fn validate_layout(&self, layout: &crate::env::EnvLayout) -> Result<()> {
            if layout.critic_obs_dim != 0 && !self.supports_centralized_critic() {
                return Err(Error::Config(
                    "policy does not support centralized critic observations".into(),
                ));
            }
            if !layout.action_branches.is_empty() && !self.supports_multi_discrete_actions() {
                return Err(Error::Config(
                    "policy does not support multi-discrete actions".into(),
                ));
            }
            if layout.continuous_dims != 0 && !self.supports_continuous_actions() {
                return Err(Error::Config(
                    "policy does not support continuous actions".into(),
                ));
            }
            Ok(())
        }

        /// Optional training-only critic weights for the selected policy's warm start.
        fn initial_critic_weights(&self, _policy_index: usize) -> Option<&PolicyWeights> {
            None
        }

        /// Constructs a policy specification pre-loaded from saved [`PolicyWeights`] (used by
        /// `PpoBuilder::frozen` for frozen self-play / league checkpoints).
        fn from_weights(_weights: PolicyWeights) -> Result<Self> {
            Err(Error::Config(
                "Policy::from_weights is not implemented for this Policy architecture".into(),
            ))
        }

        /// Allocates and initializes device state on `stream`.
        fn build<A: Elem>(
            &self,
            stream: &Arc<CudaStream>,
            spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>>;

        /// Builds a frozen policy for inference and export. Override to omit learner state.
        fn build_frozen<A: Elem>(
            &self,
            stream: &Arc<CudaStream>,
            spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>> {
            self.build(stream, spec)
        }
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

        /// Whether rollout inference also writes the preceding timeout value into rollout aux.
        #[doc(hidden)]
        fn fuses_timeout_values(&self) -> bool {
            false
        }

        /// Fused action sampling with an optional previous pre-reset observation.
        #[doc(hidden)]
        fn record_fused_step_with_final(
            &mut self,
            scope: &Scope,
            ctx: FusedRolloutCtx<'_, A>,
            _final_obs: Option<&GpuTensor<f32>>,
        ) -> Option<core::result::Result<(), DeviceError>> {
            self.record_fused_rollout_step(scope, ctx)
        }

        /// Infer the current observation and optionally value the previous pre-reset successor.
        #[doc(hidden)]
        fn record_infer_with_final(
            &mut self,
            scope: &Scope,
            ctx: InferCtx<'_>,
            _previous: Option<TimeoutValue<'_>>,
        ) -> core::result::Result<(), DeviceError> {
            self.record_infer(scope, ctx)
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

        /// Single-step policy inference during rollout: reads rows starting at `ctx.row_b0 * RBM`
        /// from `ctx.obs`, `ctx.term`, and `ctx.trunc`, masks recurrent state on `max(term, trunc) > 0.5`,
        /// writes `[A_p, 16]` logits + value into `ctx.dec_out`, and persists recurrent state only when
        /// `ctx.update_state` is `true`.
        fn record_infer(
            &mut self,
            scope: &Scope,
            ctx: InferCtx<'_>,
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

        /// Exports trained weights as [`PolicyWeights`] when supported by this architecture.
        fn export_weights(&self, _stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
            Err(Error::Config(
                "PolicyWeights export is not implemented for this Policy architecture".into(),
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

    pub(super) fn init_shadow<A: Elem>(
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

    pub(super) const RBM: usize = 16;
    pub(super) const B_BLK: usize = 4;
}

#[cfg(feature = "cuda")]
pub(crate) use gpu::TimeoutValue;
#[cfg(feature = "cuda")]
pub use gpu::{
    BackwardCtx, Elem, ForwardCtx, FusedRolloutCtx, InferCtx, Policy, PolicyBuildSpec, PolicyState,
};
#[cfg(feature = "cuda")]
pub use mingru::{MinGru, MinGruState};
#[cfg(feature = "cuda")]
pub use mlp::{Mlp, MlpState};
