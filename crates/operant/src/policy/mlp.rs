//! Built-in 2-layer feedforward SiLU MLP policy trained with Muon.

use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cutile::prelude::*;

use super::checkpoint::{ModelKind, PolicyWeights};
use super::gpu::{
    B_BLK, BackwardCtx, Elem, ForwardCtx, InferCtx, Policy, PolicyBuildSpec, PolicyState, RBM,
    TimeoutValue, init_shadow,
};
use crate::env::ROW;
use crate::kernels::{
    copy_row, mlp_bwd, mlp_fwd, mlp_infer, mlp_infer_with_final, mlp_muon_mat, mlp_reduce_mat,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host, tensor_to_host, zeros};

/// 2-layer feedforward SiLU MLP policy (`obs -> H -> H -> 16`, no biases, Muon optimizer).
///
/// Faster than [`super::MinGru`] on Markov environments that don't need recurrence, and supports any `obs_dim` in `1..=128`
/// regardless of `hidden`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    /// Hidden width for both layers (`32`, `64`, or `128`; default `64`).
    pub hidden: usize,
    /// Optional pre-trained weights for warm-starting (empty = random init; 1 entry seeds all
    /// policies; `num_policies` entries seed each independent policy 1-to-1).
    pub initial_weights: Vec<PolicyWeights>,
}

impl Default for Mlp {
    fn default() -> Self {
        Self {
            hidden: 64,
            initial_weights: Vec::new(),
        }
    }
}

impl Mlp {
    /// Creates an `Mlp` policy with the given hidden width (`32`, `64`, or `128`).
    #[must_use]
    pub const fn with_hidden(hidden: usize) -> Self {
        Self {
            hidden,
            initial_weights: Vec::new(),
        }
    }

    /// Seeds policy weights from saved `Mlp` checkpoint(s) instead of random initialization.
    #[must_use]
    pub fn with_initial_weights(mut self, weights: Vec<PolicyWeights>) -> Self {
        self.initial_weights = weights;
        self
    }

    fn weights_for_policy(&self, index: usize) -> Option<&PolicyWeights> {
        self.initial_weights
            .get(index)
            .or_else(|| self.initial_weights.first())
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
    sh1: GpuTensor<A>,
    sh2: GpuTensor<A>,
    sh3: GpuTensor<A>,
    rollout_w: Option<[GpuTensor<A>; 3]>,
    learner: Option<MlpLearner<A>>,
}

struct MlpLearner<A: Elem> {
    m1: GpuTensor<f32>,
    m2: GpuTensor<f32>,
    m3: GpuTensor<f32>,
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

    fn supports_continuous_actions(&self) -> bool {
        true
    }

    fn supports_multi_discrete_actions(&self) -> bool {
        true
    }

    fn supports_centralized_critic(&self) -> bool {
        true
    }

    fn validate_layout(&self, layout: &crate::env::EnvLayout) -> Result<()> {
        let h = self.hidden;
        if !matches!(h, 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "Mlp hidden must be 32, 64, or 128, got {h}"
            )));
        }
        for w in &self.initial_weights {
            w.validate_actions(
                ModelKind::Mlp,
                h,
                layout.obs_dim,
                layout.obs_stride,
                layout.n_actions,
                layout.continuous_dims,
                layout.action_branches,
            )?;
        }
        Ok(())
    }

    fn initial_critic_weights(&self, policy_index: usize) -> Option<&PolicyWeights> {
        self.weights_for_policy(policy_index)?.critic.as_deref()
    }

    fn from_weights(weights: PolicyWeights) -> Result<Self> {
        if weights.kind != ModelKind::Mlp {
            return Err(Error::Config(format!(
                "expected ModelKind::Mlp weights, got {:?}",
                weights.kind
            )));
        }
        Ok(Self::with_hidden(weights.hidden).with_initial_weights(vec![weights]))
    }

    fn build<A: Elem>(
        &self,
        stream: &Arc<CudaStream>,
        spec: PolicyBuildSpec,
    ) -> Result<Self::State<A>> {
        self.build_state(stream, spec, true)
    }

    fn build_frozen<A: Elem>(
        &self,
        stream: &Arc<CudaStream>,
        spec: PolicyBuildSpec,
    ) -> Result<Self::State<A>> {
        self.build_state(stream, spec, false)
    }
}

impl Mlp {
    fn build_state<A: Elem>(
        &self,
        stream: &Arc<CudaStream>,
        spec: PolicyBuildSpec,
        trainable: bool,
    ) -> Result<MlpState<A>> {
        let h = self.hidden;
        if !matches!(h, 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "Mlp hidden must be 32, 64, or 128, got {h}"
            )));
        }
        PolicyWeights::validate_action_metadata(
            ModelKind::Mlp,
            spec.n_actions,
            spec.continuous_dims,
        )?;
        PolicyWeights::validate_branches(
            ModelKind::Mlp,
            spec.n_actions,
            spec.continuous_dims,
            spec.action_branches,
        )?;
        let o = spec.obs_stride;
        let tb = spec.horizon * B_BLK;
        let r = tb.min(128);
        let nr = tb / r;
        let (w1_h, w2_h, w3_h) = if let Some(init_w) = self.weights_for_policy(spec.policy_index) {
            init_w.validate_actions(
                ModelKind::Mlp,
                h,
                spec.obs_dim,
                o,
                spec.n_actions,
                spec.continuous_dims,
                spec.action_branches,
            )?;
            (init_w.enc.clone(), init_w.gru.clone(), init_w.dec.clone())
        } else {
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
                if spec.continuous_dims == 0 {
                    for j in 0..=spec.n_actions {
                        w3_h[k * ROW + j] = rng.uniform_f32(-b3, b3);
                    }
                } else {
                    for j in 0..spec.continuous_dims {
                        w3_h[k * ROW + j] = rng.uniform_f32(-0.01 * b3, 0.01 * b3);
                    }
                    w3_h[k * ROW + ROW - 1] = rng.uniform_f32(-b3, b3);
                }
            }
            (w1_h, w2_h, w3_h)
        };
        let rollout_w = if trainable && spec.async_rollout {
            Some([
                zeros(stream, &[o, h])?,
                zeros(stream, &[h, h])?,
                zeros(stream, &[h, ROW])?,
            ])
        } else {
            None
        };
        let learner = trainable
            .then(|| -> Result<_> {
                Ok(MlpLearner {
                    m1: zeros(stream, &[o, h])?,
                    m2: zeros(stream, &[h, h])?,
                    m3: zeros(stream, &[h, ROW])?,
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
            })
            .transpose()?;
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
            sh1: init_shadow(stream, &w1_h, &[o, h])?,
            sh2: init_shadow(stream, &w2_h, &[h, h])?,
            sh3: init_shadow(stream, &w3_h, &[h, ROW])?,
            rollout_w,
            learner,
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
                copy_row(rw1.partition([16, self.h]), a1).generics(crate::generics![
                    A::TILE_NAME,
                    16,
                    self.h
                ]),
            )?;
            scope.record(
                copy_row(rw2.partition([16, self.h]), a2).generics(crate::generics![
                    A::TILE_NAME,
                    16,
                    self.h
                ]),
            )?;
            scope.record(
                copy_row(rw3.partition([16, ROW]), a3).generics(crate::generics![
                    A::TILE_NAME,
                    16,
                    ROW
                ]),
            )?;
        }
        Ok(())
    }

    fn record_infer(
        &mut self,
        scope: &Scope,
        ctx: InferCtx<'_>,
    ) -> core::result::Result<(), DeviceError> {
        self.record_infer_with_final(scope, ctx, None)
    }

    fn fuses_timeout_values(&self) -> bool {
        true
    }

    fn record_infer_with_final(
        &mut self,
        scope: &Scope,
        ctx: InferCtx<'_>,
        previous: Option<TimeoutValue<'_>>,
    ) -> core::result::Result<(), DeviceError> {
        let (w1, w2, w3) = match &self.rollout_w {
            Some([rw1, rw2, rw3]) => (rw1, rw2, rw3),
            None => (
                A::active_weights(&self.w1, &self.sh1),
                A::active_weights(&self.w2, &self.sh2),
                A::active_weights(&self.w3, &self.sh3),
            ),
        };
        if let Some(previous) = previous {
            let bg = RBM / B_BLK;
            // SAFETY: each block owns RBM policy rows and bg disjoint groups in aux. The
            // previous transition lies in this rollout, and both observations share its stride.
            unsafe {
                scope.record(
                    mlp_infer_with_final(
                        ctx.dec_out.partition([RBM, ROW]),
                        previous.aux.partition([bg, self.tb, 8]),
                        ctx.obs,
                        previous.obs,
                        ctx.term,
                        ctx.trunc,
                        w1,
                        w2,
                        w3,
                        ctx.row_b0,
                        previous.t,
                    )
                    .generics(crate::generics![
                        A::TILE_NAME,
                        A::TF32,
                        RBM,
                        self.h,
                        self.spec.obs_stride,
                        bg,
                        B_BLK,
                        self.tb,
                        previous.column
                    ]),
                )?;
            }
            return Ok(());
        }
        let (term, trunc) = ctx.cutoff.unwrap_or((ctx.term, ctx.trunc));
        // SAFETY: `agents % RBM == 0`, `ctx.row_b0` is in bounds for `ctx.obs`,
        // and weights have shapes `[O, H]`, `[H, H]`, `[H, 16]`.
        unsafe {
            scope.record(
                mlp_infer(
                    ctx.dec_out.partition([RBM, ROW]),
                    ctx.obs,
                    term,
                    trunc,
                    w1,
                    w2,
                    w3,
                    ctx.row_b0,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    A::TF32,
                    RBM,
                    self.h,
                    self.spec.obs_stride,
                    ctx.cutoff.is_some()
                ]),
            )?;
        }
        Ok(())
    }

    fn record_forward(
        &mut self,
        scope: &Scope,
        ctx: ForwardCtx<'_, A>,
    ) -> core::result::Result<(), DeviceError> {
        let learner = self
            .learner
            .as_mut()
            .ok_or_else(|| DeviceError::Launch("frozen policy has no learner buffers".into()))?;
        let w1 = A::active_weights(&self.w1, &self.sh1);
        let w2 = A::active_weights(&self.w2, &self.sh2);
        let w3 = A::active_weights(&self.w3, &self.sh3);
        // SAFETY: tensor shapes match `Mlp::build` and `PolicyBuildSpec` contracts.
        unsafe {
            scope.record(
                mlp_fwd(
                    (&mut learner.z1).partition([1, self.tb, self.h]),
                    (&mut learner.z2).partition([1, self.tb, self.h]),
                    ctx.dec_out.partition([1, self.tb, ROW]),
                    ctx.slot_obs,
                    w1,
                    w2,
                    w3,
                    ctx.a0b,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    A::TF32,
                    self.tb,
                    self.r,
                    self.nr,
                    self.h,
                    self.spec.obs_stride
                ]),
            )?;
        }
        Ok(())
    }

    fn record_backward_and_step(
        &mut self,
        scope: &Scope,
        ctx: BackwardCtx<'_, A>,
    ) -> core::result::Result<(), DeviceError> {
        let learner = self
            .learner
            .as_mut()
            .ok_or_else(|| DeviceError::Launch("frozen policy has no learner buffers".into()))?;
        let ni = self.spec.nb / self.spec.ch;
        let o = self.spec.obs_stride;
        // Keep the per-tile activations small alongside the 64x64 gradient accumulator.
        // Every supported horizon has a multiple of 16 rows per block.
        let rows = if A::TILE_NAME == "bf16" && self.h == 64 && o == 16 {
            16
        } else {
            self.r
        };
        let w2 = A::active_weights(&self.w2, &self.sh2);
        let w3 = A::active_weights(&self.w3, &self.sh3);
        let nc = self.spec.ch / 64;
        let (n1, n2, n3) = (o / 4, self.h / 4, self.h / 4);
        let muon_gen =
            |m: usize, n: usize| crate::generics![A::TILE_NAME, A::TF32, m, n, n1, n2, n3, m > n];
        // SAFETY: tensor shapes match `Mlp::build` and `PolicyBuildSpec` contracts.
        unsafe {
            scope.record(
                mlp_bwd(
                    (&mut learner.dw1).partition([1, o, self.h]),
                    (&mut learner.dw2).partition([1, self.h, self.h]),
                    (&mut learner.dw3).partition([1, self.h, ROW]),
                    ctx.gdec,
                    &learner.z1,
                    &learner.z2,
                    ctx.slot_obs,
                    w2,
                    w3,
                    ctx.a0b,
                    self.spec.obs_dim as i32,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    A::TF32,
                    self.tb,
                    rows,
                    self.tb / rows,
                    self.h,
                    o,
                    ni
                ]),
            )?;
            scope.record(
                mlp_reduce_mat(
                    (&mut learner.g1).partition([4, self.h]),
                    (&mut learner.n1).partition([1]),
                    &learner.dw1,
                )
                .generics(crate::generics![self.spec.ch, nc, o, self.h]),
            )?;
            scope.record(
                mlp_reduce_mat(
                    (&mut learner.g2).partition([4, self.h]),
                    (&mut learner.n2).partition([1]),
                    &learner.dw2,
                )
                .generics(crate::generics![self.spec.ch, nc, self.h, self.h]),
            )?;
            scope.record(
                mlp_reduce_mat(
                    (&mut learner.g3).partition([4, ROW]),
                    (&mut learner.n3).partition([1]),
                    &learner.dw3,
                )
                .generics(crate::generics![self.spec.ch, nc, self.h, ROW]),
            )?;
            scope.record(
                mlp_muon_mat(
                    (&mut self.w1).partition([o, self.h]),
                    (&mut learner.m1).partition([o, self.h]),
                    (&mut self.sh1).partition([o, self.h]),
                    &learner.g1,
                    &learner.n1,
                    &learner.n2,
                    &learner.n3,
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
                    (&mut learner.m2).partition([self.h, self.h]),
                    (&mut self.sh2).partition([self.h, self.h]),
                    &learner.g2,
                    &learner.n1,
                    &learner.n2,
                    &learner.n3,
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
                    (&mut learner.m3).partition([self.h, ROW]),
                    (&mut self.sh3).partition([self.h, ROW]),
                    &learner.g3,
                    &learner.n1,
                    &learner.n2,
                    &learner.n3,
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

    fn export_weights(&self, stream: &Arc<CudaStream>) -> Result<PolicyWeights> {
        let w1 = tensor_to_host(&self.w1, stream)?;
        let w2 = tensor_to_host(&self.w2, stream)?;
        let w3 = tensor_to_host(&self.w3, stream)?;
        if self.spec.continuous_dims != 0 {
            return PolicyWeights::new_continuous_mlp(
                self.h,
                self.spec.obs_dim,
                self.spec.obs_stride,
                self.spec.continuous_dims,
                w1,
                w2,
                w3,
            );
        }
        let mut weights = PolicyWeights::new_mlp(
            self.h,
            self.spec.obs_dim,
            self.spec.obs_stride,
            self.spec.n_actions,
            w1,
            w2,
            w3,
        )?;
        weights.action_branches = self.spec.action_branches;
        Ok(weights)
    }
}
