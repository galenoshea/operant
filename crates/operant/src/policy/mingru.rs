//! Built-in 2-layer recurrent MinGRU policy trained with Muon.

use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;

use super::checkpoint::{HIDDEN, ModelKind, PolicyWeights};
use super::gpu::{
    B_BLK, BackwardCtx, Elem, ForwardCtx, FusedRolloutCtx, InferCtx, Policy, PolicyBuildSpec,
    PolicyState, RBM, TimeoutValue, init_shadow,
};
use crate::env::ROW;
use crate::kernels::{
    copy_row, copy_w_all, dec_bwd, dec_fwd, enc_gru1_fwd, gru1_enc_bwd_fused, gru2_bwd_fused,
    gru2_fwd, mingru_infer, mingru_infer_with_final, muon_step_all, policy_step_bin,
    reduce_all_grads,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host, tensor_to_host, zeros};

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
fn pack_mingru_weights(w: &PolicyWeights, spec: PolicyBuildSpec, h: usize) -> Result<Vec<f32>> {
    w.validate_compatible(
        ModelKind::MinGru,
        h,
        spec.obs_dim,
        spec.obs_stride,
        spec.n_actions,
    )?;
    let mut out = vec![0.0_f32; 16 * h * h];
    let mut set = |slot: usize, k: usize, j: usize, val: f32| {
        out[(slot * h + k) * h + j] = val;
    };
    for k in 0..spec.obs_stride {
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
    shadow: GpuTensor<A>,
    rollout_w: Option<GpuTensor<A>>,
    h1: GpuTensor<A>,
    h2: GpuTensor<A>,
    learner: Option<MinGruLearner<A>>,
}

struct MinGruLearner<A: Elem> {
    m_all: GpuTensor<f32>,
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

    fn validate_layout(&self, layout: &crate::env::EnvLayout) -> Result<()> {
        if layout.critic_obs_dim != 0 {
            return Err(Error::Config(
                "centralized critic observations require Mlp".into(),
            ));
        }
        if !layout.action_branches.is_empty() {
            return Err(Error::Config(
                "MinGru does not support multi-discrete actions; use Mlp".into(),
            ));
        }
        if layout.continuous_dims != 0 {
            return Err(Error::Config(
                "MinGru does not support continuous actions; use Mlp".into(),
            ));
        }
        let h = self.hidden;
        if !matches!(h, 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "MinGru hidden must be 32, 64, or 128, got {h}"
            )));
        }
        if layout.obs_stride > h {
            return Err(Error::Config(format!(
                "MinGru requires obs_dim ({}, stride {}) <= hidden ({h}); increase MinGru::with_hidden or use Mlp",
                layout.obs_dim, layout.obs_stride
            )));
        }
        for w in &self.initial_weights {
            w.validate_compatible(
                ModelKind::MinGru,
                h,
                layout.obs_dim,
                layout.obs_stride,
                layout.n_actions,
            )?;
        }
        Ok(())
    }

    fn from_weights(weights: PolicyWeights) -> Result<Self> {
        if weights.kind != ModelKind::MinGru {
            return Err(Error::Config(format!(
                "expected ModelKind::MinGru weights, got {:?}",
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

impl MinGru {
    fn build_state<A: Elem>(
        &self,
        stream: &Arc<CudaStream>,
        spec: PolicyBuildSpec,
        trainable: bool,
    ) -> Result<MinGruState<A>> {
        PolicyWeights::validate_branches(
            ModelKind::MinGru,
            spec.n_actions,
            spec.continuous_dims,
            spec.action_branches,
        )?;
        PolicyWeights::validate_action_metadata(
            ModelKind::MinGru,
            spec.n_actions,
            spec.continuous_dims,
        )?;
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
            pack_mingru_weights(init_w, spec, h)?
        } else {
            init_mingru_weights(spec.seed, h, spec.obs_dim, spec.n_actions)
        };
        let learner = trainable
            .then(|| -> Result<_> {
                let act = || zeros(stream, &[spec.nb, tb, h]);
                let dw = || zeros(stream, &[spec.ch, h, h]);
                let mut slot_st1 = Vec::with_capacity(spec.num_slots);
                let mut slot_st2 = Vec::with_capacity(spec.num_slots);
                for _ in 0..spec.num_slots {
                    slot_st1.push(zeros(stream, &[spec.agents, h])?);
                    slot_st2.push(zeros(stream, &[spec.agents, h])?);
                }
                Ok(MinGruLearner {
                    m_all: zeros(stream, &[16, h, h])?,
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
            })
            .transpose()?;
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
            shadow: init_shadow(stream, &w_host, &[16, h, h])?,
            rollout_w: if trainable && spec.async_rollout {
                Some(zeros(stream, &[16, h, h])?)
            } else {
                None
            },
            h1: zeros(stream, &[spec.agents, h])?,
            h2: zeros(stream, &[spec.agents, h])?,
            learner,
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
        scope.record(op.generics(crate::generics![A::TILE_NAME, self.h]))?;
        Ok(())
    }

    fn record_save_rollout_state(
        &mut self,
        scope: &Scope,
        slot_idx: usize,
    ) -> core::result::Result<(), DeviceError> {
        let learner = self
            .learner
            .as_mut()
            .ok_or_else(|| DeviceError::Launch("frozen policy has no learner buffers".into()))?;
        // SAFETY: `slot_st1`/`slot_st2` and `h1`/`h2` have shape `[agents, h]` with `agents % RBM == 0`.
        unsafe {
            scope.record(
                copy_row(
                    (&mut learner.slot_st1[slot_idx]).partition([RBM, self.h]),
                    &self.h1,
                )
                .generics(crate::generics![A::TILE_NAME, RBM, self.h]),
            )?;
            scope.record(
                copy_row(
                    (&mut learner.slot_st2[slot_idx]).partition([RBM, self.h]),
                    &self.h2,
                )
                .generics(crate::generics![A::TILE_NAME, RBM, self.h]),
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
        self.record_fused_step_with_final(scope, ctx, None)
    }

    fn fuses_timeout_values(&self) -> bool {
        true
    }

    fn record_fused_step_with_final(
        &mut self,
        scope: &Scope,
        ctx: FusedRolloutCtx<'_, A>,
        final_obs: Option<&GpuTensor<f32>>,
    ) -> Option<core::result::Result<(), DeviceError>> {
        if !self.uses_fused_rollout() {
            return None;
        }
        let final_obs = final_obs.filter(|_| ctx.t > 0);
        let bg = RBM / B_BLK;
        let w = self
            .rollout_w
            .as_ref()
            .unwrap_or_else(|| A::active_weights(&self.w_all, &self.shadow));
        // SAFETY: validated `agents % RBM == 0`, `obs_stride == ROW == 16`, `h == 32`, `n_actions == 2`.
        // The optional successor matches obs and is supplied only when t > 0, in this same slot.
        let res = unsafe {
            scope.record(
                policy_step_bin(
                    ctx.slot_obs.partition([bg, self.tb, ROW]),
                    ctx.slot_aux.partition([bg, self.tb, 8]),
                    ctx.slot_term.partition([bg, self.tb, 1]),
                    ctx.pst.partition([RBM, 8]),
                    ctx.step_ctr.partition([RBM, 1]),
                    (&mut self.h1).partition([RBM, self.h]),
                    (&mut self.h2).partition([RBM, self.h]),
                    &*ctx.act,
                    ctx.obs,
                    final_obs.unwrap_or(ctx.obs),
                    ctx.rew,
                    ctx.term,
                    ctx.trunc,
                    ctx.mask,
                    w,
                    ctx.t,
                    ctx.row_b0,
                    ctx.rng_seed,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    A::TF32,
                    RBM,
                    bg,
                    B_BLK,
                    self.tb,
                    self.h,
                    ROW,
                    ROW,
                    final_obs.is_some()
                ])
                .compile_options(CompileOptions::new().occupancy(A::POL_OCC)),
            )
        };
        Some(res.map(|_| ()))
    }

    fn record_infer_with_final(
        &mut self,
        scope: &Scope,
        ctx: InferCtx<'_>,
        previous: Option<TimeoutValue<'_>>,
    ) -> core::result::Result<(), DeviceError> {
        let Some(previous) = previous else {
            return self.record_infer(scope, ctx);
        };
        let w = self
            .rollout_w
            .as_ref()
            .unwrap_or_else(|| A::active_weights(&self.w_all, &self.shadow));
        let bg = RBM / B_BLK;
        // SAFETY: the two observations cover the same aligned policy slice. Each block owns
        // RBM rows in the decoder and recurrent state and bg groups in this rollout's aux.
        // The previous step and value column are within the validated horizon and decoder.
        let op = unsafe {
            mingru_infer_with_final(
                ctx.dec_out.partition([RBM, ROW]),
                (&mut self.h1).partition([RBM, self.h]),
                (&mut self.h2).partition([RBM, self.h]),
                previous.aux.partition([bg, self.tb, 8]),
                ctx.obs,
                previous.obs,
                ctx.term,
                ctx.trunc,
                w,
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
                previous.column,
                ctx.update_state
            ])
        };
        if self.h == HIDDEN {
            scope.record(op.compile_options(CompileOptions::new().occupancy(A::POL_OCC)))?;
        } else {
            scope.record(op)?;
        }
        Ok(())
    }

    fn record_infer(
        &mut self,
        scope: &Scope,
        ctx: InferCtx<'_>,
    ) -> core::result::Result<(), DeviceError> {
        let w = self
            .rollout_w
            .as_ref()
            .unwrap_or_else(|| A::active_weights(&self.w_all, &self.shadow));
        let (term, trunc) = ctx.cutoff.unwrap_or((ctx.term, ctx.trunc));
        // SAFETY: `agents % RBM == 0`, `ctx.row_b0` is in bounds for `ctx.obs`/`term`/`trunc`,
        // `h1`/`h2` are `[agents, h]`, and `w` is `[16, h, h]`.
        let op = unsafe {
            mingru_infer(
                ctx.dec_out.partition([RBM, ROW]),
                (&mut self.h1).partition([RBM, self.h]),
                (&mut self.h2).partition([RBM, self.h]),
                ctx.obs,
                term,
                trunc,
                w,
                ctx.row_b0,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                RBM,
                self.h,
                self.spec.obs_stride,
                ctx.update_state,
                ctx.cutoff.is_some()
            ])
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
        let learner = self
            .learner
            .as_mut()
            .ok_or_else(|| DeviceError::Launch("frozen policy has no learner buffers".into()))?;
        let w = A::active_weights(&self.w_all, &self.shadow);
        let st1 = &learner.slot_st1[ctx.slot_idx];
        let st2 = &learner.slot_st2[ctx.slot_idx];
        let occ2 = || CompileOptions::new().occupancy(2);
        // SAFETY: all tensor shapes match `MinGru::build` and `PolicyBuildSpec` tiling contracts.
        unsafe {
            let op1 = enc_gru1_fwd(
                (&mut learner.enc).partition([1, self.tb, self.h]),
                (&mut learner.hp1).partition([1, self.tb, self.h]),
                (&mut learner.x1).partition([1, self.tb, self.h]),
                ctx.slot_obs,
                ctx.slot_term,
                st1,
                w,
                ctx.a0b,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                B_BLK,
                self.tb,
                self.tc,
                self.h,
                self.spec.obs_stride
            ]);
            if self.h == HIDDEN {
                scope.record(op1.compile_options(occ2()))?;
            } else {
                scope.record(op1)?;
            }

            let op2 = gru2_fwd(
                (&mut learner.hp2).partition([1, self.tb, self.h]),
                (&mut learner.x2).partition([1, self.tb, self.h]),
                &learner.x1,
                ctx.slot_term,
                st2,
                w,
                ctx.a0b,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                B_BLK,
                self.tb,
                self.tc,
                self.h
            ]);
            if self.h == HIDDEN {
                scope.record(op2.compile_options(occ2()))?;
            } else {
                scope.record(op2)?;
            }

            scope.record(
                dec_fwd(ctx.dec_out.partition([1, self.tb, ROW]), &learner.x2, w).generics(
                    crate::generics![
                        A::TILE_NAME,
                        A::TF32,
                        self.tb,
                        self.dec_r,
                        self.dec_nr,
                        self.h
                    ],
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
        let learner = self
            .learner
            .as_mut()
            .ok_or_else(|| DeviceError::Launch("frozen policy has no learner buffers".into()))?;
        let ni = self.spec.nb / self.spec.ch;
        let occ2 = || CompileOptions::new().occupancy(2);
        let w = A::active_weights(&self.w_all, &self.shadow);
        // SAFETY: all tensor shapes match `MinGru::build` and `PolicyBuildSpec` tiling contracts.
        unsafe {
            let dec_bwd_op = dec_bwd(
                (&mut learner.gx2).partition([ni, self.tb, self.h]),
                (&mut learner.dwd).partition([1, self.h, ROW]),
                ctx.gdec,
                &learner.x2,
                w,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                self.tb,
                self.dec_r,
                self.dec_nr,
                self.h,
                ni
            ]);
            if self.h == HIDDEN
                && let Some(occ) = A::DEC_BWD_OCC
            {
                scope.record(dec_bwd_op.compile_options(CompileOptions::new().occupancy(occ)))?;
            } else {
                scope.record(dec_bwd_op)?;
            }

            let [d2h, d2g, d2p] = &mut learner.dwg2;
            let op_g2 = gru2_bwd_fused(
                (&mut learner.gx1).partition([ni, self.tb, self.h]),
                d2h.partition([1, self.h, self.h]),
                d2g.partition([1, self.h, self.h]),
                d2p.partition([1, self.h, self.h]),
                &learner.gx2,
                &learner.x1,
                &learner.hp2,
                ctx.slot_term,
                w,
                ctx.a0b,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                B_BLK,
                self.tb,
                self.tc,
                self.h,
                ni
            ]);
            if self.h == HIDDEN {
                scope.record(op_g2.compile_options(occ2()))?;
            } else {
                scope.record(op_g2)?;
            }

            let [d1h, d1g, d1p] = &mut learner.dwg1;
            let op_g1 = gru1_enc_bwd_fused(
                d1h.partition([1, self.h, self.h]),
                d1g.partition([1, self.h, self.h]),
                d1p.partition([1, self.h, self.h]),
                (&mut learner.dwe).partition([1, self.spec.obs_stride, self.h]),
                &learner.gx1,
                &learner.enc,
                &learner.hp1,
                ctx.slot_obs,
                ctx.slot_term,
                w,
                ctx.a0b,
                self.spec.obs_dim as i32,
            )
            .generics(crate::generics![
                A::TILE_NAME,
                A::TF32,
                B_BLK,
                self.tb,
                self.tc,
                self.h,
                self.spec.obs_stride,
                ni
            ]);
            if self.h == HIDDEN {
                scope.record(op_g1.compile_options(occ2()))?;
            } else {
                scope.record(op_g1)?;
            }

            let ([d1h, d1g, d1p], [d2h, d2g, d2p]) = (&learner.dwg1, &learner.dwg2);
            scope.record(
                reduce_all_grads(
                    (&mut learner.g_all).partition([1, 4, self.h]),
                    (&mut learner.norm_parts).partition([1, 1]),
                    d1h,
                    d1g,
                    d1p,
                    d2h,
                    d2g,
                    d2p,
                    &learner.dwe,
                    &learner.dwd,
                )
                .generics(crate::generics![
                    self.spec.ch,
                    self.spec.ch / 64,
                    self.h,
                    self.spec.obs_stride
                ]),
            )?;

            scope.record(
                muon_step_all(
                    (&mut self.w_all).partition([4, self.h, self.h]),
                    (&mut learner.m_all).partition([4, self.h, self.h]),
                    (&mut self.shadow).partition([4, self.h, self.h]),
                    &learner.g_all,
                    &learner.norm_parts,
                    ctx.lr,
                    self.spec.max_grad_norm,
                    self.scale_gru,
                    self.scale_enc,
                    self.spec.momentum,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    A::TF32,
                    self.h,
                    self.h / 4
                ]),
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
        PolicyWeights::new_mingru(
            h,
            self.spec.obs_dim,
            obs_stride,
            self.spec.n_actions,
            enc,
            gru,
            dec,
        )
    }

    fn debug_slot0_states(&self, stream: &Arc<CudaStream>) -> Result<[Vec<f32>; 2]> {
        let Some(learner) = self.learner.as_ref() else {
            let len = self.spec.agents * self.h;
            return Ok([vec![0.0; len], vec![0.0; len]]);
        };
        Ok([
            A::tensor_to_f32(&learner.slot_st1[0], stream)?,
            A::tensor_to_f32(&learner.slot_st2[0], stream)?,
        ])
    }
}
