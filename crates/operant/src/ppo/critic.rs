//! Optional centralized value network and its CUDA graph recording.

use std::sync::Arc;

use cuda_async::error::DeviceError;
use cutile::prelude::*;

use super::capture::{DevResult, StepTensors};
use super::config::{B_BLK, Hyper, RBM};
use crate::env::{EnvLayout, ROW, Scope};
use crate::kernels::{merge_critic_values, record_critic_step, split_critic_gradients};
use crate::policy::{
    Elem, InferCtx, Mlp, MlpState, ModelKind, Policy, PolicyBuildSpec, PolicyState, PolicyWeights,
    TimeoutValue,
};
use crate::{CudaStream, GpuTensor, Result, zeros};

pub(super) const VALUE_COL: usize = 2;

pub(super) fn validate_warm_start(
    layout: EnvLayout,
    weights: Option<&PolicyWeights>,
) -> Result<()> {
    if layout.critic_obs_dim != 0
        && let Some(weights) = weights
    {
        weights.validate_compatible(
            ModelKind::Mlp,
            weights.hidden,
            layout.critic_obs_dim,
            layout.critic_obs_stride(),
            VALUE_COL,
        )?;
    }
    Ok(())
}

/// A separate MLP whose value output occupies the value column of a two-action head.
pub(super) struct CentralCritic<A: Elem> {
    pub(super) model: MlpState<A>,
    pub(super) step_dec: GpuTensor<f32>,
}

impl<A: Elem> CentralCritic<A> {
    pub(super) fn build(
        stream: &Arc<CudaStream>,
        hp: &Hyper,
        actor: PolicyBuildSpec,
        weights: Option<&PolicyWeights>,
    ) -> Result<Self> {
        let mut mlp = Mlp::with_hidden(weights.map_or(32, |w| w.hidden));
        if let Some(weights) = weights {
            mlp = mlp.with_initial_weights(vec![weights.clone()]);
        }
        let spec = PolicyBuildSpec {
            policy_index: 0,
            obs_dim: hp.critic_obs_dim,
            obs_stride: hp.critic_obs_stride,
            n_actions: VALUE_COL,
            action_branches: crate::ActionBranches::default(),
            continuous_dims: 0,
            uses_action_mask: false,
            seed: actor.seed ^ 0xE703_7ED1_A0B4_28DB,
            ..actor
        };
        Ok(Self {
            model: mlp.build(stream, spec)?,
            step_dec: zeros(stream, &[spec.agents, ROW])?,
        })
    }

    pub(super) fn record_infer<'a>(
        &mut self,
        scope: &Scope,
        io: &'a StepTensors,
        row_b0: i32,
        previous: Option<TimeoutValue<'_>>,
    ) -> core::result::Result<&'a GpuTensor<f32>, DeviceError> {
        let obs = io.critic_obs.as_ref().ok_or_else(|| {
            DeviceError::Launch("centralized critic observation buffer is missing".into())
        })?;
        self.model.record_infer_with_final(
            scope,
            InferCtx {
                row_b0,
                obs,
                term: &io.term,
                trunc: &io.trunc,
                dec_out: &mut self.step_dec,
                update_state: false,
                cutoff: None,
            },
            previous,
        )?;
        Ok(obs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_step(
        &mut self,
        scope: &Scope,
        hp: &Hyper,
        io: &StepTensors,
        t: i32,
        row_b0: i32,
        slot_obs: &mut GpuTensor<A>,
        aux: &mut GpuTensor<f32>,
        actor_dec: &mut GpuTensor<f32>,
    ) -> DevResult {
        let previous = io
            .final_obs
            .as_ref()
            .filter(|_| t > 0)
            .map(|obs| TimeoutValue {
                obs,
                aux,
                t: t - 1,
                column: VALUE_COL,
            });
        let obs = self.record_infer(scope, io, row_b0, previous)?;
        let bg = RBM / B_BLK;
        // SAFETY: row_b0 selects the same validated aligned policy slice as actor inference.
        // Both decoders have one 16-wide row per policy slot, and t is inside this rollout.
        unsafe {
            scope.record(
                record_critic_step(
                    slot_obs.partition([bg, hp.tb, hp.critic_obs_stride]),
                    actor_dec.partition([RBM, ROW]),
                    &self.step_dec,
                    obs,
                    t,
                    row_b0,
                )
                .generics(crate::generics![
                    A::TILE_NAME,
                    RBM,
                    bg,
                    B_BLK,
                    hp.tb,
                    hp.critic_obs_stride,
                    hp.value_col()
                ]),
            )?;
        }
        Ok(())
    }
}

/// Learner-only scratch reused across all trainable policies in the learner graph.
pub(super) struct CriticScratch<A: Elem> {
    pub(super) dec: GpuTensor<f32>,
    pub(super) gdec: GpuTensor<A>,
}

impl<A: Elem> CriticScratch<A> {
    pub(super) fn new(stream: &Arc<CudaStream>, hp: &Hyper) -> Result<Self> {
        let shape = [hp.nb, hp.tb, ROW];
        Ok(Self {
            dec: zeros(stream, &shape)?,
            gdec: zeros(stream, &shape)?,
        })
    }

    pub(super) fn merge(
        &self,
        scope: &Scope,
        value_col: usize,
        actor_dec: &mut GpuTensor<f32>,
    ) -> DevResult {
        // SAFETY: both decoders have the same preflight-validated minibatch shape,
        // divisible by [1, 16, ROW], and value_col selects a column strictly inside ROW.
        unsafe {
            scope.record(
                merge_critic_values(actor_dec.partition([1, 16, ROW]), &self.dec)
                    .generics(crate::generics![value_col]),
            )?;
        }
        Ok(())
    }

    pub(super) fn split(
        &mut self,
        scope: &Scope,
        value_col: usize,
        actor_gdec: &mut GpuTensor<A>,
    ) -> DevResult {
        // SAFETY: both gradient buffers are separate, same-shaped minibatch tensors.
        // The value column is valid for the actor and column 2 is valid for the critic.
        unsafe {
            scope.record(
                split_critic_gradients(
                    actor_gdec.partition([1, 16, ROW]),
                    (&mut self.gdec).partition([1, 16, ROW]),
                )
                .generics(crate::generics![A::TILE_NAME, value_col]),
            )?;
        }
        Ok(())
    }
}
