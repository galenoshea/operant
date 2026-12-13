//! GPU PPO learner graph recording.

use cuda_async::cuda_graph::Scope;
use cutile::prelude::*;

use super::{CaptureEnv, CapturedPolicy, DevResult, LearnerScratch, Slot};
use crate::env::{Env, ROW};
use crate::kernels::{
    lr_sched, ppo_seq, ppo_seq_cat_mode, ppo_seq_cat_unmasked_mode, ppo_seq_gaussian,
    ppo_seq_multi_discrete,
};
use crate::policy::{BackwardCtx, Elem, ForwardCtx, PolicyState};
use crate::ppo::config::B_BLK;

/// Records `update_epochs` passes over all trainable policies (frozen policies are skipped completely).
pub(super) fn record_learner<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    slot_idx: usize,
    slots: &[Slot<A>],
    scratch: &mut LearnerScratch<A>,
    policies: &mut [CapturedPolicy<A, S>],
) -> DevResult {
    let hp = cx.hp;
    let stats_slices = &mut *cx.stats_list;
    if !hp.slices.iter().any(|sl| !sl.frozen) {
        return Ok(());
    }
    let c = &hp.cfg;
    let exact = cx.io.layout.uses_final_observations;
    s.record(lr_sched(
        (&mut scratch.lr_t).partition([1]),
        (&mut scratch.it_t).partition([1]),
        c.lr,
        c.lr * c.min_lr_ratio,
        hp.total_epochs,
    ))?;
    let mut stat_idx = 0usize;
    for (p, slice) in hp.slices.iter().enumerate() {
        if slice.frozen {
            continue;
        }
        let slot = &slots[p];
        let policy = &mut policies[p];
        let stats = &mut stats_slices[stat_idx];
        stat_idx += 1;
        for _ in 0..c.update_epochs {
            for mi in 0..slice.num_mb {
                let a0b = (mi * hp.nb) as i32;
                policy.actor.record_forward(
                    s,
                    ForwardCtx {
                        slot_idx,
                        a0b,
                        slot_obs: &slot.obs,
                        slot_term: &slot.term,
                        dec_out: &mut scratch.dec,
                    },
                )?;
                let centralized = if let (Some(critic), Some(obs), Some(io)) =
                    (&mut policy.critic, &slot.critic_obs, &mut scratch.critic)
                {
                    critic.model.record_forward(
                        s,
                        ForwardCtx {
                            slot_idx,
                            a0b,
                            slot_obs: obs,
                            slot_term: &slot.term,
                            dec_out: &mut io.dec,
                        },
                    )?;
                    io.merge(s, hp.value_col(), &mut scratch.dec)?;
                    true
                } else {
                    false
                };
                // SAFETY: all rollout/minibatch tensors match validated tiling contracts (`NB`, `TB`, `TC`).
                unsafe {
                    if let Some(samples) = &slot.samples {
                        s.record(
                            ppo_seq_gaussian(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                samples,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                hp.tb,
                                hp.tc,
                                hp.continuous_dims,
                                hp.action_stride,
                                2 * hp.action_stride,
                                exact
                            ]),
                        )?;
                    } else if !hp.action_branches.is_empty() {
                        s.record(
                            ppo_seq_multi_discrete(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                if hp.uses_action_mask {
                                    &slot.mask
                                } else {
                                    &scratch.dec
                                },
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                hp.tb,
                                hp.tc,
                                hp.n_actions,
                                hp.action_branches.len(),
                                hp.action_branches.packed(),
                                hp.uses_action_mask,
                                exact
                            ]),
                        )?;
                    } else if hp.use_cat && hp.uses_action_mask {
                        s.record(
                            ppo_seq_cat_mode(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.mask,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                c.horizon,
                                hp.tb,
                                hp.tc,
                                hp.n_actions,
                                centralized,
                                exact
                            ]),
                        )?;
                    } else if hp.use_cat || centralized {
                        s.record(
                            ppo_seq_cat_unmasked_mode(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                hp.tb,
                                hp.tc,
                                hp.n_actions,
                                centralized,
                                exact
                            ]),
                        )?;
                    } else {
                        s.record(
                            ppo_seq(
                                (&mut scratch.gdec).partition([1, hp.tb, ROW]),
                                stats.partition([B_BLK, ROW]),
                                &scratch.dec,
                                &slot.aux,
                                &slot.tail,
                                a0b,
                                c.gamma,
                                c.gae_lambda,
                                c.clip,
                                c.vf_clip,
                                c.vf_coef,
                                c.ent_coef,
                                hp.inv_nt,
                            )
                            .generics(crate::generics![
                                A::TILE_NAME,
                                B_BLK,
                                c.horizon,
                                hp.tb,
                                hp.tc,
                                exact
                            ]),
                        )?;
                    }
                }
                if let (Some(critic), Some(obs), Some(io)) =
                    (&mut policy.critic, &slot.critic_obs, &mut scratch.critic)
                {
                    io.split(s, hp.value_col(), &mut scratch.gdec)?;
                    critic.model.record_backward_and_step(
                        s,
                        BackwardCtx {
                            a0b,
                            slot_obs: obs,
                            slot_term: &slot.term,
                            gdec: &io.gdec,
                            lr: &scratch.lr_t,
                        },
                    )?;
                }
                policy.actor.record_backward_and_step(
                    s,
                    BackwardCtx {
                        a0b,
                        slot_obs: &slot.obs,
                        slot_term: &slot.term,
                        gdec: &scratch.gdec,
                        lr: &scratch.lr_t,
                    },
                )?;
            }
        }
    }
    Ok(())
}
