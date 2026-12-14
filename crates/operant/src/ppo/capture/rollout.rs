//! GPU environment stepping and policy rollout recording.

use cuda_async::cuda_graph::Scope;
use cutile::prelude::*;

use super::{CaptureEnv, CapturedPolicy, DevResult, LearnerScratch, Slot};
use crate::env::{Env, ROW, into_device_err, record_combine_rewards};
use crate::kernels::{
    accum_metrics, pack_final_value, pack_rollout_tail, sample_categorical,
    sample_categorical_unmasked, sample_gaussian, sample_multi_discrete,
};
use crate::policy::{Elem, FusedRolloutCtx, InferCtx, PolicyState, TimeoutValue};
use crate::ppo::config::{B_BLK, RBM};
use crate::ppo::critic::VALUE_COL;

/// Derives an independent 32-bit exploration RNG seed for policy `policy_index` from `seed`.
fn policy_rng_seed(seed: u64, policy_index: usize) -> i32 {
    let mut z = seed
        .wrapping_add((policy_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z as i32) ^ ((z >> 32) as i32)
}

/// Helper: runs one policy's rollout inference + categorical sampling directly on its `[row_b0..]` slice.
fn record_policy_step<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    t: i32,
    p: usize,
    scratch: &mut LearnerScratch<A>,
    slot: &mut Slot<A>,
    policy: &mut CapturedPolicy<A, S>,
) -> DevResult {
    let hp = cx.hp;
    let row_b0 = (hp.slices[p].offset / RBM) as i32;
    let rng_seed = policy_rng_seed(hp.cfg.seed, p);
    let step_dec = &mut scratch.step_decs[p];
    let step_ctr = &mut scratch.step_ctrs[p];
    let pst = &mut cx.pst_list[p];
    let io = &mut *cx.io;
    let bg = RBM / B_BLK;
    // At t > 0 the previous successor and pre-reset history are still live. The
    // final transition is handled separately before switching rollout buffers.
    let previous = io.final_obs.as_ref().filter(|_| {
        t > 0
            && !hp.slices[p].frozen
            && policy.critic.is_none()
            && policy.actor.fuses_timeout_values()
    });
    let fused =
        if hp.continuous_dims == 0 && hp.action_branches.is_empty() && policy.critic.is_none() {
            policy.actor.record_fused_step_with_final(
                s,
                FusedRolloutCtx {
                    t,
                    row_b0,
                    rng_seed,
                    slot_obs: &mut slot.obs,
                    slot_aux: &mut slot.aux,
                    slot_term: &mut slot.term,
                    act: &mut io.act,
                    pst,
                    step_ctr,
                    obs: &io.obs,
                    rew: &io.rew,
                    term: &io.term,
                    trunc: &io.trunc,
                    mask: &io.mask,
                },
                previous,
            )
        } else {
            None
        };
    match fused {
        Some(res) => res,
        None => {
            policy.actor.record_infer_with_final(
                s,
                InferCtx {
                    row_b0,
                    obs: &io.obs,
                    term: &io.term,
                    trunc: &io.trunc,
                    dec_out: step_dec,
                    update_state: true,
                    cutoff: None,
                },
                previous.map(|obs| TimeoutValue {
                    obs,
                    aux: &mut slot.aux,
                    t: t - 1,
                    column: hp.value_col(),
                }),
            )?;
            if let Some(critic) = &mut policy.critic
                && let Some(obs) = &mut slot.critic_obs
            {
                critic.record_step(s, hp, io, t, row_b0, obs, &mut slot.aux, step_dec)?;
            }
            if let Some(samples) = &mut slot.samples {
                // SAFETY: the slot and environment tensors use validated aligned policy slices.
                // Actions and latent samples are preallocated with the same padded action stride.
                unsafe {
                    s.record(
                        sample_gaussian(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            samples.partition([bg, hp.tb, 2 * hp.action_stride]),
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.continuous_dims,
                            hp.action_stride,
                            2 * hp.action_stride
                        ]),
                    )?;
                }
            } else if !hp.action_branches.is_empty() {
                // SAFETY: the validated slice owns its aligned action rows, and masked
                // captures allocate the matching per-transition mask buffer.
                unsafe {
                    s.record(
                        sample_multi_discrete(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            &slot.mask,
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            &io.mask,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.n_actions,
                            hp.action_stride,
                            hp.action_branches.len(),
                            hp.action_branches.packed(),
                            hp.uses_action_mask
                        ]),
                    )?;
                }
            } else if hp.uses_action_mask {
                // SAFETY: `agents_per_policy % RBM == 0`, `row_b0` indexes this policy's disjoint
                // slice in `io.*`, `step_dec` is `[A_p, 16]`, and `slot` buffers match `[A_p/4, TB, F]`.
                unsafe {
                    s.record(
                        sample_categorical(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            (&mut slot.mask).partition([bg, hp.tb, ROW]),
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            &io.mask,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.n_actions,
                            true
                        ]),
                    )?;
                }
            } else {
                // SAFETY: `agents_per_policy % RBM == 0`, `row_b0` indexes this policy's disjoint
                // slice in `io.*`, `step_dec` is `[A_p, 16]`, and `slot` buffers match `[A_p/4, TB, F]`.
                unsafe {
                    s.record(
                        sample_categorical_unmasked(
                            (&mut slot.obs).partition([bg, hp.tb, hp.obs_stride]),
                            (&mut slot.aux).partition([bg, hp.tb, 8]),
                            (&mut slot.term).partition([bg, hp.tb, 1]),
                            pst.partition([RBM, 8]),
                            step_ctr.partition([RBM, 1]),
                            &io.act,
                            &*step_dec,
                            &io.obs,
                            &io.rew,
                            &io.term,
                            &io.trunc,
                            t,
                            row_b0,
                            rng_seed,
                        )
                        .generics(crate::generics![
                            A::TILE_NAME,
                            RBM,
                            bg,
                            B_BLK,
                            hp.tb,
                            hp.obs_stride,
                            hp.n_actions
                        ]),
                    )?;
                }
            }
            Ok(())
        }
    }
}

/// Records one `T`-step rollout across all `K` independent policies: per step, every policy runs
/// inference + sampling directly on its contiguous `[row_b0..]` slice (zero staging copies), optional
/// metric accumulation runs, then `Env::record_step` advances all `A` agents together, followed by a
/// read-only end-of-rollout bootstrap value pass.
pub(super) fn record_rollout<E: Env, A: Elem, S: PolicyState<A>>(
    s: &Scope,
    cx: &mut CaptureEnv<'_, E>,
    slot_idx: usize,
    scratch: &mut LearnerScratch<A>,
    slots: &mut [Slot<A>],
    policies: &mut [CapturedPolicy<A, S>],
) -> DevResult {
    for (policy, slice) in policies.iter_mut().zip(&cx.hp.slices) {
        if !slice.frozen {
            policy.actor.record_save_rollout_state(s, slot_idx)?;
        }
    }
    cx.io.io().validate()?;
    let horizon = cx.hp.cfg.horizon as i32;
    let num_policies = cx.hp.slices.len();
    for t in 0..horizon {
        for p in 0..num_policies {
            record_policy_step(s, cx, t, p, scratch, &mut slots[p], &mut policies[p])?;
        }
        if let (Some(ma), Some(step_m)) = (cx.metric_accum.as_mut(), cx.io.metrics.as_ref()) {
            // SAFETY: `agents % RBM == 0`, `m_cur`/`m_tot`/`step_m` have shape `[agents, ma.stride]`,
            // and `term`/`trunc` have shape `[agents, 1]`.
            unsafe {
                s.record(
                    accum_metrics(
                        (&mut ma.m_cur).partition([RBM, ma.stride]),
                        (&mut ma.m_tot).partition([RBM, ma.stride]),
                        step_m,
                        &cx.io.term,
                        &cx.io.trunc,
                    )
                    .generics(crate::generics![RBM, ma.stride]),
                )?;
            }
        }
        {
            let mut step_io = cx.io.io();
            cx.env
                .record_step(s, &mut step_io)
                .map_err(into_device_err)?;
        }
        if let (Some(rw), Some(step_m)) = (cx.reward_weights, cx.io.metrics.as_ref()) {
            record_combine_rewards(
                s,
                &mut cx.io.rew,
                step_m,
                rw,
                RBM,
                cx.io.layout.metric_stride,
            )?;
        }
        if let (Some(obs), Some(no_reset)) = (&cx.io.final_obs, &cx.io.no_reset) {
            for (p, slice) in cx.hp.slices.iter().enumerate() {
                // Custom policies can retain separate, read-only final inference.
                if slice.frozen
                    || policies[p].critic.is_some()
                    || policies[p].actor.fuses_timeout_values()
                {
                    continue;
                }
                let row_b0 = (slice.offset / RBM) as i32;
                let dec = &mut scratch.step_decs[p];
                policies[p].actor.record_infer(
                    s,
                    InferCtx {
                        row_b0,
                        obs,
                        term: no_reset,
                        trunc: no_reset,
                        dec_out: dec,
                        update_state: false,
                        cutoff: Some((&cx.io.term, &cx.io.trunc)),
                    },
                )?;
                let value_col = cx.hp.value_col();
                // SAFETY: each block owns RBM rows from this policy, or RBM/B_BLK groups in aux.
                // The decoder and flags cover that slice and t lies within the captured horizon.
                unsafe {
                    s.record(
                        pack_final_value(
                            (&mut slots[p].aux).partition([RBM / B_BLK, cx.hp.tb, 8]),
                            &*dec,
                            &cx.io.term,
                            &cx.io.trunc,
                            t,
                            row_b0,
                        )
                        .generics(crate::generics![
                            RBM,
                            RBM / B_BLK,
                            B_BLK,
                            cx.hp.tb,
                            value_col
                        ]),
                    )?;
                }
            }
        }
    }

    // Bootstrap end-of-rollout value `V(s_H)` without advancing recurrent hidden state for each
    // trainable policy, then pack `[v_H, r_{H-1}, term_{H-1}, trunc_{H-1}]` into `slots[p].tail`.
    for (p, slice) in cx.hp.slices.iter().enumerate() {
        if slice.frozen {
            continue;
        }
        let b0 = (slice.offset / RBM) as i32;
        // The same read-only inference completes the last timeout in this slot, before
        // the async rollout can switch buffers or refresh its policy weights.
        let previous = cx
            .io
            .final_obs
            .as_ref()
            .filter(|_| policies[p].critic.is_some() || policies[p].actor.fuses_timeout_values())
            .map(|obs| TimeoutValue {
                obs,
                aux: &mut slots[p].aux,
                t: horizon - 1,
                column: if policies[p].critic.is_some() {
                    VALUE_COL
                } else {
                    cx.hp.value_col()
                },
            });
        let (decoder, value_col) = if let Some(critic) = &mut policies[p].critic {
            critic.record_infer(s, cx.io, b0, previous)?;
            (&critic.step_dec, VALUE_COL)
        } else {
            policies[p].actor.record_infer_with_final(
                s,
                InferCtx {
                    row_b0: b0,
                    obs: &cx.io.obs,
                    term: &cx.io.term,
                    trunc: &cx.io.trunc,
                    dec_out: &mut scratch.step_decs[p],
                    update_state: false,
                    cutoff: None,
                },
                previous,
            )?;
            (&scratch.step_decs[p], cx.hp.value_col())
        };
        // SAFETY: `slice.count % RBM == 0`, `b0` is in bounds for `io.*`,
        // `tail` is `[slice.count, 4]`, and `step_decs[p]` is `[slice.count, 16]`.
        unsafe {
            s.record(
                pack_rollout_tail(
                    (&mut slots[p].tail).partition([RBM, 4]),
                    decoder,
                    &cx.io.rew,
                    &cx.io.term,
                    &cx.io.trunc,
                    b0,
                )
                .generics(crate::generics![RBM, value_col]),
            )?;
        }
    }
    Ok(())
}
