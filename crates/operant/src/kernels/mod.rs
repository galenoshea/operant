#![allow(unreachable_pub)]
//! cuTile GPU kernels for rollouts, policies, PPO loss/GAE, Muon updates, and telemetry reductions.
//!
//! Each kernel family lives in its own focused submodule and is explicitly re-exported here.

mod critic;
mod mingru;
mod mlp;
mod muon;
mod ppo_loss;
mod rollout;
mod util;

pub use crate::generics;
pub(crate) use critic::{merge_critic_values, record_critic_step, split_critic_gradients};

pub(crate) use mingru::mingru_infer_with_final;
pub use mingru::{
    dec_bwd, dec_fwd, enc_gru1_fwd, gru1_enc_bwd_fused, gru2_bwd_fused, gru2_fwd, mingru_infer,
    policy_step_bin,
};
pub(crate) use mlp::mlp_infer_with_final;
pub use mlp::{mlp_bwd, mlp_fwd, mlp_infer, mlp_muon_mat, mlp_reduce_mat};
pub use muon::{copy_w_all, muon_step_all, reduce_all_grads};
pub use ppo_loss::{
    ppo_seq, ppo_seq_cat, ppo_seq_cat_unmasked, ppo_seq_gaussian, ppo_seq_multi_discrete,
    sample_gaussian, sample_multi_discrete,
};
pub(crate) use ppo_loss::{ppo_seq_cat_mode, ppo_seq_cat_unmasked_mode};
pub(crate) use rollout::pack_final_value;
pub use rollout::{pack_rollout_tail, sample_categorical, sample_categorical_unmasked};
pub use util::{
    accum_metrics, combine_rewards, combine_rewards_1, copy_row, ep_totals_f64, loss_sums, lr_sched,
};
