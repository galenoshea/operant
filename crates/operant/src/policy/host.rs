//! Pure-CPU allocation-free policy inference ([`HostPolicy`]).

use std::sync::Arc;

use super::checkpoint::{ModelKind, PolicyWeights, ROW};

/// Single-agent CPU inference session (supports both [`ModelKind::MinGru`] and [`ModelKind::Mlp`]).
///
/// Shares immutable [`PolicyWeights`] via [`Arc`] so multiple agents can run with zero weight copies,
/// and provides [`Self::forward_into`] and [`Self::act_greedy`] for zero-allocation hot-path evaluation.
#[derive(Clone, Debug)]
pub struct HostPolicy {
    w: Arc<PolicyWeights>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    enc_buf: Vec<f32>,
    x1_buf: Vec<f32>,
    x2_buf: Vec<f32>,
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

impl HostPolicy {
    /// Fresh policy with zeroed recurrent state.
    #[must_use]
    pub fn new(weights: PolicyWeights) -> Self {
        Self::from_shared(Arc::new(weights))
    }

    /// Fresh policy sharing immutable [`PolicyWeights`] with zero weight duplication.
    #[must_use]
    pub fn from_shared(weights: Arc<PolicyWeights>) -> Self {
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

    /// Returns the shared [`PolicyWeights`] backing this inference session.
    #[must_use]
    pub fn weights(&self) -> &Arc<PolicyWeights> {
        &self.w
    }

    /// Sets the recurrent state (e.g. to match a GPU rollout) when `h1.len() == h2.len() == hidden`.
    pub fn set_hidden(&mut self, h1: &[f32], h2: &[f32]) {
        if h1.len() == self.w.hidden && h2.len() == self.w.hidden {
            self.h1.copy_from_slice(h1);
            self.h2.copy_from_slice(h2);
        }
    }

    /// Validates input before changing recurrent state. The output buffer follows
    /// [`Self::forward_into`] and can be empty for value-only inference.
    pub fn try_forward_into(
        &mut self,
        obs: &[f32],
        logits_out: &mut [f32],
        reset: bool,
    ) -> crate::Result<f32> {
        self.w.validate_observation(obs)?;
        Ok(self.forward_into(obs, logits_out, reset))
    }

    /// Allocation-free single-agent forward pass into `logits_out`, returning the scalar value estimate.
    ///
    /// Writes `n = logits_out.len().min(15)` action logits into `logits_out[..n]` (using the checkpoint's
    /// stored `n_actions` when non-zero to locate the value column, or `n` for legacy `v1`/`v2` files).
    /// For continuous checkpoints, writes the unsquashed means instead.
    /// For a centralized critic checkpoint, the actor head's value is not the centralized
    /// estimate. Evaluate the attached critic separately on a centralized observation.
    pub fn forward_into(&mut self, obs: &[f32], logits_out: &mut [f32], reset: bool) -> f32 {
        let h = self.w.hidden;
        let d = obs.len().min(self.w.obs_stride);
        match self.w.kind {
            ModelKind::MinGru => {
                if reset {
                    self.h1.fill(0.0);
                    self.h2.fill(0.0);
                }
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
            }
            ModelKind::Mlp => {
                for (j, z) in self.x1_buf.iter_mut().enumerate() {
                    let s: f32 = (0..d).map(|k| obs[k] * self.w.enc[k * h + j]).sum();
                    *z = s * sigmoid(s);
                }
                for (j, z) in self.x2_buf.iter_mut().enumerate() {
                    let s: f32 = (0..h).map(|k| self.x1_buf[k] * self.w.gru[k * h + j]).sum();
                    *z = s * sigmoid(s);
                }
            }
        }
        let x2 = &self.x2_buf;
        let dec = &self.w.dec;
        let dot = |col: usize| (0..h).map(|k| x2[k] * dec[k * ROW + col]).sum();
        let val_col = if self.w.continuous_dims != 0 {
            ROW - 1
        } else if self.w.n_actions > 0 {
            self.w.n_actions.min(ROW - 1)
        } else {
            logits_out.len().min(ROW - 1)
        };
        let out_n = logits_out.len().min(if self.w.continuous_dims == 0 {
            val_col
        } else {
            self.w.continuous_dims
        });
        for (c, slot) in logits_out.iter_mut().enumerate().take(out_n) {
            *slot = dot(c);
        }
        dot(val_col)
    }

    /// Writes deterministic continuous actions (`tanh(mean)`) and returns the value estimate.
    ///
    /// `actions` must have exactly the checkpoint's continuous action dimensions.
    pub fn act_continuous_into(&mut self, obs: &[f32], actions: &mut [f32]) -> crate::Result<f32> {
        let dims = self.w.continuous_dims;
        if dims == 0 || actions.len() != dims {
            return Err(crate::Error::Config(format!(
                "expected a continuous checkpoint and {dims} outputs, got {} outputs",
                actions.len()
            )));
        }
        let value = self.try_forward_into(obs, actions, false)?;
        for action in actions {
            *action = action.tanh();
        }
        Ok(value)
    }

    /// Chooses one greedy index per branch and returns the value estimate.
    ///
    /// For dynamic legal-action masks, use [`Self::forward_into`] and apply the mask to
    /// the returned logits in branch order.
    pub fn act_multi_discrete_into(
        &mut self,
        obs: &[f32],
        actions: &mut [u32],
    ) -> crate::Result<f32> {
        let branches = self.w.action_branches;
        if branches.is_empty() || actions.len() != branches.len() {
            return Err(crate::Error::Config(format!(
                "expected a multi-discrete checkpoint and {} output branches, got {}",
                branches.len(),
                actions.len()
            )));
        }
        let mut logits = [0.0; ROW - 1];
        let value = self.try_forward_into(obs, &mut logits, false)?;
        let mut start = 0;
        for (action, len) in actions.iter_mut().zip(branches.sizes()) {
            let end = start + len;
            *action = logits[start..end]
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i as u32);
            start = end;
        }
        Ok(value)
    }

    /// Chooses the greedy scalar discrete action, returning an error for vector actions.
    pub fn try_act_greedy(&mut self, obs: &[f32], reset: bool) -> crate::Result<u32> {
        if self.w.continuous_dims != 0 {
            return Err(crate::Error::Config(
                "discrete action requested from a continuous checkpoint; use act_continuous_into"
                    .into(),
            ));
        }
        if !self.w.action_branches.is_empty() {
            return Err(crate::Error::Config(
                "scalar action requested from a multi-discrete checkpoint; use act_multi_discrete_into"
                    .into(),
            ));
        }
        self.w.validate_observation(obs)?;
        Ok(self.act_greedy(obs, reset))
    }

    /// Allocation-free greedy action selection for a known scalar discrete checkpoint.
    ///
    /// Use [`Self::try_act_greedy`] when the checkpoint's action space is unknown.
    ///
    /// Uses the checkpoint's stored `n_actions` when available (`v3` checkpoints), falling back to
    /// `2` for legacy `v1`/`v2` binary checkpoints. For legacy multi-action `v2` checkpoints, use
    /// [`Self::act_greedy_n`].
    pub fn act_greedy(&mut self, obs: &[f32], reset: bool) -> u32 {
        let n = if self.w.n_actions > 0 {
            self.w.n_actions
        } else {
            2
        };
        self.act_greedy_n(obs, n, reset)
    }

    /// Allocation-free greedy selection for a known scalar discrete checkpoint with an explicit
    /// `n_actions` (`2..=15`).
    pub fn act_greedy_n(&mut self, obs: &[f32], n_actions: usize, reset: bool) -> u32 {
        let n = n_actions.clamp(2, ROW - 1);
        let mut logits = [0.0_f32; ROW - 1];
        let _ = self.forward_into(obs, &mut logits[..n], reset);
        logits[..n]
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .map_or(0, |(i, _)| i as u32)
    }
}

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
    fn checked_actions_reject_invalid_observations_before_recurrent_updates() {
        let weights = PolicyWeights::new_mingru(
            32,
            4,
            16,
            2,
            vec![0.01; 16 * 32],
            vec![0.01; 2 * 32 * 128],
            vec![0.01; 32 * 16],
        )
        .unwrap();
        let mut actor = HostPolicy::new(weights);
        actor.try_act_greedy(&[1.0; 4], true).unwrap();
        let history = actor.h1.clone();
        for obs in [
            &[1.0; 3][..],
            &[1.0; 5],
            &[f32::NAN; 4],
            &[f32::INFINITY; 4],
        ] {
            assert!(actor.try_act_greedy(obs, true).is_err());
            assert_eq!(actor.h1, history);
        }
    }
}
