//! PPO hyperparameters, execution modes, and preflight configuration validation.

use crate::env::{Env, EnvLayout, MAX_OBS_DIM};
use crate::policy::Policy;
use crate::{Error, Result};

/// Minimum agent multiple for tiling validation (`4 * CH`).
pub(super) const BM_VAL: usize = 4;
/// Minimum gradient partial blocks per minibatch.
pub(super) const CH: usize = 64;
/// Agents per rollout block (`16` agents = `4` groups of `4` for full SM occupancy).
pub(super) const RBM: usize = 16;
/// Agents per block-time-major group.
pub(super) const B_BLK: usize = 4;
/// Required alignment on total agents (`32`).
pub(super) const AGENT_ALIGN: usize = 32;

const _: () = {
    assert!(RBM.is_power_of_two() && B_BLK.is_power_of_two());
    assert!(RBM.is_multiple_of(B_BLK) && BM_VAL == B_BLK);
    assert!(AGENT_ALIGN.is_multiple_of(RBM));
    assert!(CH.is_power_of_two() && CH >= 64);
};

/// Activation and Tensor Core precision for rollout and learner kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `f32` storage/accumulators with Ampere `tf32` Tensor Core `mma`.
    #[default]
    Fp32,
    /// Native `bf16` activations/shadow weights and `bf16` Tensor Core `mma` with `f32` master weights/accumulators.
    Bf16,
}

/// Rollout-to-learner execution schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Execution {
    /// Strict on-policy rollout and learner captured in one CUDA graph.
    #[default]
    Sync,
    /// Double-buffered rollout overlapped with the learner on a second CUDA stream via GPU events.
    Async,
}

/// PufferLib's CartPole defaults (`config/cartpole.ini`, 5.0) unless noted.
#[derive(Clone, Copy, Debug)]
pub struct PpoConfig {
    /// Total parallel agents across all roles (must equal `env.spec().num_envs`).
    pub agents: usize,
    /// Rows per minibatch per active policy (`agents_in_minibatch * horizon`).
    pub minibatch_size: usize,
    /// Rollout horizon `T` (`16`, `32`, or `64`; default `32`).
    pub horizon: usize,
    /// PPO optimization passes over each rollout (`>= 1`; default `1`).
    pub update_epochs: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Final learning rate as a fraction of `lr` (cosine anneal).
    pub min_lr_ratio: f32,
    /// Nesterov momentum.
    pub momentum: f32,
    /// PPO policy clip.
    pub clip: f32,
    /// Value clip.
    pub vf_clip: f32,
    /// Value loss weight.
    pub vf_coef: f32,
    /// Entropy bonus.
    pub ent_coef: f32,
    /// Global gradient-norm clip.
    pub max_grad_norm: f32,
    /// Discount.
    pub gamma: f32,
    /// GAE lambda.
    pub gae_lambda: f32,
    /// Total environment steps the cosine schedule is stretched over.
    pub total_timesteps: u64,
    /// Weight-init and exploration RNG seed.
    pub seed: u64,
    /// Activation and Tensor Core precision (`Fp32` or `Bf16`).
    pub precision: Precision,
    /// Rollout-to-learner schedule (`Sync` or `Async`).
    pub execution: Execution,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            agents: 4096,
            minibatch_size: 16384,
            horizon: 32,
            update_epochs: 1,
            lr: 0.05,
            min_lr_ratio: 0.0,
            momentum: 0.942_691,
            clip: 0.143_548,
            vf_clip: 3.908_33,
            vf_coef: 1.779_75,
            ent_coef: 0.01,
            max_grad_norm: 0.329_667,
            gamma: 0.99,
            gae_lambda: 0.95,
            total_timesteps: 15_000_000,
            seed: 73,
            precision: Precision::Fp32,
            execution: Execution::Sync,
        }
    }
}

impl PpoConfig {
    /// Agents per minibatch (`minibatch_size / horizon`).
    #[must_use]
    pub const fn mb_agents(&self) -> usize {
        match self.minibatch_size.checked_div(self.horizon) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Sets `minibatch_size = mb_agents * self.horizon` (prefer over computing rows by hand).
    #[must_use]
    pub const fn with_minibatch_agents(mut self, mb_agents: usize) -> Self {
        self.minibatch_size = mb_agents.saturating_mul(self.horizon);
        self
    }

    /// Environment steps executed per iteration (`agents * horizon`).
    #[must_use]
    pub const fn steps_per_iteration(&self) -> u64 {
        (self.agents as u64).saturating_mul(self.horizon as u64)
    }

    /// Validates shared PPO hyperparameters and rollout tiling.
    ///
    /// For multi-policy runs with unequal or frozen roles, per-policy slot-count checks are performed
    /// by [`super::PpoBuilder::build`].
    pub(super) fn validate_common(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Config(m));
        for (name, value, valid, range) in [
            (
                "gamma",
                self.gamma,
                (0.0..=1.0).contains(&self.gamma),
                "[0, 1]",
            ),
            (
                "gae_lambda",
                self.gae_lambda,
                (0.0..=1.0).contains(&self.gae_lambda),
                "[0, 1]",
            ),
            (
                "min_lr_ratio",
                self.min_lr_ratio,
                (0.0..=1.0).contains(&self.min_lr_ratio),
                "[0, 1]",
            ),
            (
                "momentum",
                self.momentum,
                (0.0..1.0).contains(&self.momentum),
                "[0, 1)",
            ),
            ("lr", self.lr, self.lr >= 0.0, "[0, +inf)"),
            ("clip", self.clip, self.clip >= 0.0, "[0, +inf)"),
            ("vf_clip", self.vf_clip, self.vf_clip >= 0.0, "[0, +inf)"),
            ("vf_coef", self.vf_coef, self.vf_coef >= 0.0, "[0, +inf)"),
            ("ent_coef", self.ent_coef, self.ent_coef >= 0.0, "[0, +inf)"),
            (
                "max_grad_norm",
                self.max_grad_norm,
                self.max_grad_norm > 0.0,
                "(0, +inf)",
            ),
        ] {
            if !value.is_finite() || !valid {
                return bad(format!("{name} must be finite and in {range}, got {value}"));
            }
        }
        if self.total_timesteps == 0 {
            return bad("total_timesteps must be positive, got 0".into());
        }
        if !matches!(self.horizon, 16 | 32 | 64) {
            return bad(format!(
                "horizon must be 16, 32, or 64, got {}",
                self.horizon
            ));
        }
        if self.update_epochs == 0 {
            return bad("update_epochs must be >= 1".into());
        }
        let t = self.horizon;
        let mb = self.mb_agents();
        if self.minibatch_size == 0 || !self.minibatch_size.is_multiple_of(t) {
            return bad(format!("minibatch_size must be a multiple of horizon {t}"));
        }
        if !mb.is_multiple_of(BM_VAL * CH) {
            return bad(format!(
                "minibatch agents ({mb}) must be a multiple of {}",
                BM_VAL * CH
            ));
        }
        if self.agents == 0 || !self.agents.is_multiple_of(RBM) {
            return bad(format!(
                "agents ({}) must be a non-zero multiple of {RBM}",
                self.agents
            ));
        }
        if !mb.is_power_of_two() && mb > 4096 {
            return bad("minibatch agents above 4096 must be a power of two".into());
        }
        let max_agents = i32::MAX as usize / (t * MAX_OBS_DIM);
        if self.agents > max_agents {
            return bad(format!(
                "agents ({}) exceeds CUDA tensor indexing limit ({max_agents})",
                self.agents
            ));
        }
        Ok(())
    }

    /// Checks exact-tiling requirements for a single-policy run before anything is allocated or compiled.
    pub fn validate(&self) -> Result<()> {
        self.validate_common()?;
        let mb = self.mb_agents();
        if !self.agents.is_multiple_of(mb) || !self.agents.is_multiple_of(AGENT_ALIGN) {
            return Err(Error::Config(format!(
                "agents ({}) must be a multiple of {mb} and {AGENT_ALIGN}",
                self.agents
            )));
        }
        Ok(())
    }

    /// Preflight-validates `self` together with `env`'s layout (slot count, obs/action dims, metrics, and tags)
    /// before any GPU allocation or kernel JIT compilation.
    pub fn validate_for<E: Env + ?Sized>(&self, env: &E) -> Result<EnvLayout> {
        self.validate()?;
        let layout = EnvLayout::from_env(env)?;
        if layout.num_envs != self.agents {
            return Err(Error::Config(format!(
                "env has {} slots, config wants {} agents",
                layout.num_envs, self.agents
            )));
        }
        Ok(layout)
    }

    /// Preflight-validates `self`, `env`, and `policy` compatibility before allocation or JIT compilation.
    pub fn validate_with<E: Env + ?Sized, M: Policy>(
        &self,
        env: &E,
        policy: &M,
    ) -> Result<EnvLayout> {
        let layout = self.validate_for(env)?;
        super::validate_policy_layout(policy, &layout)?;
        super::critic::validate_warm_start(layout, policy.initial_critic_weights(0))?;
        Ok(layout)
    }
}

/// Validated contiguous slot slice owned by one policy inside a [`super::Ppo`] trainer.
#[derive(Clone, Debug)]
pub(super) struct PolicySlice {
    /// Human-readable / checkpoint name (e.g. `"DEFENDER"`, `"HUNTER+CLOSER"`, or `"policy"`).
    pub(super) name: String,
    /// First agent slot owned by this policy (`offset % RBM == 0`).
    pub(super) offset: usize,
    /// Contiguous slot count owned by this policy.
    pub(super) count: usize,
    /// PPO minibatches per epoch (`count / mb_agents`; `0` when `frozen == true`).
    pub(super) num_mb: usize,
    /// Plays rollouts from fixed weights and skips learner/optimizer graphs completely.
    pub(super) frozen: bool,
}

/// Capture-time constants shared by rollout and learner graphs.
pub(super) struct Hyper {
    pub(super) cfg: PpoConfig,
    /// Sorted contiguous policy slices partitioning `0..cfg.agents`.
    pub(super) slices: Vec<PolicySlice>,
    /// Block-time-major groups (`B_BLK` agents each) per minibatch.
    pub(super) nb: usize,
    /// Weight-gradient partial blocks per minibatch.
    pub(super) ch: usize,
    pub(super) tb: usize,
    pub(super) tc: usize,
    pub(super) obs_dim: usize,
    pub(super) obs_stride: usize,
    pub(super) critic_obs_dim: usize,
    pub(super) critic_obs_stride: usize,
    pub(super) n_actions: usize,
    pub(super) action_branches: crate::ActionBranches,
    pub(super) continuous_dims: usize,
    pub(super) action_stride: usize,
    pub(super) uses_action_mask: bool,
    /// Uses categorical `ppo_seq_cat` / `ppo_seq_cat_unmasked` whenever `n_actions > 2` or masked.
    pub(super) use_cat: bool,
    pub(super) total_epochs: f32,
    pub(super) inv_nt: f32,
}

impl Hyper {
    pub(super) const fn value_col(&self) -> usize {
        if self.continuous_dims == 0 {
            self.n_actions
        } else {
            crate::env::ROW - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_numeric_settings_without_cuda() {
        PpoConfig::default().validate().unwrap();
        type Setter = fn(&mut PpoConfig, f32);
        let fields: [(&str, Setter, &[f32], &[f32]); 10] = [
            ("gamma", |c, v| c.gamma = v, &[0.0, 1.0], &[-0.01, 1.5]),
            (
                "gae_lambda",
                |c, v| c.gae_lambda = v,
                &[0.0, 1.0],
                &[-0.01, 1.01],
            ),
            (
                "min_lr_ratio",
                |c, v| c.min_lr_ratio = v,
                &[0.0, 1.0],
                &[-0.01, 1.01],
            ),
            (
                "momentum",
                |c, v| c.momentum = v,
                &[0.0, 0.999],
                &[-0.01, 1.0],
            ),
            ("lr", |c, v| c.lr = v, &[0.0], &[-0.01]),
            ("clip", |c, v| c.clip = v, &[0.0], &[-0.01]),
            ("vf_clip", |c, v| c.vf_clip = v, &[0.0], &[-0.01]),
            ("vf_coef", |c, v| c.vf_coef = v, &[0.0], &[-0.01]),
            ("ent_coef", |c, v| c.ent_coef = v, &[0.0], &[-0.01]),
            (
                "max_grad_norm",
                |c, v| c.max_grad_norm = v,
                &[f32::MIN_POSITIVE],
                &[0.0, -0.01],
            ),
        ];
        for (name, set, valid, invalid) in fields {
            for &value in valid {
                let mut cfg = PpoConfig::default();
                set(&mut cfg, value);
                cfg.validate().unwrap();
            }
            for value in invalid
                .iter()
                .copied()
                .chain([f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
            {
                let mut cfg = PpoConfig::default();
                set(&mut cfg, value);
                assert!(matches!(cfg.validate(), Err(Error::Config(msg)) if msg.contains(name)));
            }
        }
        let cfg = PpoConfig {
            total_timesteps: 0,
            ..PpoConfig::default()
        };
        assert!(
            matches!(cfg.validate(), Err(Error::Config(msg)) if msg.contains("total_timesteps"))
        );
    }
}
