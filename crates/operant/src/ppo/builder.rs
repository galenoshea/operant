//! Role-to-policy binding builder ([`PpoBuilder`]) supporting unequal role counts, shared policies,
//! and frozen self-play / league checkpoints.

use std::sync::Arc;

use super::Ppo;
use super::config::{AGENT_ALIGN, PolicySlice, PpoConfig, RBM};
use crate::env::{Env, EnvLayout, RoleRange};
use crate::policy::{Policy, PolicyWeights};
use crate::{CudaStream, Error, Result};

/// Selects one or more named roles for [`PpoBuilder::policy`] or [`PpoBuilder::frozen`].
pub trait RoleSelector {
    /// Converts this selector into the list of role names to bind to one policy.
    fn into_role_names(self) -> Vec<String>;
}

impl RoleSelector for &str {
    fn into_role_names(self) -> Vec<String> {
        vec![self.to_string()]
    }
}

impl<const N: usize> RoleSelector for [&str; N] {
    fn into_role_names(self) -> Vec<String> {
        self.into_iter().map(str::to_string).collect()
    }
}

impl RoleSelector for &[&str] {
    fn into_role_names(self) -> Vec<String> {
        self.iter().map(|s| (*s).to_string()).collect()
    }
}

struct PendingBinding<M> {
    name: Option<String>,
    roles: Vec<String>,
    spec: Result<M>,
    frozen: bool,
}

/// Builder for binding named environment roles to trainable or frozen policies in [`Ppo`].
///
/// Supports:
/// - **Independent policies per role:** `.policy("DEFENDER", spec)` or `.policy_per_role(spec)`.
/// - **Shared policy across multiple contiguous roles:** `.policy(["HUNTER", "CLOSER"], spec)`.
/// - **Unequal slot counts:** e.g. 256 `"LEADER"` slots + 768 `"FOLLOWER"` slots.
/// - **Frozen league opponents:** `.frozen("OLD", weights)` plays rollouts and skips all learner/optimizer work.
pub struct PpoBuilder<E: Env, M: Policy> {
    stream: Arc<CudaStream>,
    cfg: PpoConfig,
    env: E,
    bindings: Vec<PendingBinding<M>>,
}

impl<E: Env, M: Policy> PpoBuilder<E, M> {
    pub(super) fn new(stream: &Arc<CudaStream>, cfg: PpoConfig, env: E) -> Self {
        Self {
            stream: Arc::clone(stream),
            cfg,
            env,
            bindings: Vec::new(),
        }
    }

    /// Binds one or more contiguous named `roles` to a trainable policy `spec`.
    #[must_use]
    pub fn policy(mut self, roles: impl RoleSelector, spec: M) -> Self {
        self.bindings.push(PendingBinding {
            name: None,
            roles: roles.into_role_names(),
            spec: Ok(spec),
            frozen: false,
        });
        self
    }

    /// Binds one or more contiguous named `roles` to a **frozen** checkpoint loaded via [`Policy::from_weights`].
    ///
    /// Frozen policies execute rollout inference normally (including recurrent state) and skip all
    /// learner forward/backward/optimizer kernels.
    #[must_use]
    pub fn frozen(mut self, roles: impl RoleSelector, weights: PolicyWeights) -> Self {
        self.bindings.push(PendingBinding {
            name: None,
            roles: roles.into_role_names(),
            spec: M::from_weights(weights),
            frozen: true,
        });
        self
    }

    /// Binds every role declared in `env.spec().roles` to its own independent policy cloned from `spec`.
    ///
    /// If `spec` holds per-policy warm-start weights (e.g. `MinGru::with_initial_weights(vec_of_k)`),
    /// each role receives its corresponding entry by index (`0..roles.len()`).
    #[must_use]
    pub fn policy_per_role(mut self, spec: M) -> Self
    where
        M: Clone,
    {
        for role in &self.env.spec().roles {
            self.bindings.push(PendingBinding {
                name: Some(role.name.clone()),
                roles: vec![role.name.clone()],
                spec: Ok(spec.clone()),
                frozen: false,
            });
        }
        self
    }

    /// Validates all role bindings, tiling constraints, and policy layouts, then builds [`Ppo`].
    pub fn build(self) -> Result<Ppo<E, M>> {
        self.cfg.validate_common()?;
        let env_spec = self.env.spec();
        let layout = EnvLayout::from_spec(&env_spec)?;
        if layout.num_envs != self.cfg.agents {
            return Err(Error::Config(format!(
                "env has {} slots, config wants {} agents",
                layout.num_envs, self.cfg.agents
            )));
        }
        if env_spec.roles.is_empty() {
            return Err(Error::Config(
                "Ppo::builder requires the environment's EnvSpec to declare roles (use EnvSpec::uniform_roles / role_ranges, or Ppo::with_policy for a single shared policy)".into(),
            ));
        }
        if self.bindings.is_empty() {
            return Err(Error::Config(
                "Ppo::builder requires at least one .policy(...) or .frozen(...) binding".into(),
            ));
        }

        let mb = self.cfg.mb_agents();
        let mut bound_role = vec![false; env_spec.roles.len()];
        let mut resolved: Vec<(PolicySlice, M)> = Vec::with_capacity(self.bindings.len());

        for binding in self.bindings {
            let policy_spec = binding.spec?;
            super::validate_policy_layout(&policy_spec, &layout)?;
            if binding.roles.is_empty() {
                return Err(Error::Config(
                    "policy binding must specify at least one role name".into(),
                ));
            }
            let mut matched: Vec<&RoleRange> = Vec::with_capacity(binding.roles.len());
            for rname in &binding.roles {
                let idx = env_spec
                    .roles
                    .iter()
                    .position(|r| r.name == *rname)
                    .ok_or_else(|| {
                        let known: Vec<&str> =
                            env_spec.roles.iter().map(|r| r.name.as_str()).collect();
                        Error::Config(format!(
                            "unknown role '{rname}' (env declares roles: {known:?})"
                        ))
                    })?;
                if bound_role[idx] {
                    return Err(Error::Config(format!(
                        "role '{rname}' was bound to more than one policy"
                    )));
                }
                bound_role[idx] = true;
                matched.push(&env_spec.roles[idx]);
            }
            matched.sort_by_key(|r| r.offset);
            let start = matched[0].offset;
            let mut end = start;
            for r in &matched {
                if r.offset != end {
                    return Err(Error::Config(format!(
                        "roles {:?} bound to one policy must occupy contiguous slots in EnvSpec",
                        binding.roles
                    )));
                }
                end += r.count;
            }
            let count = end - start;
            let name = binding.name.unwrap_or_else(|| {
                matched
                    .iter()
                    .map(|r| r.name.as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            });
            if !start.is_multiple_of(RBM) || !count.is_multiple_of(RBM) {
                return Err(Error::Config(format!(
                    "policy '{name}' slice [{start}..{end}) (count {count}) must be aligned to {RBM} slots"
                )));
            }
            let num_mb = if binding.frozen {
                0
            } else {
                if !count.is_multiple_of(mb) || !count.is_multiple_of(AGENT_ALIGN) {
                    return Err(Error::Config(format!(
                        "trainable policy '{name}' has {count} slots; must be a multiple of minibatch agents ({mb}) and {AGENT_ALIGN}"
                    )));
                }
                count / mb
            };
            resolved.push((
                PolicySlice {
                    name,
                    offset: start,
                    count,
                    num_mb,
                    frozen: binding.frozen,
                },
                policy_spec,
            ));
        }

        for (i, &is_bound) in bound_role.iter().enumerate() {
            if !is_bound {
                return Err(Error::Config(format!(
                    "role '{}' in EnvSpec was not bound to any policy",
                    env_spec.roles[i].name
                )));
            }
        }

        // Keep policies sorted by slot offset so concatenating per-policy `pst` spans `0..agents`.
        resolved.sort_by_key(|(s, _)| s.offset);
        let (slices, specs): (Vec<PolicySlice>, Vec<M>) = resolved.into_iter().unzip();
        Ppo::build_from_slices(
            &self.stream,
            self.cfg,
            self.env,
            env_spec,
            layout,
            slices,
            &specs,
        )
    }
}
