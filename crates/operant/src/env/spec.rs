//! Declarative environment specification ([`EnvSpec`]), contiguous [`SlotGrid`], and validated [`EnvLayout`].

use crate::metrics::{MAX_METRICS, MetricSpec, SlotTag, metric_stride};
use crate::{ActionBranches, Error, Result};

/// Alignment width for padded observation tiles and decoder/action-mask rows (`16`).
pub const ROW: usize = 16;

/// Maximum supported observation dimension (`128`; padded on device to a power-of-two stride in `{16, 32, 64, 128}`).
pub const MAX_OBS_DIM: usize = 128;

const _: () = {
    assert!(ROW.is_power_of_two());
    assert!(MAX_OBS_DIM.is_power_of_two() && MAX_OBS_DIM >= ROW);
    assert!(MAX_METRICS.is_power_of_two() && MAX_METRICS <= ROW);
};

/// Contiguous role-major slot layout for `instances` parallel worlds × `roles` agents per world.
///
/// Role `r` occupies the contiguous slot slice `[r * instances .. (r + 1) * instances)`, matching
/// Operant's zero-copy per-policy GPU buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotGrid {
    /// Parallel simulated worlds (e.g. 2,048 four-car races).
    pub instances: usize,
    /// Distinct agent seats / roles per world (e.g. 4 cars per race).
    pub roles: usize,
}

impl SlotGrid {
    /// Creates a contiguous role-major grid of `instances * roles` slots.
    #[must_use]
    pub const fn new(instances: usize, roles: usize) -> Self {
        Self { instances, roles }
    }

    /// Total parallel agent slots (`instances * roles`).
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.instances * self.roles
    }

    /// Maps `(instance, role)` to contiguous role-aligned slot `role * instances + instance`.
    #[must_use]
    pub const fn slot(&self, instance: usize, role: usize) -> usize {
        role * self.instances + instance
    }

    /// Returns the contiguous `(offset, count)` slot slice for `role`.
    #[must_use]
    pub const fn role_range(&self, role: usize) -> (usize, usize) {
        (role * self.instances, self.instances)
    }

    /// Builds the contiguous role-ID vector `[0, ..., 0, 1, ..., 1, ...]` for [`EnvSpec::uniform_roles`].
    #[must_use]
    pub fn role_ids(&self) -> Vec<u16> {
        let mut ids = Vec::with_capacity(self.num_envs());
        for r in 0..self.roles {
            ids.resize(ids.len() + self.instances, r as u16);
        }
        ids
    }
}

/// Validated contiguous slot range `[offset .. offset + count)` owned by one named role.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleRange {
    /// Human-readable role name (e.g. `"DEFENDER"`, `"BOSS"`).
    pub name: String,
    /// First slot index owned by this role.
    pub offset: usize,
    /// Number of contiguous slots owned by this role.
    pub count: usize,
}

/// Declarative description of a batched GPU environment returned once by [`super::Env::spec`].
#[derive(Clone, Debug)]
pub struct EnvSpec {
    /// Number of parallel agent slots (`N`).
    pub num_envs: usize,
    /// Exact observation values per slot (`1..=128`).
    pub obs_dim: usize,
    /// Centralized critic input width per slot, or zero to use the actor observation.
    pub critic_obs_dim: usize,
    /// Discrete logit count (`2..=15`), summed across branches. Zero for continuous actions.
    pub n_actions: usize,
    /// Branch layout for multi-discrete actions.
    pub action_branches: ActionBranches,
    /// Continuous action dimensions, or zero for discrete actions.
    pub continuous_dims: usize,
    /// Whether `record_step` / `reset` writes dynamic legal-action masks to `StepIo::mask`.
    pub uses_action_mask: bool,
    /// Whether the environment writes pre-reset observations for time-limit bootstrapping.
    pub uses_final_observations: bool,
    /// Optional human-readable names for discrete actions `0..n_actions`.
    pub action_names: Vec<String>,
    /// Optional custom GPU metrics (`0..=16`) written per step into `StepIo::metrics`.
    pub metric_specs: Vec<MetricSpec>,
    /// Optional static grouping axes over slots `0..num_envs` (e.g. `"map"`, `"difficulty"`).
    pub slot_tags: Vec<SlotTag>,
    /// Optional contiguous role definitions (also surfaced as the `"role"` tag in telemetry).
    pub roles: Vec<RoleRange>,
    /// Optional initial per-role reward-weight overrides `(role_name, [(metric_name, weight), ...])`.
    pub role_reward_weights: Vec<(String, Vec<(String, f32)>)>,
}

impl EnvSpec {
    /// Creates a minimal specification for an unmasked environment with `num_envs` slots,
    /// `obs_dim` observations, and `n_actions` discrete actions.
    #[must_use]
    pub fn new(num_envs: usize, obs_dim: usize, n_actions: usize) -> Self {
        Self {
            num_envs,
            obs_dim,
            critic_obs_dim: 0,
            n_actions,
            action_branches: ActionBranches::default(),
            continuous_dims: 0,
            uses_action_mask: false,
            uses_final_observations: false,
            action_names: Vec::new(),
            metric_specs: Vec::new(),
            slot_tags: Vec::new(),
            roles: Vec::new(),
            role_reward_weights: Vec::new(),
        }
    }

    /// Creates an environment with `dims` normalized continuous actions per slot in `[-1, 1]`.
    #[must_use]
    pub fn continuous(num_envs: usize, obs_dim: usize, dims: usize) -> Self {
        Self {
            continuous_dims: dims,
            ..Self::new(num_envs, obs_dim, 0)
        }
    }

    /// Creates an environment with one categorical choice per action branch in each slot.
    #[must_use]
    pub fn multi_discrete(num_envs: usize, obs_dim: usize, branches: ActionBranches) -> Self {
        Self {
            action_branches: branches,
            ..Self::new(num_envs, obs_dim, branches.logit_count())
        }
    }

    /// Enables centralized critic observations, aligned by slot with the actor observations.
    #[must_use]
    pub const fn critic_observations(mut self, dims: usize) -> Self {
        self.critic_obs_dim = dims;
        self
    }

    /// Requests exact time-limit bootstrapping from the pre-reset successor observations.
    ///
    /// Write `StepIo::final_obs` on every truncated slot, or `StepIo::final_critic_obs`
    /// when using a centralized critic. Ordinary and terminal rows are ignored.
    #[must_use]
    pub const fn final_observations(mut self) -> Self {
        self.uses_final_observations = true;
        self
    }

    /// Declares that `reset` and `record_step` write dynamic legal-action masks into `StepIo::mask`.
    #[must_use]
    pub const fn masked(mut self) -> Self {
        self.uses_action_mask = true;
        self
    }

    /// Sets human-readable labels for discrete actions `0..n_actions`.
    #[must_use]
    pub fn actions(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.action_names = names.into_iter().map(Into::into).collect();
        self
    }

    /// Declares custom per-step GPU metrics (`0..=16`) accumulated per episode on device.
    #[must_use]
    pub fn metrics(mut self, specs: &[MetricSpec]) -> Self {
        self.metric_specs = specs.to_vec();
        self
    }

    /// Attaches a static grouping axis over slots `0..num_envs` (e.g. `"map"`, `"difficulty"`).
    #[must_use]
    pub fn tag(
        mut self,
        axis: impl Into<String>,
        labels: impl IntoIterator<Item = impl Into<String>>,
        slot_ids: Vec<u16>,
    ) -> Self {
        self.slot_tags.push(SlotTag::new(axis, labels, slot_ids));
        self
    }

    /// Declares equal-size contiguous roles using a [`SlotGrid`] (e.g. 4 cars per race),
    /// and registers a `"role"` [`SlotTag`] for monitor breakdowns.
    #[must_use]
    pub fn uniform_roles(
        mut self,
        grid: SlotGrid,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let label_vec: Vec<String> = labels.into_iter().map(Into::into).collect();
        self.roles = label_vec
            .iter()
            .enumerate()
            .map(|(r, name)| {
                let (offset, count) = grid.role_range(r);
                RoleRange {
                    name: name.clone(),
                    offset,
                    count,
                }
            })
            .collect();
        self.slot_tags
            .push(SlotTag::new("role", label_vec, grid.role_ids()));
        self
    }

    /// Declares contiguous roles with arbitrary (possibly unequal) slot counts in order, e.g.
    /// `.role_ranges([("LEADER", 256), ("FOLLOWER", 768)])`.
    #[must_use]
    pub fn role_ranges(
        mut self,
        ranges: impl IntoIterator<Item = (impl Into<String>, usize)>,
    ) -> Self {
        let mut labels = Vec::new();
        let mut slot_ids = Vec::with_capacity(self.num_envs);
        let mut role_ranges = Vec::new();
        let mut offset = 0usize;
        for (idx, (name, count)) in ranges.into_iter().enumerate() {
            let name = name.into();
            labels.push(name.clone());
            slot_ids.resize(slot_ids.len() + count, idx as u16);
            role_ranges.push(RoleRange {
                name,
                offset,
                count,
            });
            offset += count;
        }
        self.roles = role_ranges;
        self.slot_tags.push(SlotTag::new("role", labels, slot_ids));
        self
    }

    /// Sets initial reward-term weights for all slots belonging to `role`.
    ///
    /// Overrides the default weights from [`MetricSpec::reward`] / [`MetricSpec::reward_mean`]
    /// for the named channels on that role. Requires at least one reward-term metric channel.
    #[must_use]
    pub fn role_reward_weights(mut self, role: impl Into<String>, weights: &[(&str, f32)]) -> Self {
        self.role_reward_weights.push((
            role.into(),
            weights.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
        ));
        self
    }

    /// Returns `true` when any declared metric channel uses [`MetricSpec::reward`] or
    /// [`MetricSpec::reward_mean`], enabling GPU weighted reward combination.
    #[must_use]
    pub fn has_reward_terms(&self) -> bool {
        self.metric_specs.iter().any(MetricSpec::is_reward_term)
    }
}

/// Host-side per-slot reward-weight table (`[num_envs * metric_stride]`) built from an [`EnvSpec`].
#[derive(Clone, Debug)]
pub(crate) struct RewardWeightTable {
    num_envs: usize,
    metric_stride: usize,
    metric_names: Vec<String>,
    roles: Vec<RoleRange>,
    weights: Vec<f32>,
}

impl RewardWeightTable {
    /// Validates and builds the initial `[num_envs, metric_stride]` reward-weight matrix from `spec`.
    /// Returns `Ok(None)` when `spec` declares no reward-term metrics.
    pub(crate) fn from_spec(spec: &EnvSpec, layout: EnvLayout) -> Result<Option<Self>> {
        let has_terms = spec.has_reward_terms();
        if !has_terms {
            if !spec.role_reward_weights.is_empty() {
                return Err(Error::Config(
                    "EnvSpec::role_reward_weights requires at least one MetricSpec::reward or MetricSpec::reward_mean channel".into(),
                ));
            }
            return Ok(None);
        }
        let stride = layout.metric_stride;
        let mut weights = vec![0.0_f32; layout.num_envs * stride];
        for (ch, m) in spec.metric_specs.iter().enumerate() {
            if let Some(w) = m.reward_weight {
                if !w.is_finite() {
                    return Err(Error::Config(format!(
                        "metric '{}' has non-finite default reward weight {w}",
                        m.name
                    )));
                }
                for slot in 0..layout.num_envs {
                    weights[slot * stride + ch] = w;
                }
            }
        }
        let mut table = Self {
            num_envs: layout.num_envs,
            metric_stride: stride,
            metric_names: spec
                .metric_specs
                .iter()
                .map(|m| m.name.to_string())
                .collect(),
            roles: spec.roles.clone(),
            weights,
        };
        for (role, pairs) in &spec.role_reward_weights {
            let borrowed: Vec<(&str, f32)> = pairs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            table.set_role(role, &borrowed)?;
        }
        Ok(Some(table))
    }

    fn resolve_updates(&self, updates: &[(&str, f32)]) -> Result<Vec<(usize, f32)>> {
        let mut resolved = Vec::with_capacity(updates.len());
        for &(name, w) in updates {
            if !w.is_finite() {
                return Err(Error::Config(format!(
                    "reward weight for metric '{name}' must be finite, got {w}"
                )));
            }
            let ch = self
                .metric_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| {
                    Error::Config(format!(
                        "unknown reward metric '{name}' (declared metrics: {:?})",
                        self.metric_names
                    ))
                })?;
            resolved.push((ch, w));
        }
        Ok(resolved)
    }

    /// Atomically updates the named metric weights across every slot (`0..num_envs`).
    pub(crate) fn set_all(&mut self, updates: &[(&str, f32)]) -> Result<()> {
        let resolved = self.resolve_updates(updates)?;
        let stride = self.metric_stride;
        for slot in 0..self.num_envs {
            for &(ch, w) in &resolved {
                self.weights[slot * stride + ch] = w;
            }
        }
        Ok(())
    }

    /// Atomically updates the named metric weights for all slots belonging to `role`.
    pub(crate) fn set_role(&mut self, role: &str, updates: &[(&str, f32)]) -> Result<()> {
        let range = self
            .roles
            .iter()
            .find(|r| r.name == role)
            .cloned()
            .ok_or_else(|| {
                let known: Vec<&str> = self.roles.iter().map(|r| r.name.as_str()).collect();
                Error::Config(format!(
                    "unknown role '{role}' for reward weights (declared roles: {known:?})"
                ))
            })?;
        let resolved = self.resolve_updates(updates)?;
        let stride = self.metric_stride;
        for slot in range.offset..(range.offset + range.count) {
            for &(ch, w) in &resolved {
                self.weights[slot * stride + ch] = w;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn row(&self, slot: usize) -> Option<&[f32]> {
        (slot < self.num_envs).then(|| {
            let start = slot * self.metric_stride;
            &self.weights[start..start + self.metric_stride]
        })
    }

    /// Flat `[num_envs * metric_stride]` host weight buffer.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.weights
    }

    /// Padded column stride (`metric_stride`).
    #[cfg(feature = "cuda")]
    #[must_use]
    pub(crate) const fn metric_stride(&self) -> usize {
        self.metric_stride
    }
}

/// Validated, padded device tensor layout derived from an [`EnvSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnvLayout {
    /// Parallel environment slots (`spec.num_envs`).
    pub num_envs: usize,
    /// Exact observation width (`1..=128`).
    pub obs_dim: usize,
    /// Centralized critic input width per slot, or zero to use the actor observation.
    pub critic_obs_dim: usize,
    /// Power-of-two padded observation stride (`16`, `32`, `64`, or `128`).
    pub obs_stride: usize,
    /// Discrete logit count, summed across branches. Zero for continuous actions.
    pub n_actions: usize,
    /// Branch layout for multi-discrete actions.
    pub action_branches: ActionBranches,
    /// Continuous action dimensions, or zero for discrete actions.
    pub continuous_dims: usize,
    /// Whether the environment writes dynamic legal-action masks into `StepIo::mask`.
    pub uses_action_mask: bool,
    /// Whether the environment writes pre-reset observations for time-limit bootstrapping.
    pub uses_final_observations: bool,
    /// Number of declared custom GPU metrics (`0..=16`).
    pub metric_count: usize,
    /// Power-of-two padded custom metrics stride (`0`, `1`, `2`, `4`, `8`, or `16`).
    pub metric_stride: usize,
}

impl EnvLayout {
    /// Padded action row width. Continuous rows use their first `continuous_dims` columns.
    #[must_use]
    pub const fn action_stride(&self) -> usize {
        self.action_components().next_power_of_two()
    }

    /// Number of active action components per slot.
    #[must_use]
    pub const fn action_components(&self) -> usize {
        if !self.action_branches.is_empty() {
            self.action_branches.len()
        } else if self.continuous_dims != 0 {
            self.continuous_dims
        } else {
            1
        }
    }

    /// Padded width of the centralized critic observation rows, or zero for a local critic.
    #[must_use]
    pub const fn critic_obs_stride(&self) -> usize {
        if self.critic_obs_dim == 0 {
            return 0;
        }
        let width = self.critic_obs_dim.next_power_of_two();
        if width < ROW { ROW } else { width }
    }

    /// Validates `spec`'s dimensions, action count, metric specs, action names, slot tags, and role contiguity.
    pub fn from_spec(spec: &EnvSpec) -> Result<Self> {
        let num_envs = spec.num_envs;
        if num_envs == 0 {
            return Err(Error::Config("env num_envs must be >= 1".into()));
        }
        let obs_dim = spec.obs_dim;
        if obs_dim == 0 || obs_dim > MAX_OBS_DIM {
            return Err(Error::Config(format!(
                "obs has {obs_dim} values; 1..={MAX_OBS_DIM} supported"
            )));
        }
        let critic_obs_dim = spec.critic_obs_dim;
        if critic_obs_dim > MAX_OBS_DIM {
            return Err(Error::Config(format!(
                "critic observations have {critic_obs_dim} values; 0..={MAX_OBS_DIM} supported"
            )));
        }
        let n_actions = spec.n_actions;
        let continuous_dims = spec.continuous_dims;
        let action_branches = spec.action_branches;
        if !action_branches.is_empty()
            && (continuous_dims != 0 || n_actions != action_branches.logit_count())
        {
            return Err(Error::Config(
                "multi-discrete actions require a matching discrete logit count".into(),
            ));
        }
        if continuous_dims > 0 {
            if continuous_dims > crate::policy::MAX_CONTINUOUS_DIMS
                || n_actions != 0
                || spec.uses_action_mask
                || !spec.action_names.is_empty()
            {
                return Err(Error::Config(format!(
                    "continuous actions require 1..={} dimensions, no discrete actions, names, or masks",
                    crate::policy::MAX_CONTINUOUS_DIMS
                )));
            }
        } else if !(2..ROW).contains(&n_actions) {
            return Err(Error::Config(format!(
                "learner supports 2..={} discrete actions, got {n_actions}",
                ROW - 1
            )));
        }
        if spec.metric_specs.len() > MAX_METRICS {
            return Err(Error::Config(format!(
                "env declared {} metrics; at most {MAX_METRICS} supported",
                spec.metric_specs.len()
            )));
        }
        for (i, m) in spec.metric_specs.iter().enumerate() {
            if m.name.is_empty() {
                return Err(Error::Config(format!(
                    "env metric at index {i} has an empty name"
                )));
            }
            if let Some(w) = m.reward_weight
                && !w.is_finite()
            {
                return Err(Error::Config(format!(
                    "env metric '{}' has non-finite default reward weight {w}",
                    m.name
                )));
            }
            if spec.metric_specs[..i]
                .iter()
                .any(|prev| prev.name == m.name)
            {
                return Err(Error::Config(format!(
                    "duplicate env metric name '{}'",
                    m.name
                )));
            }
        }
        for (i, tag) in spec.slot_tags.iter().enumerate() {
            tag.validate(num_envs)?;
            if spec.slot_tags[..i].iter().any(|prev| prev.axis == tag.axis) {
                return Err(Error::Config(format!(
                    "duplicate SlotTag axis '{}'",
                    tag.axis
                )));
            }
        }
        if !spec.action_names.is_empty() && spec.action_names.len() != n_actions {
            return Err(Error::Config(format!(
                "env action_names has {} entries, expected 0 or {n_actions}",
                spec.action_names.len()
            )));
        }
        if !spec.roles.is_empty() {
            for (i, r) in spec.roles.iter().enumerate() {
                if r.name.is_empty() {
                    return Err(Error::Config(format!(
                        "role at index {i} has an empty name"
                    )));
                }
                if spec.roles[..i].iter().any(|prev| prev.name == r.name) {
                    return Err(Error::Config(format!("duplicate role name '{}'", r.name)));
                }
                if r.count == 0 {
                    return Err(Error::Config(format!(
                        "role '{}' must occupy a non-empty contiguous slot range (use SlotGrid or EnvSpec::role_ranges)",
                        r.name
                    )));
                }
            }
            let mut roles: Vec<_> = spec.roles.iter().collect();
            roles.sort_unstable_by_key(|r| r.offset);
            let mut covered = 0usize;
            for r in roles {
                let end = r.offset.checked_add(r.count).filter(|&e| e <= num_envs);
                covered = match end {
                    Some(end) if r.offset == covered => end,
                    _ => {
                        return Err(Error::Config(format!(
                            "role '{}' must start at slot {covered} and end within {num_envs} slots",
                            r.name
                        )));
                    }
                };
            }
            if covered != num_envs {
                return Err(Error::Config(format!(
                    "roles cover {covered} slots, expected num_envs ({num_envs})"
                )));
            }
        }
        let layout = Self {
            num_envs,
            obs_dim,
            obs_stride: obs_dim.next_power_of_two().max(ROW),
            critic_obs_dim,
            n_actions,
            action_branches,
            continuous_dims,
            uses_action_mask: spec.uses_action_mask,
            uses_final_observations: spec.uses_final_observations,
            metric_count: spec.metric_specs.len(),
            metric_stride: metric_stride(spec.metric_specs.len()),
        };
        let _ = RewardWeightTable::from_spec(spec, layout)?;
        Ok(layout)
    }

    /// Validates `env`'s [`EnvSpec`] and returns its padded device layout.
    pub fn from_env<E: super::Env + ?Sized>(env: &E) -> Result<Self> {
        Self::from_spec(&env.spec())
    }
}
