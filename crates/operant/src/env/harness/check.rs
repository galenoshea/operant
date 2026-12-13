//! Explicit host diagnostics for simulator development.

use std::num::NonZeroUsize;

use super::*;
use crate::rng::Xoshiro256PlusPlus;

impl<E: Env> EnvHarness<E> {
    /// Checks reset outputs and seeded legal actions, synchronizing only this diagnostic harness.
    ///
    /// `seed` controls actions. Construct the environment with its own explicit simulator seed.
    /// `verify` runs after each checked step (numbered from one) and can compare a CPU reference,
    /// verify reset semantics, or replay the actions through an independently seeded harness.
    /// Use enough steps to reach the environment's episode boundaries.
    pub fn check_seeded(
        &mut self,
        seed: u64,
        steps: NonZeroUsize,
        mut verify: impl FnMut(usize, &[f32], &StepSnapshot) -> Result<()>,
    ) -> Result<()> {
        let roles = self.env.spec().roles;
        let mut context = CheckContext {
            seed,
            step: 0,
            roles: &roles,
        };
        let layout = self.layout;
        let mut mask = self.mask()?;
        context.rows("obs", &self.obs()?, layout.obs_stride, layout.obs_dim)?;
        if let Some(obs) = &self.critic_obs {
            context.rows(
                "critic_obs",
                &tensor_to_host(obs, &self.stream)?,
                layout.critic_obs_stride(),
                layout.critic_obs_dim,
            )?;
        }
        context.mask(&mask, layout)?;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut actions = vec![0.0; layout.num_envs * layout.action_components()];
        for step in 1..=steps.get() {
            context.step = step;
            for (slot, row) in actions
                .chunks_exact_mut(layout.action_components())
                .enumerate()
            {
                if layout.continuous_dims != 0 {
                    for action in row {
                        *action = rng.uniform_f32(-1.0, 1.0);
                    }
                } else {
                    let mut offset = 0;
                    for (branch, action) in row.iter_mut().enumerate() {
                        let size = layout
                            .action_branches
                            .sizes()
                            .nth(branch)
                            .unwrap_or(layout.n_actions);
                        let legal: Vec<_> = (0..size)
                            .filter(|&choice| {
                                !layout.uses_action_mask
                                    || mask[slot * ROW + offset + choice] == 1.0
                            })
                            .collect();
                        *action = if legal.is_empty() {
                            0.0
                        } else {
                            legal[rng.next_u64() as usize % legal.len()] as f32
                        };
                        offset += size;
                    }
                }
            }
            let snapshot = self.step(&actions)?;
            context.snapshot(&snapshot)?;
            if let (Some(table), Some(metrics)) = (&self.reward_table, &snapshot.metrics) {
                for (slot, &actual) in snapshot.rewards.iter().enumerate() {
                    let weights = table
                        .row(slot)
                        .ok_or_else(|| context.error(slot, "reward_weights", 0, 0.0))?;
                    let expected: f32 = weights
                        .iter()
                        .zip(&metrics[slot * layout.metric_stride..])
                        .map(|(weight, metric)| weight * metric)
                        .sum();
                    if !expected.is_finite()
                        || (actual - expected).abs() > 1e-5 * (1.0 + expected.abs())
                    {
                        return Err(context.error(slot, "composed_reward", 0, actual));
                    }
                }
            }
            verify(step, &actions, &snapshot).map_err(|err| {
                Error::Config(format!(
                    "environment check seed={seed} step={step} reference: {err}"
                ))
            })?;
            mask = snapshot.mask;
        }
        Ok(())
    }
}

struct CheckContext<'a> {
    seed: u64,
    step: usize,
    roles: &'a [super::super::RoleRange],
}

impl CheckContext<'_> {
    fn error(&self, slot: usize, field: &str, column: usize, value: f32) -> Error {
        let role = self
            .roles
            .iter()
            .find(|role| (role.offset..role.offset + role.count).contains(&slot))
            .map_or("shared", |role| role.name.as_str());
        Error::Config(format!(
            "environment check seed={} step={} slot={slot} role={role} field={field}[{column}] value={value}",
            self.seed, self.step,
        ))
    }

    fn rows(&self, field: &str, values: &[f32], stride: usize, active: usize) -> Result<()> {
        for (slot, row) in values.chunks_exact(stride).enumerate() {
            for (column, &value) in row.iter().enumerate() {
                if !value.is_finite() || (column >= active && value != 0.0) {
                    return Err(self.error(slot, field, column, value));
                }
            }
        }
        Ok(())
    }

    fn mask(&self, mask: &[f32], layout: EnvLayout) -> Result<()> {
        if layout.uses_action_mask {
            for (slot, row) in mask.as_chunks::<ROW>().0.iter().enumerate() {
                for (column, &value) in row[..layout.n_actions].iter().enumerate() {
                    if value != 0.0 && value != 1.0 {
                        return Err(self.error(slot, "mask", column, value));
                    }
                }
            }
        }
        Ok(())
    }

    fn snapshot(&self, snapshot: &StepSnapshot) -> Result<()> {
        let layout = snapshot.layout;
        self.rows("obs", &snapshot.obs, layout.obs_stride, layout.obs_dim)?;
        if let Some(obs) = &snapshot.critic_obs {
            self.rows(
                "critic_obs",
                obs,
                layout.critic_obs_stride(),
                layout.critic_obs_dim,
            )?;
        }
        self.rows("reward", &snapshot.rewards, 1, 1)?;
        for (field, values) in [
            ("terminated", &snapshot.terminated),
            ("truncated", &snapshot.truncated),
        ] {
            for (slot, &value) in values.iter().enumerate() {
                if value != 0.0 && value != 1.0 {
                    return Err(self.error(slot, field, 0, value));
                }
            }
        }
        if let Some(metrics) = &snapshot.metrics {
            self.rows(
                "metrics",
                metrics,
                layout.metric_stride,
                layout.metric_count,
            )?;
        }
        if let Some(obs) = &snapshot.final_obs {
            let (stride, active) = if layout.critic_obs_dim == 0 {
                (layout.obs_stride, layout.obs_dim)
            } else {
                (layout.critic_obs_stride(), layout.critic_obs_dim)
            };
            for (slot, row) in obs.chunks_exact(stride).enumerate() {
                if snapshot.truncated[slot] == 1.0 && snapshot.terminated[slot] == 0.0 {
                    for (column, &value) in row.iter().enumerate() {
                        if !value.is_finite() || (column >= active && value != 0.0) {
                            return Err(self.error(slot, "final_obs", column, value));
                        }
                    }
                }
            }
        }
        self.mask(&snapshot.mask, layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_outputs_identify_seed_step_slot_role_field_and_value() {
        let layout = EnvLayout::from_spec(
            &super::super::super::EnvSpec::new(16, 3, 3)
                .masked()
                .critic_observations(3)
                .final_observations()
                .metrics(&[
                    super::super::super::MetricSpec::reward("score", 1.0),
                    super::super::super::MetricSpec::reward("cost", -1.0),
                    super::super::super::MetricSpec::reward("bonus", 0.0),
                ])
                .role_ranges([("DRIVER", 16)]),
        )
        .unwrap();
        let roles = vec![super::super::super::RoleRange {
            name: "DRIVER".into(),
            offset: 0,
            count: 16,
        }];
        let context = CheckContext {
            seed: 73,
            step: 9,
            roles: &roles,
        };
        let baseline = StepSnapshot {
            layout,
            obs: vec![0.0; 16 * layout.obs_stride],
            critic_obs: Some(vec![0.0; 16 * layout.critic_obs_stride()]),
            final_obs: Some(vec![0.0; 16 * layout.critic_obs_stride()]),
            rewards: vec![0.0; 16],
            terminated: vec![0.0; 16],
            truncated: vec![1.0; 16],
            mask: vec![1.0; 16 * ROW],
            metrics: Some(vec![0.0; 16 * layout.metric_stride]),
        };
        context.snapshot(&baseline).unwrap();
        for (field, value) in [
            ("obs", f32::NAN),
            ("padding", 1.0),
            ("reward", f32::INFINITY),
            ("terminated", 0.5),
            ("truncated", -1.0),
            ("mask", 0.2),
            ("critic_obs", f32::INFINITY),
            ("critic_padding", 1.0),
            ("final_obs", f32::NAN),
            ("final_padding", 1.0),
            ("metrics", f32::NEG_INFINITY),
            ("metric_padding", 1.0),
        ] {
            let mut broken = baseline.clone();
            match field {
                "obs" => broken.obs[0] = value,
                "padding" => broken.obs[3] = value,
                "reward" => broken.rewards[0] = value,
                "terminated" => broken.terminated[0] = value,
                "truncated" => broken.truncated[0] = value,
                "critic_obs" => broken.critic_obs.as_mut().unwrap()[0] = value,
                "critic_padding" => broken.critic_obs.as_mut().unwrap()[3] = value,
                "final_obs" => broken.final_obs.as_mut().unwrap()[0] = value,
                "final_padding" => broken.final_obs.as_mut().unwrap()[3] = value,
                "metrics" => broken.metrics.as_mut().unwrap()[0] = value,
                "metric_padding" => broken.metrics.as_mut().unwrap()[3] = value,
                _ => broken.mask[0] = value,
            }
            let error = context.snapshot(&broken).unwrap_err().to_string();
            for expected in [
                "seed=73",
                "step=9",
                "slot=0",
                "role=DRIVER",
                "field=",
                "value=",
            ] {
                assert!(error.contains(expected), "{error}");
            }
        }
        let mut allowed = baseline;
        allowed.mask.fill(0.0);
        allowed.terminated.fill(1.0);
        allowed.truncated.fill(1.0);
        context.snapshot(&allowed).unwrap();
    }
}
