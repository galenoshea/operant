//! Two agents choose switches from private cues and receive one shared payoff.

/// Returns the local cue for a seat and the payoff for this world.
///
/// Worlds cycle through every combination of the two cues and the two payoffs.
#[must_use]
pub fn switch_world(world: usize) -> ([f32; 2], f32) {
    let cue = |seat: usize| {
        if world & (1usize << seat) == 0 {
            -1.0
        } else {
            1.0
        }
    };
    let payoff = if world & 4 == 0 { 0.5 } else { 1.5 };
    ([cue(0), cue(1)], payoff)
}

/// Evaluates greedy actors and their value predictions over all eight worlds.
///
/// Returns the fraction of worlds solved and the mean squared value error against the
/// reward earned by the resulting joint action.
#[must_use]
pub fn evaluate_switches(mut weights: operant::policy::PolicyWeights) -> (f32, f32) {
    use operant::policy::HostPolicy;

    let mut critic = weights.critic.take().map(|w| HostPolicy::new(*w));
    let mut actor = HostPolicy::new(weights);
    let mut solved = 0;
    let mut squared_error = 0.0;
    for world in 0..8 {
        let (cues, payoff) = switch_world(world);
        let mut correct = true;
        let mut values = [0.0; 2];
        let mut logits = [0.0; 2];
        for seat in 0..2 {
            let local = [cues[seat], 1.0];
            let local_value = actor.forward_into(&local, &mut logits, true);
            let action = u32::from(logits[1].total_cmp(&logits[0]).is_ge());
            correct &= action == u32::from(cues[seat] > 0.0);
            values[seat] = match &mut critic {
                Some(critic) => {
                    critic.forward_into(&[cues[seat], cues[1 - seat], payoff, 1.0], &mut [], true)
                }
                None => local_value,
            };
        }
        solved += u32::from(correct);
        let outcome = if correct { payoff } else { 0.0 };
        squared_error += values
            .into_iter()
            .map(|v| (v - outcome).powi(2))
            .sum::<f32>();
    }
    (solved as f32 / 8.0, squared_error / 16.0)
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::switch_world;
    use std::sync::Arc;

    use cutile::prelude::*;
    use operant::env::{Env, EnvSpec, ROW, Scope, SlotGrid, StepIo, copy_tensor_2d};
    use operant::kernels::generics;
    use operant::{CudaStream, Error, GpuTensor, Result, tensor_from_host};

    const BM: usize = 16;

    /// Batched one-step cooperative game with two seats per world.
    ///
    /// Each seat observes its own cue. Both agents earn the same payoff when their
    /// choices match their cues, and zero otherwise. The centralized critic also
    /// sees the other seat's cue and the world's payoff.
    pub struct CooperativeSwitches {
        grid: SlotGrid,
        obs: GpuTensor<f32>,
        critic_obs: Option<GpuTensor<f32>>,
        worlds: GpuTensor<f32>,
    }

    impl CooperativeSwitches {
        /// Creates a deterministic batch containing all combinations of cues and payoffs.
        pub fn new(stream: &Arc<CudaStream>, worlds: usize, centralized: bool) -> Result<Self> {
            if worlds == 0 || !worlds.is_multiple_of(BM) || worlds > i32::MAX as usize / (2 * ROW) {
                return Err(Error::Config(format!(
                    "CooperativeSwitches requires a nonzero multiple of {BM} worlds within tensor limits"
                )));
            }
            let grid = SlotGrid::new(worlds, 2);
            let slots = grid.num_envs();
            let mut local = vec![0.0; slots * ROW];
            let mut global = centralized.then(|| vec![0.0; slots * ROW]);
            let mut payoff_data = Vec::with_capacity(worlds * 4);
            for world in 0..worlds {
                let (cues, payoff) = switch_world(world);
                payoff_data.extend([cues[0], cues[1], payoff, 0.0]);
                for seat in 0..2 {
                    let row = grid.slot(world, seat) * ROW;
                    local[row..row + 2].copy_from_slice(&[cues[seat], 1.0]);
                    if let Some(global) = &mut global {
                        global[row..row + 4].copy_from_slice(&[
                            cues[seat],
                            cues[1 - seat],
                            payoff,
                            1.0,
                        ]);
                    }
                }
            }
            Ok(Self {
                grid,
                obs: tensor_from_host(stream, &local, &[slots, ROW])?,
                critic_obs: global
                    .as_ref()
                    .map(|rows| tensor_from_host(stream, rows, &[slots, ROW]))
                    .transpose()?,
                worlds: tensor_from_host(stream, &payoff_data, &[worlds, 4])?,
            })
        }
    }

    impl Env for CooperativeSwitches {
        fn spec(&self) -> EnvSpec {
            EnvSpec::new(self.grid.num_envs(), 2, 2)
                .uniform_roles(self.grid, ["LEFT", "RIGHT"])
                .critic_observations(if self.critic_obs.is_some() { 4 } else { 0 })
        }

        fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
            copy_tensor_2d(stream, io.obs, &self.obs)?;
            if let (Some(src), Some(dst)) = (&self.critic_obs, io.critic_obs.as_deref_mut()) {
                copy_tensor_2d(stream, dst, src)?;
            }
            Ok(())
        }

        fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
            // SAFETY: each block owns BM worlds and the corresponding BM slots in both role
            // ranges. World count and all slot tensors have the validated contiguous layout.
            unsafe {
                scope.record(
                    kernels::step(
                        &self.worlds,
                        io.actions,
                        &*io.rewards,
                        &*io.terminated,
                        &*io.truncated,
                        (self.grid.instances / BM) as i32,
                    )
                    .generics(generics![BM])
                    .grid(((self.grid.instances / BM) as u32, 1, 1)),
                )
            }?;
            // Each new episode starts from the same cues and payoff for that slot.
            Ok(())
        }
    }

    #[cutile::module]
    mod kernels {
        use cutile::core::*;

        #[cutile::entry(unchecked_accesses = true)]
        pub(super) unsafe fn step<const BM: i32>(
            data: &Tensor<f32, { [-1, 4] }>,
            actions: &Tensor<f32, { [-1, 1] }>,
            rewards: &Tensor<f32, { [-1, 1] }>,
            terminated: &Tensor<f32, { [-1, 1] }>,
            truncated: &Tensor<f32, { [-1, 1] }>,
            right_offset: i32,
        ) {
            let pid: (i32, i32, i32) = get_tile_block_id();
            let c1 = shape![BM, 1];
            let z = scalar_to_tile(0i32);
            let data: Tile<f32, { [BM, 4] }> = data.partition(shape![BM, 4]).load([pid.0, 0i32]);
            let left: Tile<f32, { [BM, 1] }> = extract(data, [z, z]);
            let right: Tile<f32, { [BM, 1] }> = extract(data, [z, scalar_to_tile(1i32)]);
            let payoff: Tile<f32, { [BM, 1] }> = extract(data, [z, scalar_to_tile(2i32)]);
            let left_slot = pid.0;
            let right_slot = pid.0 + right_offset;
            let a0: Tile<f32, { [BM, 1] }> = actions.partition(c1).load([left_slot, 0i32]);
            let a1: Tile<f32, { [BM, 1] }> = actions.partition(c1).load([right_slot, 0i32]);
            let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
            let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
            let target0 = select(gt_tile(left, zero), one, zero);
            let target1 = select(gt_tile(right, zero), one, zero);
            let left_reward = select(eq_tile(a0, target0), payoff, zero);
            let joint_reward = select(eq_tile(a1, target1), left_reward, zero);
            // SAFETY: each world block is unique, and right_offset separates the two
            // contiguous role ranges. The six stores write only this block's two slot ranges.
            unsafe {
                let mut reward = rewards.partition_full_mut(c1);
                let mut term = terminated.partition_full_mut(c1);
                let mut trunc = truncated.partition_full_mut(c1);
                reward.store(joint_reward, [left_slot, 0i32]);
                reward.store(joint_reward, [right_slot, 0i32]);
                term.store(one, [left_slot, 0i32]);
                term.store(one, [right_slot, 0i32]);
                trunc.store(zero, [left_slot, 0i32]);
                trunc.store(zero, [right_slot, 0i32]);
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use gpu::CooperativeSwitches;
