//! Torque-controlled pendulum with a CPU reference and a batched CUDA environment.

use core::f32::consts::{PI, TAU};

use operant::rng::Xoshiro256PlusPlus;

/// Number of steps in a pendulum episode.
pub const PENDULUM_STEPS: u32 = 200;

/// Angle from upright and angular velocity.
#[derive(Clone, Copy, Debug)]
pub struct PendulumState {
    pub angle: f32,
    pub velocity: f32,
}

impl PendulumState {
    /// Draws an initial angle and angular velocity using the provided RNG.
    pub fn sample(rng: &mut Xoshiro256PlusPlus) -> Self {
        Self {
            angle: rng.uniform_f32(-PI, PI),
            velocity: rng.uniform_f32(-1.0, 1.0),
        }
    }

    /// Unit-circle angle encoding and normalized angular velocity.
    #[must_use]
    pub fn observation(self) -> [f32; 3] {
        [self.angle.cos(), self.angle.sin(), self.velocity * 0.125]
    }

    /// Integrates one step with normalized torque in `[-1, 1]` and returns the new state and reward.
    #[must_use]
    pub fn step(self, action: f32) -> (Self, f32) {
        let torque = 2.0 * action.clamp(-1.0, 1.0);
        let cost =
            self.angle * self.angle + 0.1 * self.velocity * self.velocity + 0.001 * torque * torque;
        let velocity =
            (self.velocity + 0.05 * (15.0 * self.angle.sin() + 3.0 * torque)).clamp(-8.0, 8.0);
        let angle = self.angle + 0.05 * velocity;
        let angle = if angle > PI {
            angle - TAU
        } else if angle < -PI {
            angle + TAU
        } else {
            angle
        };
        (Self { angle, velocity }, -0.1 * cost)
    }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::{PENDULUM_STEPS, PI, PendulumState, TAU};
    use core::f32::consts::FRAC_PI_2;
    use std::sync::Arc;

    use cutile::prelude::*;
    use operant::env::{Env, EnvSpec, ROW, Scope, StepIo, copy_tensor_2d};
    use operant::kernels::generics;
    use operant::rng::Xoshiro256PlusPlus;
    use operant::{CudaStream, Error, GpuTensor, Result, tensor_from_host};

    const BM: usize = 16;

    /// Batched pendulum with one normalized torque per slot.
    pub struct Pendulum {
        state: GpuTensor<f32>,
        initial_state: GpuTensor<f32>,
        initial_obs: GpuTensor<f32>,
        slots: usize,
    }

    impl Pendulum {
        /// Seeds the starting states for a batch with a non-zero multiple of 16 slots.
        pub fn new(stream: &Arc<CudaStream>, slots: usize, seed: u64) -> Result<Self> {
            if slots == 0 || !slots.is_multiple_of(BM) {
                return Err(Error::Config(format!(
                    "Pendulum needs a non-zero multiple of {BM} slots, got {slots}"
                )));
            }
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut state = Vec::with_capacity(slots * 4);
            let mut obs = vec![0.0; slots * ROW];
            for row in obs.as_chunks_mut::<ROW>().0 {
                let start = PendulumState::sample(&mut rng);
                state.extend_from_slice(&[start.angle, start.velocity, 0.0, start.angle]);
                row[..3].copy_from_slice(&start.observation());
            }
            Ok(Self {
                state: tensor_from_host(stream, &state, &[slots, 4])?,
                initial_state: tensor_from_host(stream, &state, &[slots, 4])?,
                initial_obs: tensor_from_host(stream, &obs, &[slots, ROW])?,
                slots,
            })
        }
    }

    impl Env for Pendulum {
        fn spec(&self) -> EnvSpec {
            EnvSpec::continuous(self.slots, 3, 1).final_observations()
        }

        fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
            copy_tensor_2d(stream, &mut self.state, &self.initial_state)?;
            copy_tensor_2d(stream, io.obs, &self.initial_obs)
        }

        fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
            let final_obs = io
                .final_obs
                .as_deref_mut()
                .ok_or_else(|| operant::Error::Config("Pendulum requires final_obs".into()))?;
            // SAFETY: slots are a multiple of BM, and Pendulum's validated layout gives one
            // action, reward, and flag per slot and 16 observation columns per slot.
            unsafe {
                scope.record(
                    kernels::step(
                        (&mut self.state).partition([BM, 4]),
                        &*io.obs,
                        final_obs.partition([BM, 16]),
                        io.rewards.partition([BM, 1]),
                        io.terminated.partition([BM, 1]),
                        io.truncated.partition([BM, 1]),
                        io.actions,
                        PENDULUM_STEPS as f32,
                        PI,
                        TAU,
                        FRAC_PI_2,
                    )
                    .generics(generics![BM]),
                )?;
            }
            Ok(())
        }
    }

    #[cutile::module]
    mod kernels {
        use cutile::core::*;

        #[cutile::entry(unchecked_accesses = true)]
        pub(super) unsafe fn step<const BM: i32>(
            state: &mut Tensor<f32, { [BM, 4] }>,
            obs: &Tensor<f32, { [-1, 16] }>,
            final_obs: &mut Tensor<f32, { [BM, 16] }>,
            reward: &mut Tensor<f32, { [BM, 1] }>,
            terminated: &mut Tensor<f32, { [BM, 1] }>,
            truncated: &mut Tensor<f32, { [BM, 1] }>,
            action: &Tensor<f32, { [-1, 1] }>,
            horizon: f32,
            pi: f32,
            tau: f32,
            quarter_turn: f32,
        ) {
            let pid: (i32, i32, i32) = get_tile_block_id();
            let c1 = shape![BM, 1];
            let row = scalar_to_tile(0i32);
            let old: Tile<f32, { [BM, 4] }> = load_tile_mut(state);
            let angle: Tile<f32, { [BM, 1] }> = extract(old, [row, row]);
            let velocity: Tile<f32, { [BM, 1] }> = extract(old, [row, scalar_to_tile(1i32)]);
            let time: Tile<f32, { [BM, 1] }> = extract(old, [row, scalar_to_tile(2i32)]);
            let start: Tile<f32, { [BM, 1] }> = extract(old, [row, scalar_to_tile(3i32)]);
            let u: Tile<f32, { [BM, 1] }> = action.partition(c1).load([pid.0, 0i32]);
            let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
            let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
            let two: Tile<f32, { [BM, 1] }> = constant(2.0f32, c1);
            let velocity_cost: Tile<f32, { [BM, 1] }> = constant(0.1f32, c1);
            let torque_cost: Tile<f32, { [BM, 1] }> = constant(0.001f32, c1);
            let dt: Tile<f32, { [BM, 1] }> = constant(0.05f32, c1);
            let gravity: Tile<f32, { [BM, 1] }> = constant(15.0f32, c1);
            let torque_scale: Tile<f32, { [BM, 1] }> = constant(3.0f32, c1);
            let velocity_cap: Tile<f32, { [BM, 1] }> = constant(8.0f32, c1);
            let torque = two * min_tile(max_tile(u, zero - one), one);
            let cost =
                angle * angle + velocity_cost * velocity * velocity + torque_cost * torque * torque;
            let next_velocity = min_tile(
                max_tile(
                    velocity + dt * (gravity * sin(angle) + torque_scale * torque),
                    zero - velocity_cap,
                ),
                velocity_cap,
            );
            let pi = pi.broadcast(c1);
            let tau = tau.broadcast(c1);
            let next_angle = angle + dt * next_velocity;
            let next_angle = select(
                gt_tile(next_angle, pi),
                next_angle - tau,
                select(lt_tile(next_angle, zero - pi), next_angle + tau, next_angle),
            );
            let time = time + one;
            let done = ge_tile(time, horizon.broadcast(c1));
            // Rotate the seeded initial angle each episode to vary starts without extra RNG state.
            let new_start = start + quarter_turn.broadcast(c1);
            let new_start = select(gt_tile(new_start, pi), new_start - tau, new_start);
            let out_angle = select(done, new_start, next_angle);
            let out_velocity = select(done, zero, next_velocity);
            let physics: Tile<f32, { [BM, 2] }> = cat(out_angle, out_velocity, 1i32);
            let counters: Tile<f32, { [BM, 2] }> = cat(
                select(done, zero, time),
                select(done, new_start, start),
                1i32,
            );
            let new_state: Tile<f32, { [BM, 4] }> = cat(physics, counters, 1i32);
            state.store(new_state);
            reward.store((zero - velocity_cost) * cost);
            terminated.store(zero);
            let cutoff = select(done, one, zero);
            truncated.store(cutoff);
            let cutoff_rows: Tile<f32, { [BM] }> = cutoff.reshape(shape![BM]);
            let active: Tile<f32, { [] }> = reduce_max(cutoff_rows, 0i32);
            let active: f32 = tile_to_scalar(active);
            if active > 0.0f32 {
                let xy: Tile<f32, { [BM, 2] }> = cat(cos(next_angle), sin(next_angle), 1i32);
                let norm: Tile<f32, { [BM, 1] }> = constant(0.125f32, c1);
                let vz: Tile<f32, { [BM, 2] }> = cat(next_velocity * norm, zero, 1i32);
                let values: Tile<f32, { [BM, 4] }> = cat(xy, vz, 1i32);
                let z4: Tile<f32, { [BM, 4] }> = constant(0.0f32, shape![BM, 4]);
                let z8: Tile<f32, { [BM, 8] }> = constant(0.0f32, shape![BM, 8]);
                let values8: Tile<f32, { [BM, 8] }> = cat(values, z4, 1i32);
                let padded: Tile<f32, { [BM, 16] }> = cat(values8, z8, 1i32);
                final_obs.store(padded);
            }

            let xy: Tile<f32, { [BM, 2] }> = cat(cos(out_angle), sin(out_angle), 1i32);
            let velocity_norm: Tile<f32, { [BM, 1] }> = constant(0.125f32, c1);
            let vo: Tile<f32, { [BM, 2] }> = cat(velocity_norm * out_velocity, zero, 1i32);
            let values: Tile<f32, { [BM, 4] }> = cat(xy, vo, 1i32);
            // SAFETY: each block owns its observation rows. Columns 4..16 stay zero from reset.
            let mut output = unsafe { obs.partition_full_mut(shape![BM, 4]) };
            output.store(values, [pid.0, 0i32]);
        }
    }
}

#[cfg(feature = "cuda")]
pub use gpu::Pendulum;
