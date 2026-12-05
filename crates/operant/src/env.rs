//! GPU-resident environment contract ([`Env`]) and the reference [`CartPole`].
//!
//! The trainer owns the step I/O tensors ([`StepIo`]) and records, per rollout step, its policy kernel followed
//! by [`Env::record_step`] into one CUDA graph. Envs own their simulation state as device tensors.

use std::sync::Arc;

use crate::rng::Xoshiro256PlusPlus;
use crate::{CudaStream, Error, GpuTensor, Result, tensor_from_host};
use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use cutile::prelude::*;

pub use crate::lander::{
    LUNAR_LANDER_ACTIONS, LUNAR_LANDER_MAX_STEPS, LUNAR_LANDER_OBS_DIM, LUNAR_LANDER_PAD_HALF_W,
    LanderAction, LanderOutcome, LunarLander, LunarLanderState, lunar_lander_step,
    lunar_lander_terrain_y,
};

/// Alignment width for padded observation tiles and decoder/action-mask rows (`16`).
pub const ROW: usize = 16;

/// Trainer-owned per-step I/O for all `N` env slots.
#[derive(Debug)]
pub struct StepIo<'a> {
    /// `[N, obs_stride]` observations (`obs_stride = obs_dim.next_multiple_of(ROW)`);
    /// columns past `obs_dim` must stay `0`.
    pub obs: &'a mut GpuTensor<f32>,
    /// `[N, 1]` sampled action indices (as `f32`), written by the policy before each step.
    pub actions: &'a GpuTensor<f32>,
    /// `[N, 1]` reward of the step just taken.
    pub rewards: &'a mut GpuTensor<f32>,
    /// `[N, 1]` `1.0` if the slot reached a true terminal state this step (then auto-reset).
    pub terminated: &'a mut GpuTensor<f32>,
    /// `[N, 1]` `1.0` if the slot hit a time limit this step (then auto-reset).
    pub truncated: &'a mut GpuTensor<f32>,
    /// `[N, ROW]` `1.0` = legal action; preset to all-ones, so envs without masks can ignore it.
    pub mask: &'a mut GpuTensor<f32>,
}

impl StepIo<'_> {
    /// Validates contiguous tensor shapes for `slots` environments with padded observation width `obs_stride`.
    pub fn validate(
        &self,
        slots: usize,
        obs_stride: usize,
    ) -> core::result::Result<(), DeviceError> {
        let obs_shape = [slots as i32, obs_stride as i32];
        let mask_shape = [slots as i32, ROW as i32];
        let scalar = [slots as i32, 1];
        for (name, tensor, shape) in [
            ("obs", &*self.obs, obs_shape),
            ("actions", self.actions, scalar),
            ("rewards", &*self.rewards, scalar),
            ("terminated", &*self.terminated, scalar),
            ("truncated", &*self.truncated, scalar),
            ("mask", &*self.mask, mask_shape),
        ] {
            if tensor.shape() != shape || tensor.strides() != [shape[1], 1] {
                return Err(DeviceError::Launch(format!(
                    "environment {name} must be contiguous with shape {shape:?}, got shape {:?} and strides {:?}",
                    tensor.shape(),
                    tensor.strides()
                )));
            }
        }
        Ok(())
    }
}

/// Batched GPU-native environment.
///
/// [`Self::record_step`] is recorded into a CUDA graph and replayed every rollout step: it must only enqueue
/// kernels on `scope` (no host synchronization, no allocation). Finished slots auto-reset in place and write the new
/// episode's first observation.
pub trait Env {
    /// Observation values per slot (`1..=128`; padded on device to a multiple of [`ROW`]).
    fn obs_dim(&self) -> usize;
    /// Discrete actions per slot (`2..=15`: the decoder row also holds the value at column `n_actions`).
    fn n_actions(&self) -> usize;
    /// Number of parallel slots.
    fn num_envs(&self) -> usize;
    /// Whether `record_step` / `reset` writes dynamic legal-action masks to `io.mask`.
    /// Defaults to `false` (all `0..n_actions` always legal), letting the trainer skip recording
    /// per-step masks on unmasked environments.
    fn uses_action_mask(&self) -> bool {
        false
    }
    /// Writes every slot's initial observation (and mask, if used) into `io`. Called once, before any graph capture.
    /// Write into the given tensors; never replace them, and don't drop device tensors here: cuda-core frees them
    /// on a background thread with `cuMemFreeAsync`, which invalidates a graph capture it races with.
    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()>;
    /// Records one step for all slots: read `io.actions`, write the other `io` tensors.
    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError>;
}

/// Slots per CartPole kernel block.
const CBM: usize = 16;
/// Compact CartPole internal state width (`[N, 8]`: `0..4` physics, `4` tick, `5` sample counter).
const STATE_COLS: usize = 8;

#[cutile::module]
#[allow(
    clippy::all,
    missing_debug_implementations,
    unreachable_pub,
    unused_parens
)]
pub mod cartpole_kernels {
    use cutile::core::*;

    /// PufferLib 5.0 CartPole step for `BM` slots (its own formula, not the textbook one), 200-step limit,
    /// `U(-0.04, 0.04)` hashed resets. `state` columns: `0..4` physics, `4` tick, `5` sample counter.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn cartpole_step<const BM: i32>(
        state_io: &mut Tensor<f32, { [BM, 8] }>,
        obs_o: &mut Tensor<f32, { [BM, 16] }>,
        rew_o: &mut Tensor<f32, { [BM, 1] }>,
        term_o: &mut Tensor<f32, { [BM, 1] }>,
        trunc_o: &mut Tensor<f32, { [BM, 1] }>,
        act: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let a: Tile<f32, { [BM, 1] }> = act.partition(c1).load([pid.0, 0i32]);
        let state: Tile<f32, { [BM, 8] }> = load_tile_mut(state_io);
        let row = scalar_to_tile(0i32);
        let x: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(0i32)]);
        let xd: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(1i32)]);
        let th: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(2i32)]);
        let thd: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(3i32)]);
        let tick: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(4i32)]);
        let gtick: Tile<f32, { [BM, 1] }> = extract(state, [row, scalar_to_tile(5i32)]);

        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half1: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let c12: Tile<f32, { [BM, 1] }> = constant(1.2f32, c1);
        let c11: Tile<f32, { [BM, 1] }> = constant(1.1f32, c1);
        let c98: Tile<f32, { [BM, 1] }> = constant(9.8f32, c1);
        let c05: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let c43: Tile<f32, { [BM, 1] }> = constant(1.333_333_4f32, c1);
        let c24: Tile<f32, { [BM, 1] }> = constant(2.4f32, c1);
        let cth: Tile<f32, { [BM, 1] }> = constant(0.209_439_52f32, c1);
        let c200: Tile<f32, { [BM, 1] }> = constant(200.0f32, c1);
        let pos10: Tile<f32, { [BM, 1] }> = constant(10.0f32, c1);
        let neg10: Tile<f32, { [BM, 1] }> = constant(-10.0f32, c1);
        let c004: Tile<f32, { [BM, 1] }> = constant(0.04f32, c1);
        let rscale: Tile<f32, { [BM, 1] }> = constant(0.000_000_009_536_743f32, c1);
        let k1: Tile<i32, { [BM, 1] }> = constant(1_103_515_245i32, c1);
        let k2: Tile<i32, { [BM, 1] }> = constant(1_013_904_223i32, c1);
        let k3: Tile<i32, { [BM, 1] }> = constant(1_664_525i32, c1);
        let s15: Tile<i32, { [BM, 1] }> = constant(15i32, c1);
        let s8: Tile<i32, { [BM, 1] }> = constant(8i32, c1);
        let mask23: Tile<i32, { [BM, 1] }> = constant(8_388_607i32, c1);

        // Same hash stream as the policy's sampler (slot id x sample counter), so resets are reproducible.
        let base_id: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let env_i: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let gt_i: Tile<i32, { [BM, 1] }> = convert_tile(gtick);
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (gt_i * k2);
        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);

        let force: Tile<f32, { [BM, 1] }> = select(gt_tile(a, half1), pos10, neg10);
        let sinth: Tile<f32, { [BM, 1] }> = sin(th);
        let costh: Tile<f32, { [BM, 1] }> = cos(th);
        let tmp: Tile<f32, { [BM, 1] }> = (force + c12 * thd * thd * sinth) / c11;
        let thacc: Tile<f32, { [BM, 1] }> =
            (c98 * sinth - costh * tmp) / (c05 * (c43 - costh * costh));
        let xacc: Tile<f32, { [BM, 1] }> = tmp - c12 * thacc * costh / c11;
        let tau: Tile<f32, { [BM, 1] }> = constant(0.02f32, c1);
        let nx: Tile<f32, { [BM, 1] }> = x + tau * xd;
        let nxd: Tile<f32, { [BM, 1] }> = xd + tau * xacc;
        let nth: Tile<f32, { [BM, 1] }> = th + tau * thd;
        let nthd: Tile<f32, { [BM, 1] }> = thd + tau * thacc;
        let ntick: Tile<f32, { [BM, 1] }> = tick + one;
        let out_x: Tile<f32, { [BM, 1] }> = select(gt_tile(absf(nx), c24), one, zero);
        let out_th: Tile<f32, { [BM, 1] }> = select(gt_tile(absf(nth), cth), one, zero);
        let tf: Tile<f32, { [BM, 1] }> = select(ge_tile(ntick, c200), one, zero);
        let term_f: Tile<f32, { [BM, 1] }> = max_tile(out_x, out_th);
        let done_f: Tile<f32, { [BM, 1] }> = max_tile(term_f, tf);
        let is_done: Tile<bool, { [BM, 1] }> = gt_tile(done_f, zero);

        let g1: Tile<i32, { [BM, 1] }> = ((hh * k1) ^ k2) * k3;
        let g2: Tile<i32, { [BM, 1] }> = ((g1 * k2) ^ k1) * k3;
        let g3: Tile<i32, { [BM, 1] }> = ((g2 * k1) ^ k3) * k2;
        let g4: Tile<i32, { [BM, 1] }> = ((g3 * k2) ^ k3) * k1;
        let rx: Tile<f32, { [BM, 1] }> = convert_tile((g1 >> s8) & mask23);
        let rxd: Tile<f32, { [BM, 1] }> = convert_tile((g2 >> s8) & mask23);
        let rth: Tile<f32, { [BM, 1] }> = convert_tile((g3 >> s8) & mask23);
        let rthd: Tile<f32, { [BM, 1] }> = convert_tile((g4 >> s8) & mask23);
        let ox: Tile<f32, { [BM, 1] }> = select(is_done, rx * rscale - c004, nx);
        let oxd: Tile<f32, { [BM, 1] }> = select(is_done, rxd * rscale - c004, nxd);
        let oth: Tile<f32, { [BM, 1] }> = select(is_done, rth * rscale - c004, nth);
        let othd: Tile<f32, { [BM, 1] }> = select(is_done, rthd * rscale - c004, nthd);
        let otick: Tile<f32, { [BM, 1] }> = select(is_done, zero, ntick);

        let o01: Tile<f32, { [BM, 2] }> = cat(ox, oxd, 1i32);
        let o23: Tile<f32, { [BM, 2] }> = cat(oth, othd, 1i32);
        let o03: Tile<f32, { [BM, 4] }> = cat(o01, o23, 1i32);
        let z4: Tile<f32, { [BM, 4] }> = constant(0.0f32, shape![BM, 4]);
        let z8: Tile<f32, { [BM, 8] }> = constant(0.0f32, shape![BM, 8]);
        let o07: Tile<f32, { [BM, 8] }> = cat(o03, z4, 1i32);
        let o015: Tile<f32, { [BM, 16] }> = cat(o07, z8, 1i32);
        obs_o.store(o015);
        let e45: Tile<f32, { [BM, 2] }> = cat(otick, gtick + one, 1i32);
        let z2: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape![BM, 2]);
        let e47: Tile<f32, { [BM, 4] }> = cat(e45, z2, 1i32);
        let e07: Tile<f32, { [BM, 8] }> = cat(o03, e47, 1i32);
        state_io.store(e07);
        let rew_n: Tile<f32, { [BM, 1] }> = select(is_done, zero, one);
        rew_o.store(rew_n);
        term_o.store(term_f);
        let trunc_n: Tile<f32, { [BM, 1] }> = tf * (one - term_f);
        trunc_o.store(trunc_n);
    }
}

/// PufferLib 5.0 CartPole on the GPU: `obs = [x, x_dot, theta, theta_dot]`, `Discrete(2)`, reward `1` per step that
/// doesn't end the episode, termination at `|x| > 2.4` or `|theta| > 12 deg`, truncation at 200 steps.
#[derive(Debug)]
pub struct CartPole {
    state: GpuTensor<f32>,
    init_obs: GpuTensor<f32>,
    n: usize,
}

impl CartPole {
    fn validate_slots(num_envs: usize) -> Result<()> {
        if num_envs == 0 || !num_envs.is_multiple_of(CBM) || num_envs > i32::MAX as usize / ROW {
            return Err(Error::Config(format!(
                "CartPole needs a positive multiple of {CBM} slots within CUDA tensor limits, got {num_envs}"
            )));
        }
        Ok(())
    }

    /// `num_envs` slots (multiple of 16) starting from `U(-0.04, 0.04)` states drawn from `seed`.
    pub fn new(stream: &Arc<CudaStream>, num_envs: usize, seed: u64) -> Result<Self> {
        Self::validate_slots(num_envs)?;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut state = vec![0.0_f32; num_envs * ROW];
        for row in state.as_chunks_mut::<ROW>().0 {
            for v in &mut row[..4] {
                *v = rng.uniform_f32(-0.04, 0.04);
            }
        }
        Self::from_state(stream, &state)
    }

    /// Slots from explicit `[N, 16]` rows: cols `0..4` physics, `4` episode tick, `5` sample counter, rest `0`.
    pub fn from_state(stream: &Arc<CudaStream>, state: &[f32]) -> Result<Self> {
        let num_envs = state.len() / ROW;
        if !state.len().is_multiple_of(ROW) {
            return Err(Error::Config(format!(
                "CartPole needs [N, {ROW}] rows with N a positive multiple of {CBM}, got {} values",
                state.len()
            )));
        }
        Self::validate_slots(num_envs)?;
        let mut compact = vec![0.0_f32; num_envs * STATE_COLS];
        let mut init = vec![0.0_f32; state.len()];
        for ((c, o), s) in compact
            .as_chunks_mut::<STATE_COLS>()
            .0
            .iter_mut()
            .zip(init.as_chunks_mut::<ROW>().0.iter_mut())
            .zip(state.as_chunks::<ROW>().0)
        {
            c.copy_from_slice(&s[..STATE_COLS]);
            o[..4].copy_from_slice(&s[..4]);
        }
        Ok(Self {
            state: tensor_from_host(stream, &compact, &[num_envs, STATE_COLS])?,
            init_obs: tensor_from_host(stream, &init, &[num_envs, ROW])?,
            n: num_envs,
        })
    }
}

impl Env for CartPole {
    fn obs_dim(&self) -> usize {
        4
    }

    fn n_actions(&self) -> usize {
        2
    }

    fn num_envs(&self) -> usize {
        self.n
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        io.validate(self.n, ROW).map_err(crate::map_cuda_err)?;
        // Initial obs = initial physics state (cols 0..4), zero padding, written into the trainer's tensor.
        // SAFETY: `num_envs` is a multiple of `CBM`, and both `io.obs` and `init_obs` have shape `[num_envs, ROW]`.
        let op = unsafe {
            crate::kernels::copy_row((&mut *io.obs).partition([CBM, ROW]), &self.init_obs)
        };
        op.generics(vec!["f32".into(), CBM.to_string(), ROW.to_string()])
            .sync_on(stream)
            .map_err(crate::map_cuda_err)?;
        Ok(())
    }

    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        io.validate(self.n, ROW)?;
        // SAFETY: `CartPole::from_state` enforces `num_envs % CBM == 0`, and `StepIo`
        // tensors have matching leading dimension `num_envs` and padded width `ROW = 16`.
        let op = unsafe {
            cartpole_kernels::cartpole_step(
                (&mut self.state).partition([CBM, STATE_COLS]),
                (&mut *io.obs).partition([CBM, ROW]),
                (&mut *io.rewards).partition([CBM, 1]),
                (&mut *io.terminated).partition([CBM, 1]),
                (&mut *io.truncated).partition([CBM, 1]),
                io.actions,
            )
        };
        scope.record(op.generics(vec![CBM.to_string()]))?;
        Ok(())
    }
}
