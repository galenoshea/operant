//! Complete custom GPU environment quickstart:
//! cuTile kernel (via `operant::cutile`) → `MetricSpec::reward_mean` → `EnvHarness` → `Session::train` → CPU `HostPolicy`.
//!
//! Run with: `cargo run --release -p operant-envs --example quickstart -- [--no-tui]`

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use operant::cutile;
use operant::prelude::*;
use operant_monitor::Session;

const BM: usize = 16;
const EP_STEPS: usize = 32;

#[cutile::module]
mod glider_kernels {
    use super::cutile;
    use cutile::core::*;

    /// 1D glider (`state = [pos, vel, tick, 0]`, actions `0=LEFT, 1=COAST, 2=RIGHT`).
    /// Writes only active `[BM, 2]` observations into pre-zeroed `obs_out` and emits `[|pos|, |vel|]`
    /// into `met_out`; Operant combines them into `rewards` via `MetricSpec::reward_mean`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn step_glider<const BM: i32>(
        state_io: &mut Tensor<f32, { [BM, 4] }>,
        obs_out: &Tensor<f32, { [-1, 16] }>,
        final_obs: &Tensor<f32, { [-1, 16] }>,
        term_out: &mut Tensor<f32, { [BM, 1] }>,
        trunc_out: &mut Tensor<f32, { [BM, 1] }>,
        met_out: &mut Tensor<f32, { [BM, 2] }>,
        act: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let (c1, row) = (shape![BM, 1], scalar_to_tile(0i32));
        let st: Tile<f32, { [BM, 4] }> = load_tile_mut(state_io);
        let pos: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(0i32)]);
        let vel: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(1i32)]);
        let tick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(2i32)]);
        let a: Tile<f32, { [BM, 1] }> = act.partition(c1).load([pid.0, 0i32]);

        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let damp: Tile<f32, { [BM, 1] }> = constant(0.85f32, c1);
        let accel: Tile<f32, { [BM, 1] }> = constant(0.25f32, c1);
        let dt: Tile<f32, { [BM, 1] }> = constant(0.20f32, c1);
        let max_t: Tile<f32, { [BM, 1] }> = constant(32.0f32, c1);
        let vel1: Tile<f32, { [BM, 1] }> = vel * damp + (a - one) * accel;
        let pos1: Tile<f32, { [BM, 1] }> = pos + vel1 * dt;
        let tick1: Tile<f32, { [BM, 1] }> = tick + one;
        let done: Tile<bool, { [BM, 1] }> = ge_tile(tick1, max_t);

        let lane: Tile<i32, { [BM] }> = iota(shape![BM]);
        let one_bm: Tile<i32, { [BM] }> = constant(1i32, shape![BM]);
        let one_i1: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let odd: Tile<bool, { [BM, 1] }> = eq_tile((lane & one_bm).reshape(c1), one_i1);
        let pos_p: Tile<f32, { [BM, 1] }> = constant(0.8f32, c1);
        let pos_n: Tile<f32, { [BM, 1] }> = constant(-0.8f32, c1);
        let reset_pos: Tile<f32, { [BM, 1] }> = select(odd, pos_p, pos_n);
        let o_pos: Tile<f32, { [BM, 1] }> = select(done, reset_pos, pos1);
        let o_vel: Tile<f32, { [BM, 1] }> = select(done, zero, vel1);
        let o_tick: Tile<f32, { [BM, 1] }> = select(done, zero, tick1);

        let st01: Tile<f32, { [BM, 2] }> = cat(o_pos, o_vel, 1i32);
        let st23: Tile<f32, { [BM, 2] }> = cat(o_tick, zero, 1i32);
        let st03: Tile<f32, { [BM, 4] }> = cat(st01, st23, 1i32);
        let met: Tile<f32, { [BM, 2] }> = cat(absf(pos1), absf(vel1), 1i32);
        state_io.store(st03);
        term_out.store(zero);
        trunc_out.store(select(done, one, zero));
        met_out.store(met);

        // SAFETY: `pid.0` is unique per block and columns `2..16` stay zero from allocation.
        let mut op = unsafe { obs_out.partition_full_mut(shape![BM, 2]) };
        op.store(st01, [pid.0, 0i32]);
        // SAFETY: the same block owns these final observation rows and writes only active columns.
        let mut final_rows = unsafe { final_obs.partition_full_mut(shape![BM, 2]) };
        let successor: Tile<f32, { [BM, 2] }> = cat(pos1, vel1, 1i32);
        final_rows.store(successor, [pid.0, 0i32]);
    }
}

struct GliderEnv {
    n: usize,
    state: GpuTensor<f32>,
    init_state: GpuTensor<f32>,
    init_obs: GpuTensor<f32>,
}

impl GliderEnv {
    fn new(stream: &Arc<CudaStream>, n: usize) -> Result<Self> {
        let (mut st, mut obs) = (vec![0.0_f32; n * 4], vec![0.0_f32; n * ROW]);
        for i in 0..n {
            let p = if i % 2 == 1 { 0.8 } else { -0.8 };
            st[i * 4] = p;
            obs[i * ROW] = p;
        }
        Ok(Self {
            n,
            state: tensor_from_host(stream, &st, &[n, 4])?,
            init_state: tensor_from_host(stream, &st, &[n, 4])?,
            init_obs: tensor_from_host(stream, &obs, &[n, ROW])?,
        })
    }
}

impl Env for GliderEnv {
    fn spec(&self) -> EnvSpec {
        // Tune reward shaping right here (no GPU kernel edits needed):
        EnvSpec::new(self.n, 2, 3)
            .final_observations()
            .actions(["LEFT", "COAST", "RIGHT"])
            .metrics(&[
                MetricSpec::reward_mean("abs_pos", -1.0),
                MetricSpec::reward_mean("abs_vel", -0.15),
            ])
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        copy_tensor_2d(stream, &mut self.state, &self.init_state)?;
        copy_tensor_2d(stream, io.obs, &self.init_obs)
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        let met = io
            .metrics
            .as_deref_mut()
            .ok_or_else(|| Error::Config("GliderEnv requires io.metrics".into()))?;
        let final_obs = io
            .final_obs
            .as_deref()
            .ok_or_else(|| Error::Config("GliderEnv requires io.final_obs".into()))?;
        // SAFETY: `self.n % BM == 0` and all `StepIo` tensors are validated contiguous shapes.
        unsafe {
            scope.record(
                glider_kernels::step_glider(
                    (&mut self.state).partition([BM, 4]),
                    &*io.obs,
                    final_obs,
                    io.terminated.partition([BM, 1]),
                    io.truncated.partition([BM, 1]),
                    met.partition([BM, 2]),
                    io.actions,
                )
                .generics(generics![BM]),
            )?;
        }
        Ok(())
    }
}

fn eval_cpu(policy: &mut HostPolicy, start_pos: f32) -> f32 {
    let (mut pos, mut vel) = (start_pos, 0.0_f32);
    for step in 0..EP_STEPS {
        let act = policy.act_greedy(&[pos, vel], step == 0);
        vel = vel * 0.85 + (act as f32 - 1.0) * 0.25;
        pos += vel * 0.20;
    }
    pos.abs()
}

fn main() -> Result<()> {
    let use_tui = !std::env::args().any(|a| a == "--no-tui");
    let save_path = Path::new("checkpoints/glider.policy");

    // 1. Check all slots against independent CPU dynamics, including two episode resets.
    {
        let stream = CudaContext::new(0)?.new_stream()?;
        let mut harness = EnvHarness::new(stream.clone(), GliderEnv::new(&stream, 32)?)?;
        let mut states: Vec<_> = (0..32)
            .map(|slot| (if slot % 2 == 1 { 0.8_f32 } else { -0.8 }, 0.0_f32))
            .collect();
        harness.check_seeded(73, const { NonZeroUsize::new(EP_STEPS * 2).unwrap() }, |step, actions, snapshot| {
            for (slot, ((pos, vel), action)) in states.iter_mut().zip(actions).enumerate() {
                *vel = *vel * 0.85 + (*action - 1.0) * 0.25;
                *pos += *vel * 0.20;
                let reward = -pos.abs() - 0.15 * vel.abs();
                let done = step.is_multiple_of(EP_STEPS);
                let error = |field: &str| Error::Config(format!(
                    "slot={slot} role=shared field={field} CPU/GPU mismatch (tolerance 0.00002)"
                ));
                if (snapshot.rewards[slot] - reward).abs() > 2e-5
                    || snapshot.truncated[slot] != f32::from(done)
                    || snapshot.terminated[slot] != 0.0 {
                    return Err(error("reward_or_boundary"));
                }
                if done {
                    let final_obs = snapshot.final_obs.as_ref().ok_or_else(|| error("final_obs"))?;
                    if (final_obs[slot * ROW] - *pos).abs() > 2e-5
                        || (final_obs[slot * ROW + 1] - *vel).abs() > 2e-5 {
                        return Err(error("final_obs"));
                    }
                    *pos = if slot % 2 == 1 { 0.8 } else { -0.8 };
                    *vel = 0.0;
                }
                if snapshot.obs_row(slot).iter().zip([*pos, *vel])
                    .any(|(actual, expected)| (actual - expected).abs() > 2e-5) {
                    return Err(error("obs"));
                }
            }
            Ok(())
        })?;
    }
    if std::env::args().any(|arg| arg == "--check-env") {
        println!("Glider environment checks passed.");
        return Ok(());
    }

    // 2. Train with `Session::train` (`Mlp::default()`); swap models via `.policy(MinGru::with_hidden(64))`.
    let cfg = PpoConfig {
        agents: 2048,
        horizon: EP_STEPS,
        total_timesteps: (2048 * EP_STEPS * 140) as u64,
        lr: 0.02,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);

    let out = Session::new("Operant · Quickstart · Glider")
        .tui(use_tui)
        .checkpoint(save_path)
        .train(cfg, |ctx| GliderEnv::new(&ctx.stream, ctx.num_envs))?;
    if use_tui {
        println!("{}", out.summary_line);
    }

    // 3. Run the saved checkpoint on CPU with zero allocations (`HostPolicy`).
    let mut policy = HostPolicy::new(PolicyWeights::load(save_path)?);
    let (err_pos, err_neg) = (eval_cpu(&mut policy, 0.8), eval_cpu(&mut policy, -0.8));
    let solved = err_pos < 0.10 && err_neg < 0.10;
    println!(
        "HostPolicy eval: +0.80 -> |pos|={err_pos:.3}, -0.80 -> |pos|={err_neg:.3} ({})",
        if solved {
            "reached target"
        } else {
            "not converged"
        }
    );
    assert!(solved, "Glider quickstart should converge to |pos| < 0.10");
    Ok(())
}
