//! 2D Lunar Lander environment with exact CPU physics parity ([`lunar_lander_step`]) and GPU `Env` (`LunarLander`, `cuda` feature).
//!
//! - **Observations (`obs_dim = 8`):** `[x, y, vx, vy, theta, omega, leg_l, leg_r]`
//! - **Actions (`n_actions = 4`):** `0` = coast (noop), `1` = left thruster (rotates clockwise),
//!   `2` = main bottom thruster, `3` = right thruster (rotates counter-clockwise).
//! - **Goal:** Pilot the lander onto the flat crater pad (`x ∈ [-0.20, +0.20]`, `y = 0.0`) upright and gently
//!   with both legs touching (`+10.0` safe landing bonus, `-10.0` crash penalty, `0.1×` Gymnasium shaping scale;
//!   multiply episode return by `10` for the classic `200+` score scale).

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cutile::prelude::*;

#[cfg(feature = "cuda")]
use operant::env::{Env, EnvSpec, ROW, Scope, StepIo, copy_tensor_2d};
#[cfg(feature = "cuda")]
use operant::kernels::generics;
use operant::rng::Xoshiro256PlusPlus;
#[cfg(feature = "cuda")]
use operant::{CudaStream, Error, GpuTensor, Result, tensor_from_host};

/// Number of observation features per Lunar Lander slot.
pub const LUNAR_LANDER_OBS_DIM: usize = 8;
/// Number of discrete actions (`noop`, `left`, `main`, `right`).
pub const LUNAR_LANDER_ACTIONS: usize = 4;
/// Maximum steps per episode at 50 Hz (`8.0` seconds).
pub const LUNAR_LANDER_MAX_STEPS: u32 = 400;
/// Half-width of the flat landing pad centered at `x = 0.0`.
pub const LUNAR_LANDER_PAD_HALF_W: f32 = 0.20;

#[cfg(feature = "cuda")]
const LBM: usize = 16;
#[cfg(feature = "cuda")]
const STATE_COLS: usize = 16;

const DT: f32 = 0.02;
const GRAVITY: f32 = -0.80;
const MAIN_ACCEL: f32 = 2.00;
const SIDE_ACCEL: f32 = 0.22;
const SIDE_TORQUE: f32 = 3.20;
const ANG_DAMP: f32 = 0.96;
const LEG_DX: f32 = 0.045;
const LEG_DY: f32 = 0.055;
const LEG_TOL: f32 = 0.010;
const HULL_Y: f32 = 0.025;

/// Action variants for Lunar Lander (`lunar_lander_step` and GPU `LunarLander`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LanderAction {
    /// No engines firing.
    Noop = 0,
    /// Left RCS thruster fires (pushes slightly right, rotates clockwise).
    Left = 1,
    /// Main bottom thruster fires along rocket up-axis.
    Main = 2,
    /// Right RCS thruster fires (pushes slightly left, rotates counter-clockwise).
    Right = 3,
}

impl LanderAction {
    /// Converts a discrete action index (`0..4`) into a [`LanderAction`].
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Left,
            2 => Self::Main,
            3 => Self::Right,
            _ => Self::Noop,
        }
    }
}

/// Outcome of one [`lunar_lander_step`] transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanderOutcome {
    /// Still flying or settling.
    Flying,
    /// Soft upright touchdown with both legs on the landing pad (`+100`).
    Landed,
    /// Hard impact, hull strike, off-pad contact, or out of bounds (`-100`).
    Crashed,
    /// Reached [`LUNAR_LANDER_MAX_STEPS`] without landing or crashing.
    TimedOut,
}

/// CPU-side Lunar Lander state (mirrors one slot of the GPU kernel state).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LunarLanderState {
    /// Horizontal position (`0.0` = center of pad, bounds `[-1.05, 1.05]`).
    pub x: f32,
    /// Vertical altitude (`0.0` = pad surface, spawns around `1.22`).
    pub y: f32,
    /// Horizontal velocity.
    pub vx: f32,
    /// Vertical velocity.
    pub vy: f32,
    /// Angle in radians (`0.0` = upright, `+` = counter-clockwise / tilted left).
    pub theta: f32,
    /// Angular velocity in rad/s.
    pub omega: f32,
    /// Previous potential-based shaping value.
    pub prev_shaping: f32,
    /// Elapsed steps in the current episode.
    pub tick: u32,
    /// Whether the left landing strut is touching terrain.
    pub leg_l: bool,
    /// Whether the right landing strut is touching terrain.
    pub leg_r: bool,
}

/// Smooth lunar terrain elevation at horizontal coordinate `x`.
/// Flat (`0.0`) across the landing pad `|x| <= 0.20`, with procedural hills outside the flags.
#[must_use]
pub fn lunar_lander_terrain_y(x: f32) -> f32 {
    let d = (x.abs() - LUNAR_LANDER_PAD_HALF_W).max(0.0);
    let h = d * (0.28 + 0.14 * (8.0 * x).sin() + 0.08 * (15.0 * x).cos());
    h.max(0.0)
}

#[inline]
fn foot_contacts(x: f32, y: f32, theta: f32) -> (bool, bool) {
    let c = theta.cos();
    let s = theta.sin();
    let lx = x - LEG_DX * c + LEG_DY * s;
    let ly = y - LEG_DX * s - LEG_DY * c;
    let rx = x + LEG_DX * c + LEG_DY * s;
    let ry = y + LEG_DX * s - LEG_DY * c;
    (
        ly <= lunar_lander_terrain_y(lx) + LEG_TOL,
        ry <= lunar_lander_terrain_y(rx) + LEG_TOL,
    )
}

#[inline]
fn shaping_val(x: f32, y: f32, vx: f32, vy: f32, theta: f32, leg_l: bool, leg_r: bool) -> f32 {
    let dist = (x * x + y * y).sqrt();
    let speed = (vx * vx + vy * vy).sqrt();
    -10.0 * dist - 10.0 * speed - 10.0 * theta.abs()
        + if leg_l { 1.0 } else { 0.0 }
        + if leg_r { 1.0 } else { 0.0 }
}

impl LunarLanderState {
    /// Samples a randomized initial drop state using `rng` (matches GPU initializations).
    #[must_use]
    pub fn sample(rng: &mut Xoshiro256PlusPlus) -> Self {
        let x = rng.uniform_f32(-0.35, 0.35);
        let y = rng.uniform_f32(1.12, 1.28);
        let vx = rng.uniform_f32(-0.18, 0.18);
        let vy = rng.uniform_f32(-0.12, 0.02);
        let theta = rng.uniform_f32(-0.22, 0.22);
        let omega = rng.uniform_f32(-0.15, 0.15);
        let (leg_l, leg_r) = foot_contacts(x, y, theta);
        let prev_shaping = shaping_val(x, y, vx, vy, theta, leg_l, leg_r);
        Self {
            x,
            y,
            vx,
            vy,
            theta,
            omega,
            prev_shaping,
            tick: 0,
            leg_l,
            leg_r,
        }
    }

    /// Returns the 8-element observation vector matching the GPU `LunarLander` environment.
    #[must_use]
    pub const fn obs(&self) -> [f32; LUNAR_LANDER_OBS_DIM] {
        [
            self.x,
            self.y,
            self.vx,
            self.vy,
            self.theta,
            self.omega,
            if self.leg_l { 1.0 } else { 0.0 },
            if self.leg_r { 1.0 } else { 0.0 },
        ]
    }
}

/// Single CPU step of the Lunar Lander physics (exact mirror of `lander_kernels::lunar_lander_step`).
/// Returns `(next_state, reward, outcome)`. Does **not** auto-reset on terminal so viewers can inspect the outcome.
#[must_use]
pub fn lunar_lander_step(
    st: LunarLanderState,
    action: LanderAction,
) -> (LunarLanderState, f32, LanderOutcome) {
    let c = st.theta.cos();
    let s = st.theta.sin();

    let (ax, ay, alpha, fuel_cost) = match action {
        LanderAction::Noop => (0.0_f32, GRAVITY, 0.0_f32, 0.0_f32),
        LanderAction::Left => (
            SIDE_ACCEL * c,
            GRAVITY + SIDE_ACCEL * s,
            -SIDE_TORQUE,
            0.003_f32,
        ),
        LanderAction::Main => (-MAIN_ACCEL * s, GRAVITY + MAIN_ACCEL * c, 0.0_f32, 0.03_f32),
        LanderAction::Right => (
            -SIDE_ACCEL * c,
            GRAVITY - SIDE_ACCEL * s,
            SIDE_TORQUE,
            0.003_f32,
        ),
    };

    let mut vx = st.vx + DT * ax;
    let mut vy = st.vy + DT * ay;
    let x = st.x + DT * vx;
    let mut y = st.y + DT * vy;
    let mut omega = (st.omega + DT * alpha) * ANG_DAMP;
    let mut theta = st.theta + DT * omega;

    let (leg_l, leg_r) = foot_contacts(x, y, theta);
    let any_leg = leg_l || leg_r;
    let both_legs = leg_l && leg_r;
    let on_pad = x.abs() <= LUNAR_LANDER_PAD_HALF_W;
    let near_pad = x.abs() <= LUNAR_LANDER_PAD_HALF_W + 0.02;
    let hull_hit = y <= lunar_lander_terrain_y(x) + HULL_Y;
    let out_of_bounds = x.abs() > 1.05 || y > 1.65;

    let soft_contact =
        any_leg && near_pad && vy.abs() < 0.36 && vx.abs() < 0.32 && theta.abs() < 0.40;
    let landed = both_legs
        && on_pad
        && !hull_hit
        && vy.abs() < 0.30
        && vx.abs() < 0.28
        && theta.abs() < 0.25
        && omega.abs() < 0.80;
    let crashed = out_of_bounds || hull_hit || (any_leg && !soft_contact && !landed);

    // Gentle single-leg ground reaction on pad so slightly tilted soft touchdowns settle onto both legs.
    if soft_contact && !landed && !crashed {
        if y < LEG_DY {
            y = LEG_DY;
        }
        if vy < 0.0 {
            vy = 0.0;
        }
        vx *= 0.65;
        omega = omega * 0.55 - theta * 1.8 * DT;
        theta *= 0.90;
    }

    let (leg_l_n, leg_r_n) = foot_contacts(x, y, theta);
    let shaping = shaping_val(x, y, vx, vy, theta, leg_l_n, leg_r_n);
    let mut reward = (shaping - st.prev_shaping) - fuel_cost;
    if landed {
        reward += 10.0;
    } else if crashed {
        reward -= 10.0;
    }

    let tick = st.tick + 1;
    let outcome = if landed {
        LanderOutcome::Landed
    } else if crashed {
        LanderOutcome::Crashed
    } else if tick >= LUNAR_LANDER_MAX_STEPS {
        LanderOutcome::TimedOut
    } else {
        LanderOutcome::Flying
    };

    (
        LunarLanderState {
            x,
            y,
            vx,
            vy,
            theta,
            omega,
            prev_shaping: shaping,
            tick,
            leg_l: leg_l_n,
            leg_r: leg_r_n,
        },
        reward,
        outcome,
    )
}

#[cfg(feature = "cuda")]
#[cutile::module]
#[allow(
    clippy::all,
    missing_debug_implementations,
    unreachable_pub,
    unused_parens
)]
pub mod lander_kernels {
    use cutile::core::*;

    /// GPU-parallel Lunar Lander step (`BM` slots per CTA).
    /// `state_io` (`[BM, 16]`): `0:x, 1:y, 2:vx, 3:vy, 4:theta, 5:omega, 6:prev_shaping, 7:tick, 8:gtick`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn lunar_lander_step_kernel<const BM: i32>(
        state_io: &mut Tensor<f32, { [BM, 16] }>,
        obs_o: &mut Tensor<f32, { [BM, 16] }>,
        final_o: &mut Tensor<f32, { [BM, 16] }>,
        rew_o: &mut Tensor<f32, { [BM, 1] }>,
        term_o: &mut Tensor<f32, { [BM, 1] }>,
        trunc_o: &mut Tensor<f32, { [BM, 1] }>,
        act: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let row = scalar_to_tile(0i32);
        let a: Tile<f32, { [BM, 1] }> = act.partition(c1).load([pid.0, 0i32]);
        let st: Tile<f32, { [BM, 16] }> = load_tile_mut(state_io);

        let x0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(0i32)]);
        let y0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(1i32)]);
        let vx0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(2i32)]);
        let vy0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(3i32)]);
        let th0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(4i32)]);
        let om0: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(5i32)]);
        let prev_sh: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(6i32)]);
        let tick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(7i32)]);
        let gtick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(8i32)]);

        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let c15: Tile<f32, { [BM, 1] }> = constant(1.5f32, c1);
        let c25: Tile<f32, { [BM, 1] }> = constant(2.5f32, c1);
        let dt: Tile<f32, { [BM, 1] }> = constant(0.02f32, c1);
        let grav: Tile<f32, { [BM, 1] }> = constant(-0.80f32, c1);
        let main_a: Tile<f32, { [BM, 1] }> = constant(2.00f32, c1);
        let side_a: Tile<f32, { [BM, 1] }> = constant(0.22f32, c1);
        let side_tq: Tile<f32, { [BM, 1] }> = constant(3.20f32, c1);
        let ang_damp: Tile<f32, { [BM, 1] }> = constant(0.96f32, c1);
        let leg_dx: Tile<f32, { [BM, 1] }> = constant(0.045f32, c1);
        let leg_dy: Tile<f32, { [BM, 1] }> = constant(0.055f32, c1);
        let leg_tol: Tile<f32, { [BM, 1] }> = constant(0.010f32, c1);
        let hull_y: Tile<f32, { [BM, 1] }> = constant(0.025f32, c1);
        let pad_hw: Tile<f32, { [BM, 1] }> = constant(0.20f32, c1);
        let near_hw: Tile<f32, { [BM, 1] }> = constant(0.22f32, c1);
        let c028: Tile<f32, { [BM, 1] }> = constant(0.28f32, c1);
        let c014: Tile<f32, { [BM, 1] }> = constant(0.14f32, c1);
        let c008: Tile<f32, { [BM, 1] }> = constant(0.08f32, c1);
        let c8: Tile<f32, { [BM, 1] }> = constant(8.0f32, c1);
        let c15_f: Tile<f32, { [BM, 1] }> = constant(15.0f32, c1);
        let c10: Tile<f32, { [BM, 1] }> = constant(10.0f32, c1);
        let fuel_m: Tile<f32, { [BM, 1] }> = constant(0.03f32, c1);
        let fuel_s: Tile<f32, { [BM, 1] }> = constant(0.003f32, c1);
        let max_steps: Tile<f32, { [BM, 1] }> = constant(400.0f32, c1);
        let oob_x_lim: Tile<f32, { [BM, 1] }> = constant(1.05f32, c1);
        let oob_y_lim: Tile<f32, { [BM, 1] }> = constant(1.65f32, c1);
        let vy_s_lim: Tile<f32, { [BM, 1] }> = constant(0.36f32, c1);
        let vx_s_lim: Tile<f32, { [BM, 1] }> = constant(0.32f32, c1);
        let th_s_lim: Tile<f32, { [BM, 1] }> = constant(0.40f32, c1);
        let vy_l_lim: Tile<f32, { [BM, 1] }> = constant(0.30f32, c1);
        let vx_l_lim: Tile<f32, { [BM, 1] }> = constant(0.28f32, c1);
        let th_l_lim: Tile<f32, { [BM, 1] }> = constant(0.25f32, c1);
        let om_l_lim: Tile<f32, { [BM, 1] }> = constant(0.80f32, c1);
        let c065: Tile<f32, { [BM, 1] }> = constant(0.65f32, c1);
        let c055: Tile<f32, { [BM, 1] }> = constant(0.55f32, c1);
        let c0036: Tile<f32, { [BM, 1] }> = constant(0.036f32, c1);
        let c090: Tile<f32, { [BM, 1] }> = constant(0.90f32, c1);
        let rx_sp: Tile<f32, { [BM, 1] }> = constant(0.70f32, c1);
        let rx_lo: Tile<f32, { [BM, 1] }> = constant(0.35f32, c1);
        let ry_sp: Tile<f32, { [BM, 1] }> = constant(0.16f32, c1);
        let ry_lo: Tile<f32, { [BM, 1] }> = constant(1.12f32, c1);
        let rvx_sp: Tile<f32, { [BM, 1] }> = constant(0.36f32, c1);
        let rvx_lo: Tile<f32, { [BM, 1] }> = constant(0.18f32, c1);
        let rvy_sp: Tile<f32, { [BM, 1] }> = constant(0.14f32, c1);
        let rvy_lo: Tile<f32, { [BM, 1] }> = constant(0.12f32, c1);
        let rth_sp: Tile<f32, { [BM, 1] }> = constant(0.44f32, c1);
        let rth_lo: Tile<f32, { [BM, 1] }> = constant(0.22f32, c1);
        let rom_sp: Tile<f32, { [BM, 1] }> = constant(0.30f32, c1);
        let rom_lo: Tile<f32, { [BM, 1] }> = constant(0.15f32, c1);

        // Action decode: 0 = noop, 1 = left, 2 = main, 3 = right.
        let is_gt0: Tile<bool, { [BM, 1] }> = gt_tile(a, half);
        let is_le1: Tile<bool, { [BM, 1] }> = lt_tile(a, c15);
        let is_le2: Tile<bool, { [BM, 1] }> = lt_tile(a, c25);
        let le1_f: Tile<f32, { [BM, 1] }> = select(is_le1, one, zero);
        let le2_f: Tile<f32, { [BM, 1] }> = select(is_le2, one, zero);
        let act_l_f: Tile<f32, { [BM, 1] }> = select(is_gt0, le1_f, zero);
        let act_m_f: Tile<f32, { [BM, 1] }> = select(is_le1, zero, le2_f);
        let act_r_f: Tile<f32, { [BM, 1] }> = select(is_le2, zero, one);

        let ct0: Tile<f32, { [BM, 1] }> = cos(th0);
        let st0: Tile<f32, { [BM, 1] }> = sin(th0);

        let ax: Tile<f32, { [BM, 1] }> =
            (act_l_f - act_r_f) * side_a * ct0 - act_m_f * main_a * st0;
        let ay: Tile<f32, { [BM, 1] }> =
            grav + (act_l_f - act_r_f) * side_a * st0 + act_m_f * main_a * ct0;
        let alpha: Tile<f32, { [BM, 1] }> = (act_r_f - act_l_f) * side_tq;
        let fuel_cost: Tile<f32, { [BM, 1] }> = act_m_f * fuel_m + (act_l_f + act_r_f) * fuel_s;

        let mut vx: Tile<f32, { [BM, 1] }> = vx0 + dt * ax;
        let mut vy: Tile<f32, { [BM, 1] }> = vy0 + dt * ay;
        let x: Tile<f32, { [BM, 1] }> = x0 + dt * vx;
        let mut y: Tile<f32, { [BM, 1] }> = y0 + dt * vy;
        let mut om: Tile<f32, { [BM, 1] }> = (om0 + dt * alpha) * ang_damp;
        let mut th: Tile<f32, { [BM, 1] }> = th0 + dt * om;

        // Foot positions & terrain height evaluation.
        let ct: Tile<f32, { [BM, 1] }> = cos(th);
        let sn: Tile<f32, { [BM, 1] }> = sin(th);
        let lx: Tile<f32, { [BM, 1] }> = x - leg_dx * ct + leg_dy * sn;
        let ly: Tile<f32, { [BM, 1] }> = y - leg_dx * sn - leg_dy * ct;
        let rx: Tile<f32, { [BM, 1] }> = x + leg_dx * ct + leg_dy * sn;
        let ry: Tile<f32, { [BM, 1] }> = y + leg_dx * sn - leg_dy * ct;

        let dl: Tile<f32, { [BM, 1] }> = max_tile(absf(lx) - pad_hw, zero);
        let tl: Tile<f32, { [BM, 1] }> = max_tile(
            dl * (c028 + c014 * sin(c8 * lx) + c008 * cos(c15_f * lx)),
            zero,
        );
        let dr: Tile<f32, { [BM, 1] }> = max_tile(absf(rx) - pad_hw, zero);
        let tr_h: Tile<f32, { [BM, 1] }> = max_tile(
            dr * (c028 + c014 * sin(c8 * rx) + c008 * cos(c15_f * rx)),
            zero,
        );
        let dc: Tile<f32, { [BM, 1] }> = max_tile(absf(x) - pad_hw, zero);
        let tc: Tile<f32, { [BM, 1] }> = max_tile(
            dc * (c028 + c014 * sin(c8 * x) + c008 * cos(c15_f * x)),
            zero,
        );

        let ll_f: Tile<f32, { [BM, 1] }> = select(le_tile(ly, tl + leg_tol), one, zero);
        let lr_f: Tile<f32, { [BM, 1] }> = select(le_tile(ry, tr_h + leg_tol), one, zero);
        let any_leg_f: Tile<f32, { [BM, 1] }> = max_tile(ll_f, lr_f);
        let both_legs_f: Tile<f32, { [BM, 1] }> = ll_f * lr_f;
        let on_pad_f: Tile<f32, { [BM, 1] }> = select(le_tile(absf(x), pad_hw), one, zero);
        let near_pad_f: Tile<f32, { [BM, 1] }> = select(le_tile(absf(x), near_hw), one, zero);
        let hull_f: Tile<f32, { [BM, 1] }> = select(le_tile(y, tc + hull_y), one, zero);
        let oob_x_f: Tile<f32, { [BM, 1] }> = select(gt_tile(absf(x), oob_x_lim), one, zero);
        let oob_y_f: Tile<f32, { [BM, 1] }> = select(gt_tile(y, oob_y_lim), one, zero);
        let oob_f: Tile<f32, { [BM, 1] }> = max_tile(oob_x_f, oob_y_f);

        let vy_soft: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(vy), vy_s_lim), one, zero);
        let vx_soft: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(vx), vx_s_lim), one, zero);
        let th_soft: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(th), th_s_lim), one, zero);
        let soft_f: Tile<f32, { [BM, 1] }> = any_leg_f * near_pad_f * vy_soft * vx_soft * th_soft;

        let vy_land: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(vy), vy_l_lim), one, zero);
        let vx_land: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(vx), vx_l_lim), one, zero);
        let th_land: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(th), th_l_lim), one, zero);
        let om_land: Tile<f32, { [BM, 1] }> = select(lt_tile(absf(om), om_l_lim), one, zero);
        let landed_f: Tile<f32, { [BM, 1] }> =
            both_legs_f * on_pad_f * (one - hull_f) * vy_land * vx_land * th_land * om_land;

        let hard_leg_f: Tile<f32, { [BM, 1] }> = any_leg_f * (one - soft_f) * (one - landed_f);
        let crashed_f: Tile<f32, { [BM, 1] }> = max_tile(max_tile(oob_f, hull_f), hard_leg_f);

        // Soft single-leg ground reaction.
        let do_soft: Tile<bool, { [BM, 1] }> =
            gt_tile(soft_f * (one - landed_f) * (one - crashed_f), half);
        y = select(do_soft, max_tile(y, leg_dy), y);
        vy = select(do_soft, max_tile(vy, zero), vy);
        vx = select(do_soft, vx * c065, vx);
        om = select(do_soft, om * c055 - th * c0036, om);
        th = select(do_soft, th * c090, th);

        // Recompute foot contacts & shaping after soft clamp.
        let ct2: Tile<f32, { [BM, 1] }> = cos(th);
        let sn2: Tile<f32, { [BM, 1] }> = sin(th);
        let lx2: Tile<f32, { [BM, 1] }> = x - leg_dx * ct2 + leg_dy * sn2;
        let ly2: Tile<f32, { [BM, 1] }> = y - leg_dx * sn2 - leg_dy * ct2;
        let rx2: Tile<f32, { [BM, 1] }> = x + leg_dx * ct2 + leg_dy * sn2;
        let ry2: Tile<f32, { [BM, 1] }> = y + leg_dx * sn2 - leg_dy * ct2;
        let dl2: Tile<f32, { [BM, 1] }> = max_tile(absf(lx2) - pad_hw, zero);
        let tl2: Tile<f32, { [BM, 1] }> = max_tile(
            dl2 * (c028 + c014 * sin(c8 * lx2) + c008 * cos(c15_f * lx2)),
            zero,
        );
        let dr2: Tile<f32, { [BM, 1] }> = max_tile(absf(rx2) - pad_hw, zero);
        let tr2: Tile<f32, { [BM, 1] }> = max_tile(
            dr2 * (c028 + c014 * sin(c8 * rx2) + c008 * cos(c15_f * rx2)),
            zero,
        );
        let ll2: Tile<f32, { [BM, 1] }> = select(le_tile(ly2, tl2 + leg_tol), one, zero);
        let lr2: Tile<f32, { [BM, 1] }> = select(le_tile(ry2, tr2 + leg_tol), one, zero);

        let dist: Tile<f32, { [BM, 1] }> =
            sqrt(x * x + y * y, rounding::NegativeInf, ftz::Disabled);
        let spd: Tile<f32, { [BM, 1] }> =
            sqrt(vx * vx + vy * vy, rounding::NegativeInf, ftz::Disabled);
        let sh: Tile<f32, { [BM, 1] }> = zero - c10 * dist - c10 * spd - c10 * absf(th) + ll2 + lr2;
        let rew: Tile<f32, { [BM, 1] }> =
            (sh - prev_sh) - fuel_cost + c10 * landed_f - c10 * crashed_f;

        let ntick: Tile<f32, { [BM, 1] }> = tick + one;
        let term_f: Tile<f32, { [BM, 1] }> = max_tile(landed_f, crashed_f);
        let trunc_raw: Tile<f32, { [BM, 1] }> = select(ge_tile(ntick, max_steps), one, zero);
        let trunc_f: Tile<f32, { [BM, 1] }> = trunc_raw * (one - term_f);
        let done: Tile<bool, { [BM, 1] }> = gt_tile(max_tile(term_f, trunc_f), half);

        // Reproducible hashed reset for finished slots (matches LunarLanderState::sample ranges).
        let base_id: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let env_i: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let gt_i: Tile<i32, { [BM, 1] }> = convert_tile(gtick);
        let k1: Tile<i32, { [BM, 1] }> = constant(1_103_515_245i32, c1);
        let k2: Tile<i32, { [BM, 1] }> = constant(1_013_904_223i32, c1);
        let k3: Tile<i32, { [BM, 1] }> = constant(1_664_525i32, c1);
        let s15: Tile<i32, { [BM, 1] }> = constant(15i32, c1);
        let s8: Tile<i32, { [BM, 1] }> = constant(8i32, c1);
        let mask23: Tile<i32, { [BM, 1] }> = constant(8_388_607i32, c1);
        let u_sc: Tile<f32, { [BM, 1] }> = constant(1.192_092_9e-7f32, c1);

        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (gt_i * k2);
        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u0_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let rx_n: Tile<f32, { [BM, 1] }> = u0_f * u_sc * rx_sp - rx_lo;

        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u1_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let ry_n: Tile<f32, { [BM, 1] }> = u1_f * u_sc * ry_sp + ry_lo;

        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u2_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let rvx_n: Tile<f32, { [BM, 1] }> = u2_f * u_sc * rvx_sp - rvx_lo;

        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u3_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let rvy_n: Tile<f32, { [BM, 1] }> = u3_f * u_sc * rvy_sp - rvy_lo;

        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u4_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let rth_n: Tile<f32, { [BM, 1] }> = u4_f * u_sc * rth_sp - rth_lo;

        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let u5_f: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let rom_n: Tile<f32, { [BM, 1] }> = u5_f * u_sc * rom_sp - rom_lo;

        let rdist: Tile<f32, { [BM, 1] }> = sqrt(
            rx_n * rx_n + ry_n * ry_n,
            rounding::NegativeInf,
            ftz::Disabled,
        );
        let rspd: Tile<f32, { [BM, 1] }> = sqrt(
            rvx_n * rvx_n + rvy_n * rvy_n,
            rounding::NegativeInf,
            ftz::Disabled,
        );
        let rsh: Tile<f32, { [BM, 1] }> = zero - c10 * rdist - c10 * rspd - c10 * absf(rth_n);

        let ox: Tile<f32, { [BM, 1] }> = select(done, rx_n, x);
        let oy: Tile<f32, { [BM, 1] }> = select(done, ry_n, y);
        let ovx: Tile<f32, { [BM, 1] }> = select(done, rvx_n, vx);
        let ovy: Tile<f32, { [BM, 1] }> = select(done, rvy_n, vy);
        let oth: Tile<f32, { [BM, 1] }> = select(done, rth_n, th);
        let oom: Tile<f32, { [BM, 1] }> = select(done, rom_n, om);
        let osh: Tile<f32, { [BM, 1] }> = select(done, rsh, sh);
        let otick: Tile<f32, { [BM, 1] }> = select(done, zero, ntick);
        let ogtick: Tile<f32, { [BM, 1] }> = gtick + one;
        let oll: Tile<f32, { [BM, 1] }> = select(done, zero, ll2);
        let olr: Tile<f32, { [BM, 1] }> = select(done, zero, lr2);

        // Store updated state [BM, 16].
        let s01: Tile<f32, { [BM, 2] }> = cat(ox, oy, 1i32);
        let s23: Tile<f32, { [BM, 2] }> = cat(ovx, ovy, 1i32);
        let s03: Tile<f32, { [BM, 4] }> = cat(s01, s23, 1i32);
        let s45: Tile<f32, { [BM, 2] }> = cat(oth, oom, 1i32);
        let s67: Tile<f32, { [BM, 2] }> = cat(osh, otick, 1i32);
        let s47: Tile<f32, { [BM, 4] }> = cat(s45, s67, 1i32);
        let s07: Tile<f32, { [BM, 8] }> = cat(s03, s47, 1i32);
        let s89: Tile<f32, { [BM, 2] }> = cat(ogtick, zero, 1i32);
        let z2: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape![BM, 2]);
        let z4: Tile<f32, { [BM, 4] }> = constant(0.0f32, shape![BM, 4]);
        let s811: Tile<f32, { [BM, 4] }> = cat(s89, z2, 1i32);
        let s815: Tile<f32, { [BM, 8] }> = cat(s811, z4, 1i32);
        let s_out: Tile<f32, { [BM, 16] }> = cat(s07, s815, 1i32);
        state_io.store(s_out);

        // Store padded observation [BM, 16]: cols 0..8 = [x, y, vx, vy, theta, omega, leg_l, leg_r], cols 8..16 = 0.
        let o67: Tile<f32, { [BM, 2] }> = cat(oll, olr, 1i32);
        let o47: Tile<f32, { [BM, 4] }> = cat(s45, o67, 1i32);
        let o07: Tile<f32, { [BM, 8] }> = cat(s03, o47, 1i32);
        let z8: Tile<f32, { [BM, 8] }> = constant(0.0f32, shape![BM, 8]);
        let obs_out: Tile<f32, { [BM, 16] }> = cat(o07, z8, 1i32);
        obs_o.store(obs_out);

        rew_o.store(rew);
        term_o.store(term_f);
        trunc_o.store(trunc_f);
        let cutoff_rows: Tile<f32, { [BM] }> = trunc_f.reshape(shape![BM]);
        let active: Tile<f32, { [] }> = reduce_max(cutoff_rows, 0i32);
        let active: f32 = tile_to_scalar(active);
        if active > 0.0f32 {
            let f01: Tile<f32, { [BM, 2] }> = cat(x, y, 1i32);
            let f23: Tile<f32, { [BM, 2] }> = cat(vx, vy, 1i32);
            let f45: Tile<f32, { [BM, 2] }> = cat(th, om, 1i32);
            let f67: Tile<f32, { [BM, 2] }> = cat(ll2, lr2, 1i32);
            let f03: Tile<f32, { [BM, 4] }> = cat(f01, f23, 1i32);
            let f47: Tile<f32, { [BM, 4] }> = cat(f45, f67, 1i32);
            let f07: Tile<f32, { [BM, 8] }> = cat(f03, f47, 1i32);
            let f015: Tile<f32, { [BM, 16] }> = cat(f07, z8, 1i32);
            final_o.store(f015);
        }
    }
}

/// Batched GPU-native 2D Lunar Lander environment (`obs_dim = 8`, `n_actions = 4`).
#[cfg(feature = "cuda")]
pub struct LunarLander {
    n: usize,
    state: GpuTensor<f32>,
    init_state: GpuTensor<f32>,
    init_obs: GpuTensor<f32>,
}

#[cfg(feature = "cuda")]
impl LunarLander {
    /// Allocates `num_envs` parallel Lunar Lander slots (`num_envs % 16 == 0`) with deterministic initial drops.
    pub fn new(stream: &Arc<CudaStream>, num_envs: usize, seed: u64) -> Result<Self> {
        if num_envs == 0 || !num_envs.is_multiple_of(LBM) {
            return Err(Error::Config(format!(
                "LunarLander num_envs ({num_envs}) must be a non-zero multiple of {LBM}"
            )));
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut init_state = vec![0.0_f32; num_envs * STATE_COLS];
        let mut init_obs = vec![0.0_f32; num_envs * ROW];
        for i in 0..num_envs {
            let st = LunarLanderState::sample(&mut rng);
            let s = &mut init_state[i * STATE_COLS..][..STATE_COLS];
            s[0] = st.x;
            s[1] = st.y;
            s[2] = st.vx;
            s[3] = st.vy;
            s[4] = st.theta;
            s[5] = st.omega;
            s[6] = st.prev_shaping;
            s[7] = 0.0;
            s[8] = 1.0;
            let o = st.obs();
            init_obs[i * ROW..][..LUNAR_LANDER_OBS_DIM].copy_from_slice(&o);
        }
        Ok(Self {
            n: num_envs,
            state: tensor_from_host(stream, &init_state, &[num_envs, STATE_COLS])?,
            init_state: tensor_from_host(stream, &init_state, &[num_envs, STATE_COLS])?,
            init_obs: tensor_from_host(stream, &init_obs, &[num_envs, ROW])?,
        })
    }
}

#[cfg(feature = "cuda")]
impl Env for LunarLander {
    fn spec(&self) -> EnvSpec {
        EnvSpec::new(self.n, LUNAR_LANDER_OBS_DIM, LUNAR_LANDER_ACTIONS).final_observations()
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        copy_tensor_2d(stream, &mut self.state, &self.init_state)?;
        copy_tensor_2d(stream, io.obs, &self.init_obs)
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        let final_obs = io
            .final_obs
            .as_deref_mut()
            .ok_or_else(|| operant::Error::Config("LunarLander requires final_obs".into()))?;
        // SAFETY: `self.n % LBM == 0`; validated shapes match `lunar_lander_step_kernel`.
        let op = unsafe {
            lander_kernels::lunar_lander_step_kernel(
                (&mut self.state).partition([LBM, STATE_COLS]),
                (&mut *io.obs).partition([LBM, ROW]),
                final_obs.partition([LBM, ROW]),
                (&mut *io.rewards).partition([LBM, 1]),
                (&mut *io.terminated).partition([LBM, 1]),
                (&mut *io.truncated).partition([LBM, 1]),
                io.actions,
            )
        };
        scope.record(op.generics(generics![LBM]))?;
        Ok(())
    }
}
