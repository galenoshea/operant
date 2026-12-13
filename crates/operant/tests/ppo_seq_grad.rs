//! Finite-difference verification of the active generic PPO forward/loss/backward/reduce kernels
//! (`enc_gru1_fwd`, `gru2_fwd`, `dec_fwd`, `ppo_seq`, `dec_bwd`, `gru2_bwd_fused`,
//! `gru1_enc_bwd_fused`, `reduce_all_grads`) across both `f32` (`TF32`) and `bf16`.
#[path = "support/cuda.rs"]
mod cuda;

use cutile::core::bf16;
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;
use operant::kernels::{
    dec_bwd, dec_fwd, enc_gru1_fwd, gru1_enc_bwd_fused, gru2_bwd_fused, gru2_fwd, ppo_seq,
    ppo_seq_cat, ppo_seq_cat_unmasked, reduce_all_grads,
};
use operant::{CudaContext, generics, tensor_from_host, tensor_to_host, zeros};

const B: usize = 4;
const T: usize = 32;
const TB: usize = B * T;
const H: usize = 32;
const NB: usize = 64;
const CH: usize = 64;
const NI: usize = NB / CH;
const A: usize = NB * B;
const OBS_DIM: usize = 4;
const HP: [f64; 6] = [0.99, 0.95, 0.143_548, 3.908_33, 1.779_75, 0.01]; // gamma, lam, clip, vfc, vfk, ent

fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((s >> 8) as f32 / 16_777_216.0) - 0.5) * 2.0 * scale
        })
        .collect()
}

fn row_idx(agent: usize, t: usize) -> usize {
    (agent / B) * TB + t * B + (agent % B)
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn gru_step(x: &[f64], h: &mut [f64], w_all: &[f64], base_slot: usize) -> [f64; H] {
    let at = |s: usize, k: usize, j: usize| w_all[(s * H + k) * H + j];
    let mut out = [0.0; H];
    for j in 0..H {
        let (mut hid, mut gat, mut prj) = (0.0, 0.0, 0.0);
        for (k, &xk) in x.iter().enumerate().take(H) {
            hid += xk * at(base_slot, k, j);
            gat += xk * at(base_slot + 1, k, j);
            prj += xk * at(base_slot + 2, k, j);
        }
        let z = sig(gat);
        let s = sig(prj);
        let ht = if hid >= 0.0 { hid + 0.5 } else { sig(hid) };
        h[j] += z * (ht - h[j]);
        out[j] = s * h[j] + (1.0 - s) * x[j];
    }
    out
}

fn host_forward(
    w_all: &[f64],
    obs: &[f32],
    aux: &[f32],
    st1: &[f32],
    st2: &[f32],
) -> Vec<[f64; 3]> {
    let at = |s: usize, k: usize, j: usize| w_all[(s * H + k) * H + j];
    let mut res = vec![[0.0; 3]; A * T];
    for a in 0..A {
        let mut h1 = [0.0_f64; H];
        let mut h2 = [0.0_f64; H];
        for j in 0..H {
            h1[j] = f64::from(st1[a * H + j]);
            h2[j] = f64::from(st2[a * H + j]);
        }
        for t in 0..T {
            let r = row_idx(a, t);
            let done = f64::from(aux[r * 8 + 4]).max(f64::from(aux[r * 8 + 5]));
            for j in 0..H {
                h1[j] *= 1.0 - done;
                h2[j] *= 1.0 - done;
            }
            let o = &obs[r * 16..][..OBS_DIM];
            let mut enc = [0.0_f64; H];
            for (j, ej) in enc.iter_mut().enumerate() {
                *ej = (0..OBS_DIM).map(|k| f64::from(o[k]) * at(8, k, j)).sum();
            }
            let x1 = gru_step(&enc, &mut h1, w_all, 0);
            let x2 = gru_step(&x1, &mut h2, w_all, 4);
            for (c, out_c) in res[a * T + t].iter_mut().enumerate() {
                *out_c = (0..H).map(|k| x2[k] * at(12, k, c)).sum();
            }
        }
    }
    res
}

fn adv_ret(live: &[[f64; 3]], aux: &[f32], tail: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let (mut adv, mut ret) = (vec![0.0; A * T], vec![0.0; A * T]);
    for a in 0..A {
        let mut next_v = f64::from(tail[a * 4]);
        let mut next_r = f64::from(tail[a * 4 + 1]);
        let mut next_tm = f64::from(tail[a * 4 + 2]);
        let mut next_tr = f64::from(tail[a * 4 + 3]);
        let mut lastlam = 0.0;
        for t in (0..T).rev() {
            let i = a * T + t;
            let v_cur = live[i][2];
            let is_tr = next_tr * (1.0 - next_tm) > 0.5;
            let boot_v = if is_tr { v_cur } else { next_v } * (1.0 - next_tm);
            let cont = 1.0 - next_tm.max(next_tr);
            let delta = next_r + HP[0] * boot_v - v_cur;
            lastlam = delta + HP[0] * HP[1] * lastlam * cont;
            adv[i] = lastlam;
            ret[i] = v_cur + adv[i];
            let r = row_idx(a, t);
            next_v = v_cur;
            next_r = f64::from(aux[r * 8 + 3]);
            next_tm = f64::from(aux[r * 8 + 4]);
            next_tr = f64::from(aux[r * 8 + 5]);
        }
    }
    (adv, ret)
}

fn host_loss(live: &[[f64; 3]], aux: &[f32], adv: &[f64], ret: &[f64]) -> f64 {
    let inv_nt = 1.0 / (A * T) as f64;
    let mut total = 0.0;
    for a in 0..A {
        for t in 0..T {
            let i = a * T + t;
            let r = row_idx(a, t);
            let (l0, l1, v) = (live[i][0], live[i][1], live[i][2]);
            let (act, old_lp, old_v) = (
                f64::from(aux[r * 8]),
                f64::from(aux[r * 8 + 1]),
                f64::from(aux[r * 8 + 2]),
            );
            let m = l0.max(l1);
            let logz = m + ((l0 - m).exp() + (l1 - m).exp()).ln();
            let (lp0, lp1) = (l0 - logz, l1 - logz);
            let new_lp = if act > 0.5 { lp1 } else { lp0 };
            let ent = -(lp0.exp() * lp0 + lp1.exp() * lp1);
            let ratio = (new_lp - old_lp).exp();
            let (lo, hi) = (1.0 - HP[2], 1.0 + HP[2]);
            let pg = (-adv[i] * ratio).max(-adv[i] * ratio.clamp(lo, hi));
            let v_cl = old_v + (v - old_v).clamp(-HP[3], HP[3]);
            let vf = 0.5 * ((v - ret[i]).powi(2)).max((v_cl - ret[i]).powi(2));
            total += (pg + HP[4] * vf - HP[5] * ent) * inv_nt;
        }
    }
    total
}

struct Inputs<'a> {
    w_all: &'a [f32],
    obs: &'a [f32],
    aux: &'a [f32],
    term: &'a [f32],
    tail: &'a [f32],
    st1: &'a [f32],
    st2: &'a [f32],
}

fn run_gpu_grads<E: cuda_core::DType + cuda_core::DeviceCopy + Send>(
    dtype: &str,
    tf32: &str,
    conv: impl Fn(f32) -> E,
    inp: &Inputs<'_>,
) -> Vec<f32> {
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let to_e = |v: &[f32]| v.iter().map(|&x| conv(x)).collect::<Vec<E>>();

    let w_d = tensor_from_host(&stream, &to_e(inp.w_all), &[16, H, H]).unwrap();
    let obs_d = tensor_from_host(&stream, &to_e(inp.obs), &[NB, TB, 16]).unwrap();
    let aux_d = tensor_from_host(&stream, inp.aux, &[NB, TB, 8]).unwrap();
    let term_d = tensor_from_host(&stream, &to_e(inp.term), &[NB, TB, 1]).unwrap();
    let tail_d = tensor_from_host(&stream, inp.tail, &[A, 4]).unwrap();
    let st1_d = tensor_from_host(&stream, &to_e(inp.st1), &[A, H]).unwrap();
    let st2_d = tensor_from_host(&stream, &to_e(inp.st2), &[A, H]).unwrap();

    let mut enc: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut hp1: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut x1: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut hp2: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut x2: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut dec = zeros::<f32>(&stream, &[NB, TB, 16]).unwrap();
    let mut gdec: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, 16]).unwrap();
    let mut stats = zeros::<f32>(&stream, &[A, 16]).unwrap();
    let mut gx2: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut gx1: cutile::tensor::Tensor<E> = zeros(&stream, &[NB, TB, H]).unwrap();
    let mut dwd = zeros::<f32>(&stream, &[CH, H, 16]).unwrap();
    let mut dwe = zeros::<f32>(&stream, &[CH, 16, H]).unwrap();
    let mut d1h = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut d1g = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut d1p = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut d2h = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut d2g = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut d2p = zeros::<f32>(&stream, &[CH, H, H]).unwrap();
    let mut g_all = zeros::<f32>(&stream, &[8, H, H]).unwrap();
    let mut norm_parts = zeros::<f32>(&stream, &[8, 8]).unwrap();

    let occ2 = || CompileOptions::new().occupancy(2);
    let inv_nt = 1.0 / (A * T) as f32;
    // SAFETY: all tensor shapes match the kernel partition contracts (`NB = CH = 64`, `NI = 1`, `TB = 128`, `H = 32`).
    unsafe {
        enc_gru1_fwd(
            (&mut enc).partition([1, TB, H]),
            (&mut hp1).partition([1, TB, H]),
            (&mut x1).partition([1, TB, H]),
            &obs_d,
            &term_d,
            &st1_d,
            &w_d,
            0,
        )
        .generics(generics![dtype, tf32, B, TB, T / 4, H, 16])
        .compile_options(occ2())
        .sync_on(&stream)
        .unwrap();

        gru2_fwd(
            (&mut hp2).partition([1, TB, H]),
            (&mut x2).partition([1, TB, H]),
            &x1,
            &term_d,
            &st2_d,
            &w_d,
            0,
        )
        .generics(generics![dtype, tf32, B, TB, T / 4, H])
        .compile_options(occ2())
        .sync_on(&stream)
        .unwrap();

        dec_fwd((&mut dec).partition([1, TB, 16]), &x2, &w_d)
            .generics(generics![dtype, tf32, TB, TB, 1, H])
            .sync_on(&stream)
            .unwrap();

        ppo_seq(
            (&mut gdec).partition([1, TB, 16]),
            (&mut stats).partition([B, 16]),
            &dec,
            &aux_d,
            &tail_d,
            0,
            HP[0] as f32,
            HP[1] as f32,
            HP[2] as f32,
            HP[3] as f32,
            HP[4] as f32,
            HP[5] as f32,
            inv_nt,
        )
        .generics(generics![dtype, B, T, TB, T / 4, false])
        .sync_on(&stream)
        .unwrap();

        dec_bwd(
            (&mut gx2).partition([NI, TB, H]),
            (&mut dwd).partition([1, H, 16]),
            &gdec,
            &x2,
            &w_d,
        )
        .generics(generics![dtype, tf32, TB, TB, 1, H, NI])
        .sync_on(&stream)
        .unwrap();

        gru2_bwd_fused(
            (&mut gx1).partition([NI, TB, H]),
            (&mut d2h).partition([1, H, H]),
            (&mut d2g).partition([1, H, H]),
            (&mut d2p).partition([1, H, H]),
            &gx2,
            &x1,
            &hp2,
            &term_d,
            &w_d,
            0,
        )
        .generics(generics![dtype, tf32, B, TB, T / 4, H, NI])
        .compile_options(occ2())
        .sync_on(&stream)
        .unwrap();

        gru1_enc_bwd_fused(
            (&mut d1h).partition([1, H, H]),
            (&mut d1g).partition([1, H, H]),
            (&mut d1p).partition([1, H, H]),
            (&mut dwe).partition([1, 16, H]),
            &gx1,
            &enc,
            &hp1,
            &obs_d,
            &term_d,
            &w_d,
            0,
            OBS_DIM as i32,
        )
        .generics(generics![dtype, tf32, B, TB, T / 4, H, 16, NI])
        .compile_options(occ2())
        .sync_on(&stream)
        .unwrap();

        reduce_all_grads(
            (&mut g_all).partition([1, 4, H]),
            (&mut norm_parts).partition([1, 1]),
            &d1h,
            &d1g,
            &d1p,
            &d2h,
            &d2g,
            &d2p,
            &dwe,
            &dwd,
        )
        .generics(generics![CH, CH / 64, H, 16])
        .sync_on(&stream)
        .unwrap();
    }
    tensor_to_host(&g_all, &stream).unwrap()
}

fn check_gradients<E: cuda_core::DType + cuda_core::DeviceCopy + Send>(
    dtype: &str,
    tf32: &str,
    conv: impl Fn(f32) -> E,
    rel_tol: f64,
    abs_tol: f64,
) {
    // Packed [16, H, H]: slots 0..3 gru1, 4..7 gru2, 8 enc (rows 0..4), 12 dec (cols 0..3).
    let mut w_all = vec![0.0_f32; 16 * H * H];
    let r = rnd(16 * H * H, 11, 0.25);
    for s in [0, 1, 2, 4, 5, 6] {
        for k in 0..H {
            for j in 0..H {
                let i = (s * H + k) * H + j;
                w_all[i] = r[i];
            }
        }
    }
    for k in 0..OBS_DIM {
        for j in 0..H {
            let i = (8 * H + k) * H + j;
            w_all[i] = r[i];
        }
    }
    for k in 0..H {
        for j in 0..3 {
            let i = (12 * H + k) * H + j;
            w_all[i] = r[i];
        }
    }

    let mut obs = vec![0.0_f32; NB * TB * 16];
    let obs_r = rnd(A * T * OBS_DIM, 23, 0.8);
    let mut aux = vec![0.0_f32; NB * TB * 8];
    let mut term = vec![0.0_f32; NB * TB];
    let aux_r = rnd(A * T * 4, 37, 1.0);
    for a in 0..A {
        for t in 0..T {
            let ri = row_idx(a, t);
            for k in 0..OBS_DIM {
                obs[ri * 16 + k] = obs_r[(a * T + t) * OBS_DIM + k];
            }
            let act = if aux_r[(a * T + t) * 4] > 0.0 {
                1.0
            } else {
                0.0
            };
            let old_lp = -0.7 + 0.1 * aux_r[(a * T + t) * 4 + 1];
            let old_v = 0.2 * aux_r[(a * T + t) * 4 + 2];
            let rew = 0.5 + 0.5 * aux_r[(a * T + t) * 4 + 3];
            let tm = if (a + t * 7) % 19 == 0 { 1.0 } else { 0.0 };
            let tr = if tm < 0.5 && (a * 3 + t * 5) % 23 == 0 {
                1.0
            } else {
                0.0
            };
            aux[ri * 8] = act;
            aux[ri * 8 + 1] = old_lp;
            aux[ri * 8 + 2] = old_v;
            aux[ri * 8 + 3] = rew;
            aux[ri * 8 + 4] = tm;
            aux[ri * 8 + 5] = tr;
            term[ri] = tm.max(tr);
        }
    }
    let tail_r = rnd(A * 2, 71, 0.7);
    let mut tail = vec![0.0_f32; A * 4];
    for a in 0..A {
        tail[a * 4] = tail_r[a * 2];
        tail[a * 4 + 1] = 0.4 + 0.3 * tail_r[a * 2 + 1];
        tail[a * 4 + 2] = if a % 7 == 0 { 1.0 } else { 0.0 };
        tail[a * 4 + 3] = if a % 7 == 1 { 1.0 } else { 0.0 };
    }
    let st1 = rnd(A * H, 41, 0.2);
    let st2 = rnd(A * H, 53, 0.2);

    let g_all = run_gpu_grads(
        dtype,
        tf32,
        conv,
        &Inputs {
            w_all: &w_all,
            obs: &obs,
            aux: &aux,
            term: &term,
            tail: &tail,
            st1: &st1,
            st2: &st2,
        },
    );

    // Host f64 central finite differences against stop-gradient GAE targets.
    let mut w64: Vec<f64> = w_all.iter().map(|&x| f64::from(x)).collect();
    let live0 = host_forward(&w64, &obs, &aux, &st1, &st2);
    let (adv, ret) = adv_ret(&live0, &aux, &tail);

    // Sampled (w_slot, g_slot, row, col) across every active weight matrix.
    let probes = [
        ("dec_l0", 12, 7, 3, 0),
        ("dec_l1", 12, 7, 11, 1),
        ("dec_val", 12, 7, 25, 2),
        ("gru2_h", 4, 3, 5, 9),
        ("gru2_g", 5, 4, 14, 21),
        ("gru2_p", 6, 5, 27, 4),
        ("gru1_h", 0, 0, 6, 17),
        ("gru1_g", 1, 1, 19, 2),
        ("gru1_p", 2, 2, 8, 30),
        ("enc_0", 8, 6, 0, 7),
        ("enc_3", 8, 6, 3, 24),
    ];
    let eps = 1e-4_f64;
    for (name, ws, gs, k, j) in probes {
        let wi = (ws * H + k) * H + j;
        let orig = w64[wi];
        w64[wi] = orig + eps;
        let lp = host_loss(
            &host_forward(&w64, &obs, &aux, &st1, &st2),
            &aux,
            &adv,
            &ret,
        );
        w64[wi] = orig - eps;
        let lm = host_loss(
            &host_forward(&w64, &obs, &aux, &st1, &st2),
            &aux,
            &adv,
            &ret,
        );
        w64[wi] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let gpu = f64::from(g_all[(gs * H + k) * H + j]);
        let err = (gpu - fd).abs();
        let bound = rel_tol * fd.abs() + abs_tol;
        assert!(
            err <= bound,
            "{dtype} {name} ({k},{j}): gpu={gpu:.6e} fd={fd:.6e} err={err:.3e} > bound={bound:.3e}"
        );
    }
}

#[test]
fn f32_backward_matches_finite_differences() {
    if !cuda::gpu_available("f32_backward_matches_finite_differences") {
        return;
    }
    check_gradients("f32", "true", |x| x, 1.5e-2, 5e-4);
}

#[test]
fn bf16_backward_matches_finite_differences() {
    if !cuda::gpu_available("bf16_backward_matches_finite_differences") {
        return;
    }
    check_gradients("bf16", "false", bf16::from_f32, 6e-2, 2e-3);
}

fn host_cat_loss<const N_ACT: usize>(
    dec: &[f64],
    aux: &[f32],
    mask: &[f32],
    adv: &[f64],
    ret: &[f64],
    nb: usize,
) -> f64 {
    let a_tot = nb * B;
    let inv_nt = 1.0 / (a_tot * T) as f64;
    let mut total = 0.0;
    for a in 0..a_tot {
        for t in 0..T {
            let i = a * T + t;
            let r = row_idx(a, t);
            let row = &dec[r * 16..][..16];
            let mrow = &mask[r * 16..][..16];
            let act = aux[r * 8].round() as usize;
            let old_lp = f64::from(aux[r * 8 + 1]);
            let old_v = f64::from(aux[r * 8 + 2]);
            let v = row[N_ACT];

            let mut mxl = f64::NEG_INFINITY;
            for c in 0..N_ACT {
                if mrow[c] > 0.5 {
                    mxl = mxl.max(row[c]);
                }
            }
            let mut den = 0.0;
            let mut exps = [0.0; N_ACT];
            for c in 0..N_ACT {
                if mrow[c] > 0.5 {
                    exps[c] = (row[c] - mxl).exp();
                    den += exps[c];
                }
            }
            let logz = mxl + den.ln();
            let mut ent = 0.0;
            for c in 0..N_ACT {
                if mrow[c] > 0.5 {
                    let p = exps[c] / den;
                    let lp = row[c] - logz;
                    ent -= p * lp;
                }
            }
            let new_lp = row[act] - logz;
            let ratio = (new_lp - old_lp).exp();
            let (lo, hi) = (1.0 - HP[2], 1.0 + HP[2]);
            let pg = (-adv[i] * ratio).max(-adv[i] * ratio.clamp(lo, hi));
            let v_cl = old_v + (v - old_v).clamp(-HP[3], HP[3]);
            let vf = 0.5 * ((v - ret[i]).powi(2)).max((v_cl - ret[i]).powi(2));
            total += (pg + HP[4] * vf - HP[5] * ent) * inv_nt;
        }
    }
    total
}

fn check_ppo_seq_cat<E: cuda_core::DType + cuda_core::DeviceCopy + Send>(
    dtype: &str,
    masked: bool,
    to_f32: impl Fn(E) -> f32,
    rel_tol: f64,
    abs_tol: f64,
) {
    const N_ACT: usize = 5;
    const CAT_NB: usize = 8;
    const CAT_A: usize = CAT_NB * B;

    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let dec = rnd(CAT_NB * TB * 16, 101, 0.9);
    let aux_r = rnd(CAT_A * T * 4, 131, 1.0);
    let mut aux = vec![0.0_f32; CAT_NB * TB * 8];
    let mut mask = vec![0.0_f32; CAT_NB * TB * 16];
    let mut vals = vec![[0.0_f64; 3]; CAT_A * T];
    for a in 0..CAT_A {
        for t in 0..T {
            let r = row_idx(a, t);
            // Vary dynamic mask per step: always mask out 1-2 illegal actions while keeping >= 2 legal.
            let illegal = (a + t) % N_ACT;
            let illegal2 = (a * 3 + t + 2) % N_ACT;
            let mut legal_actions = Vec::new();
            for c in 0..N_ACT {
                if !masked || (c != illegal && (c != illegal2 || legal_actions.len() < 2)) {
                    mask[r * 16 + c] = 1.0;
                    legal_actions.push(c);
                }
            }
            let act = legal_actions[(a + t * 5) % legal_actions.len()];
            let old_lp = -1.1 + 0.15 * aux_r[(a * T + t) * 4 + 1];
            let old_v = 0.25 * aux_r[(a * T + t) * 4 + 2];
            let rew = 0.4 + 0.6 * aux_r[(a * T + t) * 4 + 3];
            let tm = if (a + t * 5) % 13 == 0 { 1.0 } else { 0.0 };
            let tr = if tm < 0.5 && (a * 3 + t * 7) % 17 == 0 {
                1.0
            } else {
                0.0
            };
            aux[r * 8] = act as f32;
            aux[r * 8 + 1] = old_lp;
            aux[r * 8 + 2] = old_v;
            aux[r * 8 + 3] = rew;
            aux[r * 8 + 4] = tm;
            aux[r * 8 + 5] = tr;
            vals[a * T + t][2] = f64::from(dec[r * 16 + N_ACT]);
        }
    }
    let tail_r = rnd(CAT_A * 2, 173, 0.8);
    let mut tail = vec![0.0_f32; CAT_A * 4];
    for a in 0..CAT_A {
        tail[a * 4] = tail_r[a * 2];
        tail[a * 4 + 1] = 0.5 + 0.4 * tail_r[a * 2 + 1];
        tail[a * 4 + 2] = if a % 5 == 0 { 1.0 } else { 0.0 };
        tail[a * 4 + 3] = if a % 5 == 1 { 1.0 } else { 0.0 };
    }

    let dec_d = tensor_from_host(&stream, &dec, &[CAT_NB, TB, 16]).unwrap();
    let aux_d = tensor_from_host(&stream, &aux, &[CAT_NB, TB, 8]).unwrap();
    let mask_d = tensor_from_host(&stream, &mask, &[CAT_NB, TB, 16]).unwrap();
    let tail_d = tensor_from_host(&stream, &tail, &[CAT_A, 4]).unwrap();
    let mut gdec_d: cutile::tensor::Tensor<E> = zeros(&stream, &[CAT_NB, TB, 16]).unwrap();
    let mut stats_d = zeros::<f32>(&stream, &[CAT_A, 16]).unwrap();
    let inv_nt = 1.0 / (CAT_A * T) as f32;

    // SAFETY: both variants use the same verified sequence shapes. The masked path
    // gets one legal-action row per transition and the unmasked path needs none.
    unsafe {
        if masked {
            ppo_seq_cat(
                (&mut gdec_d).partition([1, TB, 16]),
                (&mut stats_d).partition([B, 16]),
                &dec_d,
                &aux_d,
                &mask_d,
                &tail_d,
                0,
                HP[0] as f32,
                HP[1] as f32,
                HP[2] as f32,
                HP[3] as f32,
                HP[4] as f32,
                HP[5] as f32,
                inv_nt,
            )
            .generics(generics![dtype, B, T, TB, T / 4, N_ACT, false])
            .sync_on(&stream)
            .unwrap();
        } else {
            ppo_seq_cat_unmasked(
                (&mut gdec_d).partition([1, TB, 16]),
                (&mut stats_d).partition([B, 16]),
                &dec_d,
                &aux_d,
                &tail_d,
                0,
                HP[0] as f32,
                HP[1] as f32,
                HP[2] as f32,
                HP[3] as f32,
                HP[4] as f32,
                HP[5] as f32,
                inv_nt,
            )
            .generics(generics![dtype, B, T, TB, T / 4, N_ACT, false])
            .sync_on(&stream)
            .unwrap();
        }
    }

    let gdec_host: Vec<f32> = tensor_to_host(&gdec_d, &stream)
        .unwrap()
        .into_iter()
        .map(to_f32)
        .collect();

    // Stop-gradient GAE targets for CAT_A agents.
    let (mut adv, mut ret) = (vec![0.0; CAT_A * T], vec![0.0; CAT_A * T]);
    for a in 0..CAT_A {
        let mut next_v = f64::from(tail[a * 4]);
        let mut next_r = f64::from(tail[a * 4 + 1]);
        let mut next_tm = f64::from(tail[a * 4 + 2]);
        let mut next_tr = f64::from(tail[a * 4 + 3]);
        let mut lastlam = 0.0;
        for t in (0..T).rev() {
            let i = a * T + t;
            let v_cur = vals[i][2];
            let is_tr = next_tr * (1.0 - next_tm) > 0.5;
            let boot_v = if is_tr { v_cur } else { next_v } * (1.0 - next_tm);
            let cont = 1.0 - next_tm.max(next_tr);
            let delta = next_r + HP[0] * boot_v - v_cur;
            lastlam = delta + HP[0] * HP[1] * lastlam * cont;
            adv[i] = lastlam;
            ret[i] = v_cur + adv[i];
            let r = row_idx(a, t);
            next_v = v_cur;
            next_r = f64::from(aux[r * 8 + 3]);
            next_tm = f64::from(aux[r * 8 + 4]);
            next_tr = f64::from(aux[r * 8 + 5]);
        }
    }

    // 1. Every masked illegal action column and every padding column (> N_ACT) must have exact 0.0 gradient.
    for a in 0..CAT_A {
        for t in 0..T {
            let r = row_idx(a, t);
            for c in 0..16 {
                let g = gdec_host[r * 16 + c];
                assert!(g.is_finite(), "{dtype} non-finite gdec at ({r},{c})");
                if (c < N_ACT && mask[r * 16 + c] < 0.5) || c > N_ACT {
                    assert_eq!(
                        g, 0.0,
                        "{dtype} expected exact 0.0 grad for masked/padding col {c} at row {r}, got {g}"
                    );
                }
            }
        }
    }

    // 2. Finite-difference check on legal action logits and value column across sampled (agent, t).
    let mut dec64: Vec<f64> = dec.iter().map(|&x| f64::from(x)).collect();
    let eps = 1e-4_f64;
    for &(a, t) in &[(0, 0), (3, 7), (11, 15), (19, 28), (31, 31)] {
        let r = row_idx(a, t);
        for c in 0..=N_ACT {
            let idx = r * 16 + c;
            let orig = dec64[idx];
            dec64[idx] = orig + eps;
            let lp = host_cat_loss::<N_ACT>(&dec64, &aux, &mask, &adv, &ret, CAT_NB);
            dec64[idx] = orig - eps;
            let lm = host_cat_loss::<N_ACT>(&dec64, &aux, &mask, &adv, &ret, CAT_NB);
            dec64[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let gpu = f64::from(gdec_host[idx]);
            let err = (gpu - fd).abs();
            let bound = rel_tol * fd.abs() + abs_tol;
            assert!(
                err <= bound,
                "{dtype} ppo_seq_cat (a={a},t={t},c={c}): gpu={gpu:.6e} fd={fd:.6e} err={err:.3e} > bound={bound:.3e}"
            );
        }
    }
}

#[test]
fn ppo_seq_cat_masked_f32_and_bf16_match_finite_differences() {
    if !cuda::gpu_available("ppo_seq_cat_masked_f32_and_bf16_match_finite_differences") {
        return;
    }
    check_ppo_seq_cat::<f32>("f32", true, |x| x, 5e-3, 1e-6);
    check_ppo_seq_cat::<bf16>("bf16", true, bf16::to_f32, 2e-2, 2e-5);
}

#[test]
fn ppo_seq_cat_unmasked_f32_and_bf16_match_finite_differences() {
    if !cuda::gpu_available("ppo_seq_cat_unmasked_f32_and_bf16_match_finite_differences") {
        return;
    }
    check_ppo_seq_cat::<f32>("f32", false, |x| x, 5e-3, 1e-6);
    check_ppo_seq_cat::<bf16>("bf16", false, bf16::to_f32, 2e-2, 2e-5);
}

#[test]
fn gae_handles_ordinary_terminal_truncated_and_horizon_boundaries() {
    if !cuda::gpu_available("gae_handles_ordinary_terminal_truncated_and_horizon_boundaries") {
        return;
    }
    const T: usize = 8;
    const B: usize = 4;
    const TB: usize = T * B;
    const GAMMA: f32 = 0.9;
    const LAMBDA: f32 = 0.8;
    const INV_NT: f32 = 1.0 / TB as f32;
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let mut dec = vec![0.0; TB * 16];
    let mut aux = vec![0.0; TB * 8];
    let mut tail = [0.0; B * 4];
    let values = |a: usize, t: usize| {
        if a == 2 && t == 2 {
            100.0
        } else {
            t as f32 + 1.0
        }
    };
    // Four lanes cover ordinary horizon bootstrap, simultaneous terminal/timeout,
    // a mid-chunk time limit, and cutoffs at the chunk edge and rollout boundary.
    let flags = |a, t| match (a, t) {
        (1, 1 | 7) => (1.0, 1.0),
        (2, 1) | (3, 3 | 7) => (0.0, 1.0),
        _ => (0.0, 0.0),
    };
    let final_value = |a: usize, t: usize| (t + a + 2) as f32;
    let horizon_value = |a: usize| 100.0 + a as f32;
    for a in 0..B {
        for t in 0..T {
            let row = t * B + a;
            dec[row * 16 + 2] = values(a, t);
            aux[row * 8 + 1] = -core::f32::consts::LN_2;
            aux[row * 8 + 2] = values(a, t);
            aux[row * 8 + 6] = final_value(a, t);
            if t > 0 {
                let (terminal, timeout) = flags(a, t - 1);
                aux[row * 8 + 3..row * 8 + 6].copy_from_slice(&[1.0, terminal, timeout]);
            }
        }
        let (terminal, timeout) = flags(a, T - 1);
        tail[a * 4..a * 4 + 4].copy_from_slice(&[horizon_value(a), 1.0, terminal, timeout]);
    }

    let dec = tensor_from_host(&stream, &dec, &[1, TB, 16]).unwrap();
    let aux = tensor_from_host(&stream, &aux, &[1, TB, 8]).unwrap();
    let mask = tensor_from_host(&stream, &[1.0; TB * 16], &[1, TB, 16]).unwrap();
    let tail = tensor_from_host(&stream, &tail, &[B, 4]).unwrap();
    let mut binary = zeros::<f32>(&stream, &[1, TB, 16]).unwrap();
    let mut masked = zeros::<f32>(&stream, &[1, TB, 16]).unwrap();
    let mut unmasked = zeros::<f32>(&stream, &[1, TB, 16]).unwrap();
    let mut stats = zeros::<f32>(&stream, &[B, 16]).unwrap();
    for exact in [false, true] {
        // SAFETY: one group of B agents, with T timesteps and the model's 16-column decoder.
        unsafe {
            ppo_seq(
                (&mut binary).partition([1, TB, 16]),
                (&mut stats).partition([B, 16]),
                &dec,
                &aux,
                &tail,
                0,
                GAMMA,
                LAMBDA,
                0.2,
                100.0,
                1.0,
                0.0,
                INV_NT,
            )
            .generics(generics!["f32", B, T, TB, T / 4, exact])
            .sync_on(&stream)
            .unwrap();
            ppo_seq_cat(
                (&mut masked).partition([1, TB, 16]),
                (&mut stats).partition([B, 16]),
                &dec,
                &aux,
                &mask,
                &tail,
                0,
                GAMMA,
                LAMBDA,
                0.2,
                100.0,
                1.0,
                0.0,
                INV_NT,
            )
            .generics(generics!["f32", B, T, TB, T / 4, 2, exact])
            .sync_on(&stream)
            .unwrap();
            ppo_seq_cat_unmasked(
                (&mut unmasked).partition([1, TB, 16]),
                (&mut stats).partition([B, 16]),
                &dec,
                &aux,
                &tail,
                0,
                GAMMA,
                LAMBDA,
                0.2,
                100.0,
                1.0,
                0.0,
                INV_NT,
            )
            .generics(generics!["f32", B, T, TB, T / 4, 2, exact])
            .sync_on(&stream)
            .unwrap();
        }
        let outputs =
            [&binary, &masked, &unmasked].map(|buf| tensor_to_host(buf, &stream).unwrap());
        for a in 0..B {
            let mut adv = 0.0;
            for t in (0..T).rev() {
                let (term, timeout) = flags(a, t);
                let bootstrap = match (term != 0.0, timeout != 0.0, exact) {
                    (true, _, _) => 0.0,
                    (false, true, true) => final_value(a, t),
                    (false, true, false) => values(a, t),
                    _ if t + 1 == T => horizon_value(a),
                    _ => values(a, t + 1),
                };
                let continuation = if term + timeout == 0.0 {
                    GAMMA * LAMBDA * adv
                } else {
                    0.0
                };
                adv = 1.0 + GAMMA * bootstrap - values(a, t) + continuation;
                if exact && a == 2 && t == 1 {
                    assert!((adv - 3.5).abs() < 1e-6);
                }
                let row = (t * B + a) * 16;
                for (kind, out) in ["binary", "masked", "unmasked"].into_iter().zip(&outputs) {
                    let actual = -out[row + 2] / INV_NT;
                    assert!(
                        (actual - adv).abs() < 1e-4,
                        "{kind} exact={exact} slot={a} step={t}: expected {adv}, got {actual}"
                    );
                }
                for col in 0..16 {
                    assert!((outputs[1][row + col] - outputs[2][row + col]).abs() < 1e-6);
                }
            }
        }
    }
}
