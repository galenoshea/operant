//! Finite-difference verification of the active generic PPO forward/loss/backward/reduce kernels
//! (`enc_gru1_fwd`, `gru2_fwd`, `dec_fwd`, `ppo_seq`, `dec_bwd`, `gru2_bwd_fused`,
//! `gru1_enc_bwd_fused`, `reduce_all_grads`) across both `f32` (`TF32`) and `bf16`.
use cutile::core::bf16;
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;
use operant::kernels::{
    dec_bwd, dec_fwd, enc_gru1_fwd, gru1_enc_bwd_fused, gru2_bwd_fused, gru2_fwd, ppo_seq,
    ppo_seq_cat, ppo_seq_cat_unmasked, reduce_all_grads,
};
use operant::{CudaContext, generics, is_cuda_available, tensor_from_host, tensor_to_host, zeros};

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
        .generics(generics![dtype, B, T, TB, T / 4])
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
    if !is_cuda_available() {
        return;
    }
    check_gradients("f32", "true", |x| x, 1.5e-2, 5e-4);
}

#[test]
fn bf16_backward_matches_finite_differences() {
    if !is_cuda_available() {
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
                if c != illegal && (c != illegal2 || legal_actions.len() < 2) {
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

    // SAFETY: shapes match `ppo_seq_cat` partition contract (`CAT_NB = 8`, `TB = 128`, `N_ACT = 5`).
    unsafe {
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
        .generics(generics![dtype, B, T, TB, T / 4, N_ACT])
        .sync_on(&stream)
        .unwrap();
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
    if !is_cuda_available() {
        return;
    }
    check_ppo_seq_cat::<f32>("f32", |x| x, 5e-3, 1e-6);
    check_ppo_seq_cat::<bf16>("bf16", bf16::to_f32, 2e-2, 2e-5);
}

#[test]
fn gae_handles_ordinary_terminal_truncated_and_horizon_boundaries() {
    if !is_cuda_available() {
        return;
    }
    // Horizon = 4 (1 chunk of 4), 1 group of B = 4 agents so each agent isolates one boundary case:
    //   agent 0: ordinary steps + ordinary horizon cut (tail v_H = 10.0)
    //   agent 1: true terminal after step 1 (term = 1 at row 2) + true terminal at horizon
    //   agent 2: time-limit truncation after step 1 (trunc = 1 at row 2, wildly different reset V = 100.0)
    //   agent 3: time-limit truncation at horizon (tail v_H = 999.0 must be ignored; self-bootstrap)
    const BT: usize = 4;
    const BB: usize = 4;
    const BTB: usize = BT * BB;
    const GAMMA: f32 = 0.9;
    const LAM: f32 = 0.8;
    const VF_COEF: f32 = 1.0;
    const INV_NT: f32 = 1.0 / (BB * BT) as f32;
    let ridx = |a: usize, t: usize| t * BB + a;

    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    let mut dec = vec![0.0_f32; BTB * 16];
    let mut aux = vec![0.0_f32; BTB * 8];
    let mut mask = vec![0.0_f32; BTB * 16];
    let mut tail = vec![0.0_f32; BB * 4];

    // Values per agent across t = 0..4
    let v_mat: [[f32; BT]; BB] = [
        [1.0, 2.0, 3.0, 4.0],   // agent 0: ordinary
        [1.0, 2.0, 50.0, 6.0],  // agent 1: terminal after t=1 (row 2 has reset V=50)
        [1.0, 2.0, 100.0, 8.0], // agent 2: truncated after t=1 (row 2 has reset V=100)
        [1.0, 2.0, 3.0, 5.0],   // agent 3: truncated at horizon (t=3)
    ];
    // Rewards r_t stored at row t+1 (for t=0..3) and tail[a*4+1] (for t=3)
    let r_mat: [[f32; BT]; BB] = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 2.0, 1.0, 3.0],
        [1.0, 5.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 4.0],
    ];

    for a in 0..BB {
        for t in 0..BT {
            let r = ridx(a, t);
            dec[r * 16 + 2] = v_mat[a][t]; // binary value col
            aux[r * 8 + 1] = -core::f32::consts::LN_2; // old_lp matches uniform logits=0
            aux[r * 8 + 2] = v_mat[a][t]; // old_v = v so vf_clip never clips
            mask[r * 16] = 1.0;
            mask[r * 16 + 1] = 1.0;
            if t > 0 {
                aux[r * 8 + 3] = r_mat[a][t - 1];
            }
        }
        tail[a * 4 + 1] = r_mat[a][BT - 1];
    }
    // Agent 0: ordinary horizon cut with v_H = 10.0
    tail[0] = 10.0;
    // Agent 1: true terminal after t=1 (stored at row t=2) and at horizon (tail)
    aux[ridx(1, 2) * 8 + 4] = 1.0;
    tail[4] = 777.0; // must be ignored on term=1
    tail[4 + 2] = 1.0;
    // Agent 2: time-limit truncation after t=1 (stored at row t=2); ordinary horizon cut v_H=12.0
    aux[ridx(2, 2) * 8 + 5] = 1.0;
    tail[8] = 12.0;
    // Agent 3: time-limit truncation at horizon; v_H=999.0 must be ignored (boot_v = v[3] = 5.0)
    tail[12] = 999.0;
    tail[12 + 3] = 1.0;

    // Hand-computed exact expected advantages for every (agent, t):
    // Agent 0 (ordinary + horizon v_H=10):
    let a0_3 = 1.0 + GAMMA * 10.0 - 4.0; // 6.0
    let a0_2 = (1.0 + GAMMA * 4.0 - 3.0) + GAMMA * LAM * a0_3;
    let a0_1 = (1.0 + GAMMA * 3.0 - 2.0) + GAMMA * LAM * a0_2;
    let a0_0 = (1.0 + GAMMA * 2.0 - 1.0) + GAMMA * LAM * a0_1;
    // Agent 1 (terminal at t=1 and t=3):
    let a1_3 = 3.0 - 6.0; // -3.0 (terminal at horizon, 777 ignored)
    let a1_2 = (1.0 + GAMMA * 6.0 - 50.0) + GAMMA * LAM * a1_3;
    let a1_1 = 2.0 - 2.0; // 0.0 (terminal after t=1: V=50 ignored, trace cut!)
    let a1_0 = (1.0 + GAMMA * 2.0 - 1.0) + GAMMA * LAM * a1_1;
    // Agent 2 (truncation after t=1 -> self-bootstrap V[1]=2.0, trace cut! Next ep V[2]=100 ignored):
    let a2_3 = 1.0 + GAMMA * 12.0 - 8.0;
    let a2_2 = (1.0 + GAMMA * 8.0 - 100.0) + GAMMA * LAM * a2_3;
    let a2_1 = 5.0 + GAMMA * 2.0 - 2.0; // 4.8 (V=100 ignored & a2_2 trace cut!)
    let a2_0 = (1.0 + GAMMA * 2.0 - 1.0) + GAMMA * LAM * a2_1;
    // Agent 3 (truncation at horizon -> self-bootstrap V[3]=5.0, v_H=999 ignored):
    let a3_3 = 4.0 + GAMMA * 5.0 - 5.0; // 3.5
    let a3_2 = (1.0 + GAMMA * 5.0 - 3.0) + GAMMA * LAM * a3_3;
    let a3_1 = (1.0 + GAMMA * 3.0 - 2.0) + GAMMA * LAM * a3_2;
    let a3_0 = (1.0 + GAMMA * 2.0 - 1.0) + GAMMA * LAM * a3_1;
    let expected = [
        [a0_0, a0_1, a0_2, a0_3],
        [a1_0, a1_1, a1_2, a1_3],
        [a2_0, a2_1, a2_2, a2_3],
        [a3_0, a3_1, a3_2, a3_3],
    ];

    let dec_d = tensor_from_host(&stream, &dec, &[1, BTB, 16]).unwrap();
    let aux_d = tensor_from_host(&stream, &aux, &[1, BTB, 8]).unwrap();
    let mask_d = tensor_from_host(&stream, &mask, &[1, BTB, 16]).unwrap();
    let tail_d = tensor_from_host(&stream, &tail, &[BB, 4]).unwrap();
    let mut gdec_bin = zeros::<f32>(&stream, &[1, BTB, 16]).unwrap();
    let mut gdec_cat = zeros::<f32>(&stream, &[1, BTB, 16]).unwrap();
    let mut gdec_unmasked = zeros::<f32>(&stream, &[1, BTB, 16]).unwrap();
    let mut stats = zeros::<f32>(&stream, &[BB, 16]).unwrap();

    // SAFETY: shapes match single-chunk `BT = 4`, `BB = 4` contracts for all three kernels.
    unsafe {
        ppo_seq(
            (&mut gdec_bin).partition([1, BTB, 16]),
            (&mut stats).partition([BB, 16]),
            &dec_d,
            &aux_d,
            &tail_d,
            0,
            GAMMA,
            LAM,
            0.2,
            100.0,
            VF_COEF,
            0.0,
            INV_NT,
        )
        .generics(generics!["f32", BB, BT, BTB, 1])
        .sync_on(&stream)
        .unwrap();

        ppo_seq_cat(
            (&mut gdec_cat).partition([1, BTB, 16]),
            (&mut stats).partition([BB, 16]),
            &dec_d,
            &aux_d,
            &mask_d,
            &tail_d,
            0,
            GAMMA,
            LAM,
            0.2,
            100.0,
            VF_COEF,
            0.0,
            INV_NT,
        )
        .generics(generics!["f32", BB, BT, BTB, 1, 2])
        .sync_on(&stream)
        .unwrap();

        ppo_seq_cat_unmasked(
            (&mut gdec_unmasked).partition([1, BTB, 16]),
            (&mut stats).partition([BB, 16]),
            &dec_d,
            &aux_d,
            &tail_d,
            0,
            GAMMA,
            LAM,
            0.2,
            100.0,
            VF_COEF,
            0.0,
            INV_NT,
        )
        .generics(generics!["f32", BB, BT, BTB, 1, 2])
        .sync_on(&stream)
        .unwrap();
    }

    let gb = tensor_to_host(&gdec_bin, &stream).unwrap();
    let gc = tensor_to_host(&gdec_cat, &stream).unwrap();
    let gu = tensor_to_host(&gdec_unmasked, &stream).unwrap();
    // With vf_clip unclipped, g_v = inv_nt * vf_coef * (v - ret) = -inv_nt * vf_coef * adv.
    for (a, exp_row) in expected.iter().enumerate() {
        for (t, &exp) in exp_row.iter().enumerate() {
            let r = ridx(a, t);
            let adv_bin = -gb[r * 16 + 2] / (INV_NT * VF_COEF);
            let adv_cat = -gc[r * 16 + 2] / (INV_NT * VF_COEF);
            let adv_unm = -gu[r * 16 + 2] / (INV_NT * VF_COEF);
            assert!(
                (adv_bin - exp).abs() < 1e-4,
                "ppo_seq (a={a}, t={t}): got adv={adv_bin}, expected {exp}"
            );
            assert!(
                (adv_cat - exp).abs() < 1e-4,
                "ppo_seq_cat (a={a}, t={t}): got adv={adv_cat}, expected {exp}"
            );
            assert!(
                (adv_unm - exp).abs() < 1e-4,
                "ppo_seq_cat_unmasked (a={a}, t={t}): got adv={adv_unm}, expected {exp}"
            );
            for col in 0..16 {
                assert!(
                    (gc[r * 16 + col] - gu[r * 16 + col]).abs() < 1e-6,
                    "unmasked vs masked mismatch at ({r},{col}): {} vs {}",
                    gc[r * 16 + col],
                    gu[r * 16 + col]
                );
            }
        }
    }
}
