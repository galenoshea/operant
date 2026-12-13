//! Host `f64` reference check of `reduce_all_grads` + `muon_step_all` (global gradient norm clip,
//! Nesterov momentum, 5-step polar-express Newton-Schulz, zero-padded regions, and `bf16` shadow refresh).
#[path = "support/cuda.rs"]
mod cuda;

use cutile::core::bf16;
use cutile::prelude::*;
use operant::kernels::{muon_step_all, reduce_all_grads};
use operant::{CudaContext, tensor_from_host, tensor_to_host, zeros};

const H: usize = 32;
const CH: usize = 64;
const NS_COEFFS: [(f64, f64, f64); 5] = [
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
];

fn rnd(n: usize, seed: u32) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((s >> 8) as f64 / 16_777_216.0) - 0.5) * 0.4
        })
        .collect()
}

fn matmul(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = a[i * c + j];
        }
    }
    out
}

/// 5-step polar-express Newton-Schulz on a matrix `[r, c]` with `r <= c` (or zero-padded `[H, H]`).
fn ns_host(u: &[f64], r: usize, c: usize) -> Vec<f64> {
    let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-7);
    let mut x: Vec<f64> = u.iter().map(|v| v / norm).collect();
    for (ca, cb, cc) in NS_COEFFS {
        let a = matmul(&x, &transpose(&x, r, c), r, r, c);
        let a2 = matmul(&a, &a, r, r, r);
        let b: Vec<f64> = a.iter().zip(&a2).map(|(x, y)| cb * x + cc * y).collect();
        let bx = matmul(&b, &x, r, c, r);
        x = x.iter().zip(&bx).map(|(xi, bi)| ca * xi + bi).collect();
    }
    x
}

fn check_muon<E: cuda_core::DType + cuda_core::DeviceCopy + Send>(
    dtype: &str,
    tf32: &str,
    tol_scale: f64,
    check_shadow: impl Fn(&[E], &[f32]),
) {
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    let (lr, mu, max_norm, scale_gru, scale_enc) = (
        0.05_f64,
        0.942_691_f64,
        0.5_f64,
        3.0_f64.sqrt(),
        8.0_f64.sqrt(),
    );

    // Build per-chunk partials (`CH = 64`): 6 GRU [CH, H, H], enc [CH, 16, H] (rows 0..4 valid), dec [CH, H, 16] (cols 0..3 valid).
    let make_gru =
        |seed: u32| -> Vec<f32> { rnd(CH * H * H, seed).iter().map(|&v| v as f32).collect() };
    let d1h_h = make_gru(10);
    let d1g_h = make_gru(20);
    let d1p_h = make_gru(30);
    let d2h_h = make_gru(40);
    let d2g_h = make_gru(50);
    let d2p_h = make_gru(60);

    let mut dwe_h = vec![0.0_f32; CH * 16 * H];
    let dwe_r = rnd(CH * 16 * H, 70);
    for ch in 0..CH {
        for r in 0..4 {
            for j in 0..H {
                let i = (ch * 16 + r) * H + j;
                dwe_h[i] = dwe_r[i] as f32;
            }
        }
    }
    let mut dwd_h = vec![0.0_f32; CH * H * 16];
    let dwd_r = rnd(CH * H * 16, 80);
    for ch in 0..CH {
        for r in 0..H {
            for j in 0..3 {
                let i = (ch * H + r) * 16 + j;
                dwd_h[i] = dwd_r[i] as f32;
            }
        }
    }

    // Initial w_all and m_all in [16, H, H] with zeros on all padded rows/cols/slots.
    let mut w0 = vec![0.0_f32; 16 * H * H];
    let mut m0 = vec![0.0_f32; 16 * H * H];
    let wr = rnd(16 * H * H, 90);
    let mr = rnd(16 * H * H, 100);
    for s in [0, 1, 2, 4, 5, 6] {
        for r in 0..H {
            for j in 0..H {
                let i = (s * H + r) * H + j;
                w0[i] = wr[i] as f32;
                m0[i] = mr[i] as f32;
            }
        }
    }
    for r in 0..4 {
        for j in 0..H {
            let i = (8 * H + r) * H + j;
            w0[i] = wr[i] as f32;
            m0[i] = mr[i] as f32;
        }
    }
    for r in 0..H {
        for j in 0..3 {
            let i = (12 * H + r) * H + j;
            w0[i] = wr[i] as f32;
            m0[i] = mr[i] as f32;
        }
    }

    let d1h = tensor_from_host(&stream, &d1h_h, &[CH, H, H]).unwrap();
    let d1g = tensor_from_host(&stream, &d1g_h, &[CH, H, H]).unwrap();
    let d1p = tensor_from_host(&stream, &d1p_h, &[CH, H, H]).unwrap();
    let d2h = tensor_from_host(&stream, &d2h_h, &[CH, H, H]).unwrap();
    let d2g = tensor_from_host(&stream, &d2g_h, &[CH, H, H]).unwrap();
    let d2p = tensor_from_host(&stream, &d2p_h, &[CH, H, H]).unwrap();
    let dwe = tensor_from_host(&stream, &dwe_h, &[CH, 16, H]).unwrap();
    let dwd = tensor_from_host(&stream, &dwd_h, &[CH, H, 16]).unwrap();

    let mut g_all = zeros::<f32>(&stream, &[8, H, H]).unwrap();
    let mut norm_parts = zeros::<f32>(&stream, &[8, 8]).unwrap();
    let mut w_all = tensor_from_host(&stream, &w0, &[16, H, H]).unwrap();
    let mut m_all = tensor_from_host(&stream, &m0, &[16, H, H]).unwrap();
    let mut w_shadow: cutile::tensor::Tensor<E> = zeros(&stream, &[16, H, H]).unwrap();
    let lr_t = tensor_from_host(&stream, &[lr as f32], &[1]).unwrap();

    // SAFETY: shapes match kernel partition contracts (`CH = 64`, `NC = 1`, `H = 32`).
    unsafe {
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
        .generics(vec![CH.to_string(), "1".into(), H.to_string(), "16".into()])
        .sync_on(&stream)
        .unwrap();

        muon_step_all(
            (&mut w_all).partition([4, H, H]),
            (&mut m_all).partition([4, H, H]),
            (&mut w_shadow).partition([4, H, H]),
            &g_all,
            &norm_parts,
            &lr_t,
            max_norm as f32,
            scale_gru as f32,
            scale_enc as f32,
            mu as f32,
        )
        .generics(vec![
            dtype.into(),
            tf32.into(),
            H.to_string(),
            (H / 4).to_string(),
        ])
        .sync_on(&stream)
        .unwrap();
    }

    let got_w = tensor_to_host(&w_all, &stream).unwrap();
    let got_m = tensor_to_host(&m_all, &stream).unwrap();
    let got_sh = tensor_to_host(&w_shadow, &stream).unwrap();

    // Host reference: reduce all 8 gradient matrices into [8, H, H], clip globally, run Muon.
    let mut g_ref = vec![0.0_f64; 8 * H * H];
    let gru_src = [&d1h_h, &d1g_h, &d1p_h, &d2h_h, &d2g_h, &d2p_h];
    for (m, src) in gru_src.iter().enumerate() {
        for ch in 0..CH {
            for k in 0..H * H {
                g_ref[m * H * H + k] += f64::from(src[ch * H * H + k]);
            }
        }
    }
    for ch in 0..CH {
        for r in 0..16 {
            for j in 0..H {
                g_ref[(6 * H + r) * H + j] += f64::from(dwe_h[(ch * 16 + r) * H + j]);
            }
        }
        for r in 0..H {
            for j in 0..16 {
                g_ref[(7 * H + r) * H + j] += f64::from(dwd_h[(ch * H + r) * 16 + j]);
            }
        }
    }
    let gnorm = g_ref.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cf = (max_norm / (gnorm + 1e-6)).min(1.0);
    assert!(
        cf < 1.0,
        "test expects global grad clip to be active (cf={cf})"
    );

    // Check GRU1 (slots 0..3) and GRU2 (slots 4..7): joint 32x96 orthogonalization.
    for layer in 0..2 {
        let mut u_cat = vec![0.0_f64; H * 3 * H];
        let mut m_exp = vec![0.0_f64; 3 * H * H];
        for p in 0..3 {
            let ws = layer * 4 + p;
            let gs = layer * 3 + p;
            for r in 0..H {
                for j in 0..H {
                    let g = g_ref[(gs * H + r) * H + j] * cf;
                    let m_new = mu * f64::from(m0[(ws * H + r) * H + j]) + g;
                    m_exp[(p * H + r) * H + j] = m_new;
                    u_cat[r * (3 * H) + p * H + j] = g + mu * m_new;
                }
            }
        }
        let x_cat = ns_host(&u_cat, H, 3 * H);
        let mut worst = 0.0_f64;
        for p in 0..3 {
            let ws = layer * 4 + p;
            for r in 0..H {
                for j in 0..H {
                    let wi = (ws * H + r) * H + j;
                    let want_w =
                        f64::from(w0[wi]) - lr * scale_gru * x_cat[r * (3 * H) + p * H + j];
                    worst = worst.max((f64::from(got_w[wi]) - want_w).abs());
                    worst = worst.max((f64::from(got_m[wi]) - m_exp[(p * H + r) * H + j]).abs());
                }
            }
        }
        assert!(worst < tol_scale, "{dtype} gru{layer}: worst err {worst}");
    }

    // Check encoder (slot 8, rows 0..4 valid) and decoder (slot 12, cols 0..3 valid).
    for (name, ws, gs, scale, vr, vc) in [
        ("enc", 8usize, 6usize, scale_enc, 4usize, H),
        ("dec", 12usize, 7usize, 1.0, H, 3usize),
    ] {
        let mut u = vec![0.0_f64; H * H];
        let mut m_exp = vec![0.0_f64; H * H];
        for r in 0..H {
            for j in 0..H {
                let g = g_ref[(gs * H + r) * H + j] * cf;
                let m_new = mu * f64::from(m0[(ws * H + r) * H + j]) + g;
                m_exp[r * H + j] = m_new;
                u[r * H + j] = g + mu * m_new;
            }
        }
        let x = ns_host(&u, H, H);
        let mut worst = 0.0_f64;
        for r in 0..H {
            for j in 0..H {
                let wi = (ws * H + r) * H + j;
                if r >= vr || j >= vc {
                    assert_eq!(
                        got_w[wi], 0.0,
                        "{dtype} {name}: padded weight changed at ({r},{j})"
                    );
                } else {
                    let want_w = f64::from(w0[wi]) - lr * scale * x[r * H + j];
                    worst = worst.max((f64::from(got_w[wi]) - want_w).abs());
                    worst = worst.max((f64::from(got_m[wi]) - m_exp[r * H + j]).abs());
                }
            }
        }
        assert!(worst < tol_scale, "{dtype} {name}: worst err {worst}");
    }

    check_shadow(&got_sh, &got_w);
}

#[test]
fn muon_f32_matches_host_reference() {
    if !cuda::gpu_available("muon_f32_matches_host_reference") {
        return;
    }
    check_muon::<f32>("f32", "true", 2e-3, |_, _| {});
}

#[test]
fn muon_bf16_matches_host_reference_and_updates_shadow() {
    if !cuda::gpu_available("muon_bf16_matches_host_reference_and_updates_shadow") {
        return;
    }
    check_muon::<bf16>("bf16", "false", 1.5e-2, |sh, w| {
        for s in [0, 1, 2, 4, 5, 6, 8, 12] {
            for k in 0..H * H {
                let i = s * H * H + k;
                assert_eq!(
                    sh[i].to_bits(),
                    bf16::from_f32(w[i]).to_bits(),
                    "bf16 shadow mismatch at slot {s} idx {k}"
                );
            }
        }
    });
}
