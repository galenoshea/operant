//! cuTile kernels for fused gradient reduction, Newton-Schulz Muon updates, and weight snapshots.

#[cutile::module]
mod muon_k {
    use cutile::core::*;

    /// Precision-dispatched Tensor Core `mma`: `TF32 = true` rounds `f32` operands via `ftof(NearestAway)`
    /// for Ampere `tf32` Tensor Cores; `TF32 = false` calls `mma` directly on `bf16`.
    /// Because `TF32` is a `const bool`, cuTile compiles only the taken branch (zero runtime overhead).
    fn mma_acc<E: ElementType, const TF32: bool, const M: i32, const N: i32, const K: i32>(
        lhs: Tile<E, { [M, K] }>,
        rhs: Tile<E, { [K, N] }>,
        acc: Tile<f32, { [M, N] }>,
    ) -> Tile<f32, { [M, N] }> {
        if TF32 {
            let a: Tile<tf32, { [M, K] }> = ftof(lhs, rounding::NearestAway);
            let b: Tile<tf32, { [K, N] }> = ftof(rhs, rounding::NearestAway);
            mma(a, b, acc)
        } else {
            mma(lhs, rhs, acc)
        }
    }

    /// Spill-free rollout step for binary action spaces (`n_act == 2`, honoring `mask[A, 0..2]`):

    /// Parallel gradient reduction (`grid = (8, H / 4, 1)`) supporting `CH = 64` or `CH = 128` (`NC = CH / 64`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn reduce_all_grads<const CH: i32, const NC: i32, const H: i32, const O: i32>(
        g_all_o: &mut Tensor<f32, { [1, 4, H] }>,
        norm_o: &mut Tensor<f32, { [1, 1] }>,
        dwg1_h: &Tensor<f32, { [CH, H, H] }>,
        dwg1_g: &Tensor<f32, { [CH, H, H] }>,
        dwg1_p: &Tensor<f32, { [CH, H, H] }>,
        dwg2_h: &Tensor<f32, { [CH, H, H] }>,
        dwg2_g: &Tensor<f32, { [CH, H, H] }>,
        dwg2_p: &Tensor<f32, { [CH, H, H] }>,
        dwe: &Tensor<f32, { [CH, O, H] }>,
        dwd: &Tensor<f32, { [CH, H, 16] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let m = pid.0;
        let rb = pid.1;
        if m == 7i32 {
            let p = dwd.partition(shape![64, 4, 16]);
            let mut r16: Tile<f32, { [4, 16] }> = constant(0.0f32, shape![4, 16]);
            for c in 0i32..NC {
                let t: Tile<f32, { [64, 4, 16] }> = p.load([c, rb, 0i32]);
                let r: Tile<f32, { [4, 16] }> = reduce_sum(t, 0i32);
                r16 = r16 + r;
                continue;
            }
            let mut pg16 = g_all_o.partition_mut(shape![1, 4, 16]);
            pg16.store(r16.reshape(shape![1, 4, 16]), [0i32, 0i32, 0i32]);
            let z16: Tile<f32, { [1, 4, 16] }> = constant(0.0f32, shape![1, 4, 16]);
            for k in 1i32..(H / 16i32) {
                pg16.store(z16, [0i32, 0i32, k]);
                continue;
            }
            let rsum: Tile<f32, { [4] }> = reduce_sum(r16 * r16, 1i32);
            let ss: Tile<f32, { [] }> = reduce_sum(rsum, 0i32);
            norm_o.store(ss.reshape(shape![1, 1]));
        } else {
            let mut acc: Tile<f32, { [4, H] }> = constant(0.0f32, shape![4, H]);
            if m < 6i32 {
                if m == 0i32 {
                    let p = dwg1_h.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                } else if m == 1i32 {
                    let p = dwg1_g.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                } else if m == 2i32 {
                    let p = dwg1_p.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                } else if m == 3i32 {
                    let p = dwg2_h.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                } else if m == 4i32 {
                    let p = dwg2_g.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                } else {
                    let p = dwg2_p.partition(shape![64, 4, H]);
                    for c in 0i32..NC {
                        let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                        let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                        acc = acc + r;
                        continue;
                    }
                }
            } else if rb < (O / 4i32) {
                let p = dwe.partition(shape![64, 4, H]);
                for c in 0i32..NC {
                    let t: Tile<f32, { [64, 4, H] }> = p.load([c, rb, 0i32]);
                    let r: Tile<f32, { [4, H] }> = reduce_sum(t, 0i32);
                    acc = acc + r;
                    continue;
                }
            }
            g_all_o.store(acc.reshape(shape![1, 4, H]));
            let rsum: Tile<f32, { [4] }> = reduce_sum(acc * acc, 1i32);
            let ss: Tile<f32, { [] }> = reduce_sum(rsum, 0i32);
            norm_o.store(ss.reshape(shape![1, 1]));
        }
    }

    /// Concurrent 4-SM Muon optimizer (`grid = (4, 1, 1)`): global grad clip from `norm_parts[8, RB]` (`RB = H / 4`),
    /// updates all 4 parameter groups (`gru0`, `gru1`, `enc`, `dec`) in parallel with inlined NS constants,
    /// and writes the rollout weight copy `w_shadow` when `TF32 = false`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn muon_step_all<E: ElementType, const TF32: bool, const H: i32, const RB: i32>(
        w_all: &mut Tensor<f32, { [4, H, H] }>,
        m_all: &mut Tensor<f32, { [4, H, H] }>,
        w_shadow: &mut Tensor<E, { [4, H, H] }>,
        g_all: &Tensor<f32, { [8, H, H] }>,
        norm_parts: &Tensor<f32, { [8, RB] }>,
        lr: &Tensor<f32, { [1] }>,
        max_norm: f32,
        scale_gru: f32,
        scale_enc: f32,
        mu: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let sh = shape![H, H];
        let sh3 = shape![1, H, H];

        let np: Tile<f32, { [8, RB] }> = norm_parts.partition(shape![8, RB]).load([0i32, 0i32]);
        let nr: Tile<f32, { [8] }> = reduce_sum(np, 1i32);
        let total_ss: Tile<f32, { [] }> = reduce_sum(nr, 0i32);
        let gnorm_t: Tile<f32, { [] }> = sqrt(total_ss, rounding::NegativeInf, ftz::Disabled);
        let gnorm: f32 = tile_to_scalar(gnorm_t);
        let raw_cf: f32 = max_norm / (gnorm + 1e-6f32);
        let cf: f32 = if raw_cf < 1.0f32 { raw_cf } else { 1.0f32 };

        let lr1: Tile<f32, { [1] }> = lr.partition(shape![1]).load([0i32]);
        let lrs: f32 = tile_to_scalar(lr1.reshape(shape![]));
        let cft: Tile<f32, { [H, H] }> = cf.broadcast(sh);
        let mu_t: Tile<f32, { [H, H] }> = mu.broadcast(sh);
        let eps: Tile<f32, { [H, H] }> = constant(1e-7f32, sh);
        let z: Tile<f32, { [H, H] }> = constant(0.0f32, sh);
        let pg = g_all.partition(sh3);
        let mut pwb = w_shadow.partition_mut(sh3);
        let b0 = scalar_to_tile(0i32);

        if pid.0 < 2i32 {
            let goff = pid.0 * 3i32;
            let g_0: Tile<f32, { [H, H] }> = pg.load([goff, 0i32, 0i32]).reshape(sh) * cft;
            let g_1: Tile<f32, { [H, H] }> = pg.load([goff + 1i32, 0i32, 0i32]).reshape(sh) * cft;
            let g_2: Tile<f32, { [H, H] }> = pg.load([goff + 2i32, 0i32, 0i32]).reshape(sh) * cft;

            let m_all_t: Tile<f32, { [4, H, H] }> = load_tile_mut(m_all);
            let m0: Tile<f32, { [1, H, H] }> = extract(m_all_t, [b0, b0, b0]);
            let m1: Tile<f32, { [1, H, H] }> = extract(m_all_t, [scalar_to_tile(1i32), b0, b0]);
            let m2: Tile<f32, { [1, H, H] }> = extract(m_all_t, [scalar_to_tile(2i32), b0, b0]);
            let mn0: Tile<f32, { [H, H] }> = mu_t * m0.reshape(sh) + g_0;
            let mn1: Tile<f32, { [H, H] }> = mu_t * m1.reshape(sh) + g_1;
            let mn2: Tile<f32, { [H, H] }> = mu_t * m2.reshape(sh) + g_2;
            let u0: Tile<f32, { [H, H] }> = g_0 + mu_t * mn0;
            let u1: Tile<f32, { [H, H] }> = g_1 + mu_t * mn1;
            let u2: Tile<f32, { [H, H] }> = g_2 + mu_t * mn2;

            let mut pmm = m_all.partition_mut(sh3);
            pmm.store(mn0.reshape(sh3), [0i32, 0i32, 0i32]);
            pmm.store(mn1.reshape(sh3), [1i32, 0i32, 0i32]);
            pmm.store(mn2.reshape(sh3), [2i32, 0i32, 0i32]);

            let r0: Tile<f32, { [H] }> = reduce_sum(u0 * u0, 1i32);
            let r1: Tile<f32, { [H] }> = reduce_sum(u1 * u1, 1i32);
            let r2: Tile<f32, { [H] }> = reduce_sum(u2 * u2, 1i32);
            let t0: Tile<f32, { [] }> = reduce_sum(r0, 0i32);
            let t1: Tile<f32, { [] }> = reduce_sum(r1, 0i32);
            let t2: Tile<f32, { [] }> = reduce_sum(r2, 0i32);
            let ss: Tile<f32, { [] }> = t0 + t1 + t2;
            let nrm: Tile<f32, { [] }> = sqrt(ss, rounding::NegativeInf, ftz::Disabled);
            let nrm_s: f32 = tile_to_scalar(nrm);
            let nrm_t: Tile<f32, { [H, H] }> = max_tile(nrm_s.broadcast(sh), eps);
            let mut x0: Tile<f32, { [H, H] }> = u0 / nrm_t;
            let mut x1: Tile<f32, { [H, H] }> = u1 / nrm_t;
            let mut x2: Tile<f32, { [H, H] }> = u2 / nrm_t;

            for s in 0i32..5i32 {
                let ca_s: f32 = if s == 0i32 {
                    4.0848f32
                } else if s == 1i32 {
                    3.9505f32
                } else if s == 2i32 {
                    3.7418f32
                } else if s == 3i32 {
                    2.8769f32
                } else {
                    2.8366f32
                };
                let cb_s: f32 = if s == 0i32 {
                    -6.8946f32
                } else if s == 1i32 {
                    -6.3029f32
                } else if s == 2i32 {
                    -5.5913f32
                } else if s == 3i32 {
                    -3.1427f32
                } else {
                    -3.0525f32
                };
                let cc_s: f32 = if s == 0i32 {
                    2.9270f32
                } else if s == 1i32 {
                    2.6377f32
                } else if s == 2i32 {
                    2.3037f32
                } else if s == 3i32 {
                    1.2046f32
                } else {
                    1.2012f32
                };
                let ca: Tile<f32, { [H, H] }> = ca_s.broadcast(sh);
                let cb: Tile<f32, { [H, H] }> = cb_s.broadcast(sh);
                let cc: Tile<f32, { [H, H] }> = cc_s.broadcast(sh);

                let x0_e: Tile<E, { [H, H] }> = convert_tile(x0);
                let x1_e: Tile<E, { [H, H] }> = convert_tile(x1);
                let x2_e: Tile<E, { [H, H] }> = convert_tile(x2);
                let g0: Tile<f32, { [H, H] }> =
                    mma_acc::<E, TF32, H, H, H>(x0_e, x0_e.transpose(), z);
                let g1: Tile<f32, { [H, H] }> =
                    mma_acc::<E, TF32, H, H, H>(x1_e, x1_e.transpose(), g0);
                let am: Tile<f32, { [H, H] }> =
                    mma_acc::<E, TF32, H, H, H>(x2_e, x2_e.transpose(), g1);
                let am_e: Tile<E, { [H, H] }> = convert_tile(am);
                let sq: Tile<f32, { [H, H] }> = mma_acc::<E, TF32, H, H, H>(am_e, am_e, z);
                let bm_e: Tile<E, { [H, H] }> = convert_tile(am * cb + sq * cc);
                x0 = x0 * ca + mma_acc::<E, TF32, H, H, H>(bm_e, x0_e, z);
                x1 = x1 * ca + mma_acc::<E, TF32, H, H, H>(bm_e, x1_e, z);
                x2 = x2 * ca + mma_acc::<E, TF32, H, H, H>(bm_e, x2_e, z);
                continue;
            }

            let step: Tile<f32, { [H, H] }> = (lrs * scale_gru).broadcast(sh);
            let w_all_t: Tile<f32, { [4, H, H] }> = load_tile_mut(w_all);
            let w0: Tile<f32, { [1, H, H] }> = extract(w_all_t, [b0, b0, b0]);
            let w1: Tile<f32, { [1, H, H] }> = extract(w_all_t, [scalar_to_tile(1i32), b0, b0]);
            let w2: Tile<f32, { [1, H, H] }> = extract(w_all_t, [scalar_to_tile(2i32), b0, b0]);
            let wn0: Tile<f32, { [H, H] }> = w0.reshape(sh) - step * x0;
            let wn1: Tile<f32, { [H, H] }> = w1.reshape(sh) - step * x1;
            let wn2: Tile<f32, { [H, H] }> = w2.reshape(sh) - step * x2;
            let mut pwm = w_all.partition_mut(sh3);
            pwm.store(wn0.reshape(sh3), [0i32, 0i32, 0i32]);
            pwm.store(wn1.reshape(sh3), [1i32, 0i32, 0i32]);
            pwm.store(wn2.reshape(sh3), [2i32, 0i32, 0i32]);
            if TF32 {
            } else {
                let wb0: Tile<E, { [H, H] }> = convert_tile(wn0);
                let wb1: Tile<E, { [H, H] }> = convert_tile(wn1);
                let wb2: Tile<E, { [H, H] }> = convert_tile(wn2);
                pwb.store(wb0.reshape(sh3), [0i32, 0i32, 0i32]);
                pwb.store(wb1.reshape(sh3), [1i32, 0i32, 0i32]);
                pwb.store(wb2.reshape(sh3), [2i32, 0i32, 0i32]);
            }
        } else {
            let g_idx = if pid.0 == 2i32 { 6i32 } else { 7i32 };
            let scale = if pid.0 == 2i32 { scale_enc } else { 1.0f32 };
            let g_0: Tile<f32, { [H, H] }> = pg.load([g_idx, 0i32, 0i32]).reshape(sh) * cft;
            let m_all_t: Tile<f32, { [4, H, H] }> = load_tile_mut(m_all);
            let m0: Tile<f32, { [1, H, H] }> = extract(m_all_t, [b0, b0, b0]);
            let mn0: Tile<f32, { [H, H] }> = mu_t * m0.reshape(sh) + g_0;
            let u0: Tile<f32, { [H, H] }> = g_0 + mu_t * mn0;
            let mut pmm = m_all.partition_mut(sh3);
            pmm.store(mn0.reshape(sh3), [0i32, 0i32, 0i32]);

            let r0: Tile<f32, { [H] }> = reduce_sum(u0 * u0, 1i32);
            let ss: Tile<f32, { [] }> = reduce_sum(r0, 0i32);
            let nrm: Tile<f32, { [] }> = sqrt(ss, rounding::NegativeInf, ftz::Disabled);
            let nrm_s: f32 = tile_to_scalar(nrm);
            let nrm_t: Tile<f32, { [H, H] }> = max_tile(nrm_s.broadcast(sh), eps);
            let mut x0: Tile<f32, { [H, H] }> = u0 / nrm_t;

            for s in 0i32..5i32 {
                let ca_s: f32 = if s == 0i32 {
                    4.0848f32
                } else if s == 1i32 {
                    3.9505f32
                } else if s == 2i32 {
                    3.7418f32
                } else if s == 3i32 {
                    2.8769f32
                } else {
                    2.8366f32
                };
                let cb_s: f32 = if s == 0i32 {
                    -6.8946f32
                } else if s == 1i32 {
                    -6.3029f32
                } else if s == 2i32 {
                    -5.5913f32
                } else if s == 3i32 {
                    -3.1427f32
                } else {
                    -3.0525f32
                };
                let cc_s: f32 = if s == 0i32 {
                    2.9270f32
                } else if s == 1i32 {
                    2.6377f32
                } else if s == 2i32 {
                    2.3037f32
                } else if s == 3i32 {
                    1.2046f32
                } else {
                    1.2012f32
                };
                let ca: Tile<f32, { [H, H] }> = ca_s.broadcast(sh);
                let cb: Tile<f32, { [H, H] }> = cb_s.broadcast(sh);
                let cc: Tile<f32, { [H, H] }> = cc_s.broadcast(sh);
                let x0_e: Tile<E, { [H, H] }> = convert_tile(x0);
                let am: Tile<f32, { [H, H] }> =
                    mma_acc::<E, TF32, H, H, H>(x0_e, x0_e.transpose(), z);
                let am_e: Tile<E, { [H, H] }> = convert_tile(am);
                let sq: Tile<f32, { [H, H] }> = mma_acc::<E, TF32, H, H, H>(am_e, am_e, z);
                let bm_e: Tile<E, { [H, H] }> = convert_tile(am * cb + sq * cc);
                x0 = x0 * ca + mma_acc::<E, TF32, H, H, H>(bm_e, x0_e, z);
                continue;
            }

            let step: Tile<f32, { [H, H] }> = (lrs * scale).broadcast(sh);
            let w_all_t: Tile<f32, { [4, H, H] }> = load_tile_mut(w_all);
            let w0: Tile<f32, { [1, H, H] }> = extract(w_all_t, [b0, b0, b0]);
            let wn0: Tile<f32, { [H, H] }> = w0.reshape(sh) - step * x0;
            let mut pwm = w_all.partition_mut(sh3);
            pwm.store(wn0.reshape(sh3), [0i32, 0i32, 0i32]);
            if TF32 {
            } else {
                let wb0: Tile<E, { [H, H] }> = convert_tile(wn0);
                pwb.store(wb0.reshape(sh3), [0i32, 0i32, 0i32]);
            }
        }
    }

    /// Single-launch copy of all packed weights (`[16, H, H]`) for async actor snapshot.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn copy_w_all<E: ElementType, const H: i32>(
        out: &mut Tensor<E, { [1, H, H] }>,
        src: &Tensor<E, { [16, H, H] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<E, { [1, H, H] }> = src.partition(shape![1, H, H]).load([pid.0, 0i32, 0i32]);
        out.store(t);
    }
}

pub use muon_k::*;
