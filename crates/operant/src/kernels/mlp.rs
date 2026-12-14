//! cuTile kernels for the 2-layer feedforward SiLU MLP policy and per-matrix Muon updates.

#[cutile::module]
mod mlp_k {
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

    fn mlp_decode<E: ElementType, const TF32: bool, const BM: i32, const H: i32, const O: i32>(
        obs: &Tensor<f32, { [-1, O] }>,
        w1: &Tensor<E, { [O, H] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
        rb: i32,
    ) -> Tile<f32, { [BM, 16] }> {
        let o_f: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let o_e: Tile<E, { [BM, O] }> = convert_tile(o_f);
        let w1_t: Tile<E, { [O, H] }> = w1.partition(shape![O, H]).load([0i32, 0i32]);
        let w2_t: Tile<E, { [H, H] }> = w2.partition(shape![H, H]).load([0i32, 0i32]);
        let w3_t: Tile<E, { [H, 16] }> = w3.partition(shape![H, 16]).load([0i32, 0i32]);
        let zh: Tile<f32, { [BM, H] }> = constant(0.0f32, shape![BM, H]);
        let oneh: Tile<f32, { [BM, H] }> = constant(1.0f32, shape![BM, H]);
        let nlh: Tile<f32, { [BM, H] }> = constant(-1.442_695f32, shape![BM, H]);
        let zd: Tile<f32, { [BM, 16] }> = constant(0.0f32, shape![BM, 16]);

        let z1: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, O>(o_e, w1_t, zh);
        let a1: Tile<E, { [BM, H] }> = convert_tile(z1 / (oneh + exp2(z1 * nlh, ftz::Enabled)));
        let z2: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(a1, w2_t, zh);
        let a2: Tile<E, { [BM, H] }> = convert_tile(z2 / (oneh + exp2(z2 * nlh, ftz::Enabled)));
        mma_acc::<E, TF32, BM, 16, H>(a2, w3_t, zd)
    }

    /// Infer the current observation and, only for blocks with a timeout, the preceding successor.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_infer_with_final<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const VALUE: i32,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        aux: &mut Tensor<f32, { [BG, TB, 8] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        final_obs: &Tensor<f32, { [-1, O] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        w1: &Tensor<E, { [O, H] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
        row_b0: i32,
        previous: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let flags = shape![BM, 1];
        let tm = term.partition(flags).load([rb, 0i32]);
        let tr = trunc.partition(flags).load([rb, 0i32]);
        let cutoff: Tile<f32, { [BM] }> = (tr - tm).reshape(shape![BM]);
        let active: Tile<f32, { [] }> = reduce_max(cutoff, 0i32);
        let active: f32 = tile_to_scalar(active);
        if active > 0.0f32 {
            let d = mlp_decode::<E, TF32, BM, H, O>(final_obs, w1, w2, w3, rb);
            let v: Tile<f32, { [BM, 1] }> =
                extract(d, [scalar_to_tile(0i32), scalar_to_tile(VALUE)]);
            aux.partition_mut(shape![BG, B, 1])
                .store(v.reshape(shape![BG, B, 1]), [0i32, previous, 6i32]);
        }
        dec_out.store(mlp_decode::<E, TF32, BM, H, O>(obs, w1, w2, w3, rb));
    }

    /// Single-step 2-layer SiLU MLP inference (`obs [A, O] -> dec [A, 16]`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_infer<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
        const FINAL: bool,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        w1: &Tensor<E, { [O, H] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
        row_b0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let active: bool = if FINAL {
            let flags = shape![BM, 1];
            let term = term.partition(flags).load([row_b0 + pid.0, 0i32]);
            let trunc = trunc.partition(flags).load([row_b0 + pid.0, 0i32]);
            let cutoff = trunc - term;
            let cutoff_rows: Tile<f32, { [BM] }> = cutoff.reshape(shape![BM]);
            let active: Tile<f32, { [] }> = reduce_max(cutoff_rows, 0i32);
            let active: f32 = tile_to_scalar(active);
            active > 0.0f32
        } else {
            true
        };
        if active {
            dec_out.store(mlp_decode::<E, TF32, BM, H, O>(
                obs,
                w1,
                w2,
                w3,
                row_b0 + pid.0,
            ));
        }
    }

    /// Fused 2-layer SiLU MLP forward (`grid = (NB, 1, 1)`, `R = min(TB, 128)`, `NR = TB / R`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_fwd<
        E: ElementType,
        const TF32: bool,
        const TB: i32,
        const R: i32,
        const NR: i32,
        const H: i32,
        const O: i32,
    >(
        z1_o: &mut Tensor<E, { [1, TB, H] }>,
        z2_o: &mut Tensor<E, { [1, TB, H] }>,
        dec_o: &mut Tensor<f32, { [1, TB, 16] }>,
        obs: &Tensor<E, { [-1, TB, O] }>,
        w1: &Tensor<E, { [O, H] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
        a0b: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let w1_t: Tile<E, { [O, H] }> = w1.partition(shape![O, H]).load([0i32, 0i32]);
        let w2_t: Tile<E, { [H, H] }> = w2.partition(shape![H, H]).load([0i32, 0i32]);
        let w3_t: Tile<E, { [H, 16] }> = w3.partition(shape![H, 16]).load([0i32, 0i32]);
        let po = obs.partition(shape![1, R, O]);
        let mut pz1 = z1_o.partition_mut(shape![1, R, H]);
        let mut pz2 = z2_o.partition_mut(shape![1, R, H]);
        let mut pd = dec_o.partition_mut(shape![1, R, 16]);
        let zh: Tile<f32, { [R, H] }> = constant(0.0f32, shape![R, H]);
        let oneh: Tile<f32, { [R, H] }> = constant(1.0f32, shape![R, H]);
        let nlh: Tile<f32, { [R, H] }> = constant(-1.442_695f32, shape![R, H]);
        let zd: Tile<f32, { [R, 16] }> = constant(0.0f32, shape![R, 16]);

        for r in 0i32..NR {
            let o_e: Tile<E, { [R, O] }> = po.load([a0b + pid.0, r, 0i32]).reshape(shape![R, O]);
            let z1: Tile<f32, { [R, H] }> = mma_acc::<E, TF32, R, H, O>(o_e, w1_t, zh);
            let z1_e: Tile<E, { [R, H] }> = convert_tile(z1);
            pz1.store(z1_e.reshape(shape![1, R, H]), [0i32, r, 0i32]);
            let a1: Tile<E, { [R, H] }> = convert_tile(z1 / (oneh + exp2(z1 * nlh, ftz::Enabled)));
            let z2: Tile<f32, { [R, H] }> = mma_acc::<E, TF32, R, H, H>(a1, w2_t, zh);
            let z2_e: Tile<E, { [R, H] }> = convert_tile(z2);
            pz2.store(z2_e.reshape(shape![1, R, H]), [0i32, r, 0i32]);
            let a2: Tile<E, { [R, H] }> = convert_tile(z2 / (oneh + exp2(z2 * nlh, ftz::Enabled)));
            let d: Tile<f32, { [R, 16] }> = mma_acc::<E, TF32, R, 16, H>(a2, w3_t, zd);
            pd.store(d.reshape(shape![1, R, 16]), [0i32, r, 0i32]);
            continue;
        }
    }

    /// Fused 2-layer SiLU MLP backward + weight-gradient partials (`grid = (CH, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_bwd<
        E: ElementType,
        const TF32: bool,
        const TB: i32,
        const R: i32,
        const NR: i32,
        const H: i32,
        const O: i32,
        const NI: i32,
    >(
        dw1_o: &mut Tensor<f32, { [1, O, H] }>,
        dw2_o: &mut Tensor<f32, { [1, H, H] }>,
        dw3_o: &mut Tensor<f32, { [1, H, 16] }>,
        gdec: &Tensor<E, { [-1, TB, 16] }>,
        z1_buf: &Tensor<E, { [-1, TB, H] }>,
        z2_buf: &Tensor<E, { [-1, TB, H] }>,
        obs: &Tensor<E, { [-1, TB, O] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
        a0b: i32,
        obs_dim: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let w2t: Tile<E, { [H, H] }> = w2.partition(shape![H, H]).load([0i32, 0i32]).transpose();
        let w3t: Tile<E, { [16, H] }> = w3.partition(shape![H, 16]).load([0i32, 0i32]).transpose();
        let pg = gdec.partition(shape![1, R, 16]);
        let pz1 = z1_buf.partition(shape![1, R, H]);
        let pz2 = z2_buf.partition(shape![1, R, H]);
        let po = obs.partition(shape![1, R, O]);

        let zh: Tile<f32, { [R, H] }> = constant(0.0f32, shape![R, H]);
        let oneh: Tile<f32, { [R, H] }> = constant(1.0f32, shape![R, H]);
        let nlh: Tile<f32, { [R, H] }> = constant(-1.442_695f32, shape![R, H]);
        let mut acc1: Tile<f32, { [O, H] }> = constant(0.0f32, shape![O, H]);
        let mut acc2: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc3: Tile<f32, { [H, 16] }> = constant(0.0f32, shape![H, 16]);

        for i in 0i32..NI {
            let idx = pid.0 * NI + i;
            for r in 0i32..NR {
                let g: Tile<E, { [R, 16] }> = pg.load([idx, r, 0i32]).reshape(shape![R, 16]);
                let z2_e: Tile<E, { [R, H] }> = pz2.load([idx, r, 0i32]).reshape(shape![R, H]);
                let z2_f: Tile<f32, { [R, H] }> = convert_tile(z2_e);
                let s2: Tile<f32, { [R, H] }> = oneh / (oneh + exp2(z2_f * nlh, ftz::Enabled));
                let a2: Tile<E, { [R, H] }> = convert_tile(z2_f * s2);
                acc3 = mma_acc::<E, TF32, H, 16, R>(a2.transpose(), g, acc3);

                let ga2: Tile<f32, { [R, H] }> = mma_acc::<E, TF32, R, H, 16>(g, w3t, zh);
                let gz2: Tile<E, { [R, H] }> = convert_tile(ga2 * s2 * (oneh + z2_f * (oneh - s2)));

                let z1_e: Tile<E, { [R, H] }> = pz1.load([idx, r, 0i32]).reshape(shape![R, H]);
                let z1_f: Tile<f32, { [R, H] }> = convert_tile(z1_e);
                let s1: Tile<f32, { [R, H] }> = oneh / (oneh + exp2(z1_f * nlh, ftz::Enabled));
                let a1: Tile<E, { [R, H] }> = convert_tile(z1_f * s1);
                acc2 = mma_acc::<E, TF32, H, H, R>(a1.transpose(), gz2, acc2);

                let ga1: Tile<f32, { [R, H] }> = mma_acc::<E, TF32, R, H, H>(gz2, w2t, zh);
                let gz1: Tile<E, { [R, H] }> = convert_tile(ga1 * s1 * (oneh + z1_f * (oneh - s1)));
                let o_e: Tile<E, { [R, O] }> = po.load([a0b + idx, r, 0i32]).reshape(shape![R, O]);
                acc1 = mma_acc::<E, TF32, O, H, R>(o_e.transpose(), gz1, acc1);
                continue;
            }
            continue;
        }
        let kid: Tile<i32, { [O] }> = iota(shape![O]);
        let odim: Tile<i32, { [O] }> = obs_dim.broadcast(shape![O]);
        let one_o: Tile<f32, { [O] }> = constant(1.0f32, shape![O]);
        let zero_o: Tile<f32, { [O] }> = constant(0.0f32, shape![O]);
        let keep1: Tile<f32, { [O] }> = select(lt_tile(kid, odim), one_o, zero_o);
        let keep: Tile<f32, { [O, H] }> = keep1.reshape(shape![O, 1]).broadcast(shape![O, H]);
        dw1_o.store((acc1 * keep).reshape(shape![1, O, H]));
        dw2_o.store(acc2.reshape(shape![1, H, H]));
        dw3_o.store(acc3.reshape(shape![1, H, 16]));
    }

    /// Reduces `[CH, M, N]` gradient partials into `[M, N]` and `[M / 4]` squared-norm partials (`grid = (M / 4, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_reduce_mat<const CH: i32, const NC: i32, const M: i32, const N: i32>(
        g_o: &mut Tensor<f32, { [4, N] }>,
        norm_o: &mut Tensor<f32, { [1] }>,
        dw: &Tensor<f32, { [CH, M, N] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let p = dw.partition(shape![64, 4, N]);
        let mut acc: Tile<f32, { [4, N] }> = constant(0.0f32, shape![4, N]);
        for c in 0i32..NC {
            let t: Tile<f32, { [64, 4, N] }> = p.load([c, pid.0, 0i32]);
            let r: Tile<f32, { [4, N] }> = reduce_sum(t, 0i32);
            acc = acc + r;
            continue;
        }
        g_o.store(acc);
        let rsum: Tile<f32, { [4] }> = reduce_sum(acc * acc, 1i32);
        let ss: Tile<f32, { [] }> = reduce_sum(rsum, 0i32);
        norm_o.store(ss.reshape(shape![1]));
    }

    /// Single-matrix Muon step (`grid = (1, 1, 1)`) using global norm summed over 3 layer norm vectors.
    /// When `TALL = true` (`M > N`), runs Newton-Schulz on `X^T X` (`[N, N]`); otherwise on `X X^T` (`[M, M]`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_muon_mat<
        E: ElementType,
        const TF32: bool,
        const M: i32,
        const N: i32,
        const N1: i32,
        const N2: i32,
        const N3: i32,
        const TALL: bool,
    >(
        w: &mut Tensor<f32, { [M, N] }>,
        m: &mut Tensor<f32, { [M, N] }>,
        w_shadow: &mut Tensor<E, { [M, N] }>,
        g: &Tensor<f32, { [M, N] }>,
        norm1: &Tensor<f32, { [N1] }>,
        norm2: &Tensor<f32, { [N2] }>,
        norm3: &Tensor<f32, { [N3] }>,
        lr: &Tensor<f32, { [1] }>,
        max_norm: f32,
        scale: f32,
        mu: f32,
    ) {
        let n1_t: Tile<f32, { [N1] }> = norm1.partition(shape![N1]).load([0i32]);
        let n2_t: Tile<f32, { [N2] }> = norm2.partition(shape![N2]).load([0i32]);
        let n3_t: Tile<f32, { [N3] }> = norm3.partition(shape![N3]).load([0i32]);
        let s1: Tile<f32, { [] }> = reduce_sum(n1_t, 0i32);
        let s2: Tile<f32, { [] }> = reduce_sum(n2_t, 0i32);
        let s3: Tile<f32, { [] }> = reduce_sum(n3_t, 0i32);
        let total_ss: Tile<f32, { [] }> = s1 + s2 + s3;
        let gnorm_t: Tile<f32, { [] }> = sqrt(total_ss, rounding::NegativeInf, ftz::Disabled);
        let gnorm: f32 = tile_to_scalar(gnorm_t);
        let raw_cf: f32 = max_norm / (gnorm + 1e-6f32);
        let cf: f32 = if raw_cf < 1.0f32 { raw_cf } else { 1.0f32 };
        let lr1: Tile<f32, { [1] }> = lr.partition(shape![1]).load([0i32]);
        let lrs: f32 = tile_to_scalar(lr1.reshape(shape![]));

        let sh = shape![M, N];
        let g_t: Tile<f32, { [M, N] }> = g.partition(sh).load([0i32, 0i32]) * cf.broadcast(sh);
        let m_old: Tile<f32, { [M, N] }> = load_tile_mut(m);
        let mu_t: Tile<f32, { [M, N] }> = mu.broadcast(sh);
        let m_new: Tile<f32, { [M, N] }> = mu_t * m_old + g_t;
        let u: Tile<f32, { [M, N] }> = g_t + mu_t * m_new;
        m.store(m_new);

        let rsum: Tile<f32, { [M] }> = reduce_sum(u * u, 1i32);
        let ss: Tile<f32, { [] }> = reduce_sum(rsum, 0i32);
        let nrm_t: Tile<f32, { [] }> = sqrt(ss, rounding::NegativeInf, ftz::Disabled);
        let nrm_s: f32 = tile_to_scalar(nrm_t);
        let eps: Tile<f32, { [M, N] }> = constant(1e-7f32, sh);
        let mut x: Tile<f32, { [M, N] }> = u / max_tile(nrm_s.broadcast(sh), eps);
        let zmn: Tile<f32, { [M, N] }> = constant(0.0f32, sh);
        let zm: Tile<f32, { [M, M] }> = constant(0.0f32, shape![M, M]);
        let zn: Tile<f32, { [N, N] }> = constant(0.0f32, shape![N, N]);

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
            let ca: Tile<f32, { [M, N] }> = ca_s.broadcast(sh);
            let x_e: Tile<E, { [M, N] }> = convert_tile(x);
            if TALL {
                let am: Tile<f32, { [N, N] }> =
                    mma_acc::<E, TF32, N, N, M>(x_e.transpose(), x_e, zn);
                let am_e: Tile<E, { [N, N] }> = convert_tile(am);
                let sq: Tile<f32, { [N, N] }> = mma_acc::<E, TF32, N, N, N>(am_e, am_e, zn);
                let bm_e: Tile<E, { [N, N] }> = convert_tile(
                    am * cb_s.broadcast(shape![N, N]) + sq * cc_s.broadcast(shape![N, N]),
                );
                x = x * ca + mma_acc::<E, TF32, M, N, N>(x_e, bm_e, zmn);
            } else {
                let am: Tile<f32, { [M, M] }> =
                    mma_acc::<E, TF32, M, M, N>(x_e, x_e.transpose(), zm);
                let am_e: Tile<E, { [M, M] }> = convert_tile(am);
                let sq: Tile<f32, { [M, M] }> = mma_acc::<E, TF32, M, M, M>(am_e, am_e, zm);
                let bm_e: Tile<E, { [M, M] }> = convert_tile(
                    am * cb_s.broadcast(shape![M, M]) + sq * cc_s.broadcast(shape![M, M]),
                );
                x = x * ca + mma_acc::<E, TF32, M, N, M>(bm_e, x_e, zmn);
            }
            continue;
        }

        let w_old: Tile<f32, { [M, N] }> = load_tile_mut(w);
        let w_new: Tile<f32, { [M, N] }> = w_old - (lrs * scale).broadcast(sh) * x;
        w.store(w_new);
        if TF32 {
        } else {
            let ws: Tile<E, { [M, N] }> = convert_tile(w_new);
            w_shadow.store(ws);
        }
    }
}

pub use mlp_k::*;
