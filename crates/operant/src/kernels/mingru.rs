//! cuTile kernels for the 2-layer recurrent MinGRU policy (rollout, forward, backward).

#[cutile::module]
mod mingru_k {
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

    fn decode_step<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
        const D: i32,
    >(
        o_e: Tile<E, { [BM, O] }>,
        h1_f: Tile<f32, { [BM, H] }>,
        h2_f: Tile<f32, { [BM, H] }>,
        keep: Tile<f32, { [BM, H] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
    ) -> (
        Tile<f32, { [BM, D] }>,
        Tile<f32, { [BM, H] }>,
        Tile<f32, { [BM, H] }>,
    ) {
        let ph = shape![BM, H];
        let pd = shape![BM, D];
        let zeroh: Tile<f32, { [BM, H] }> = constant(0.0f32, ph);
        let oneh: Tile<f32, { [BM, H] }> = constant(1.0f32, ph);
        let halfh: Tile<f32, { [BM, H] }> = constant(0.5f32, ph);
        let nlog2e_h: Tile<f32, { [BM, H] }> = constant(-1.442_695f32, ph);
        let zerod: Tile<f32, { [BM, D] }> = constant(0.0f32, pd);

        let mut h1: Tile<f32, { [BM, H] }> = h1_f * keep;
        let mut h2: Tile<f32, { [BM, H] }> = h2_f * keep;

        let we: Tile<E, { [O, H] }> = w_all
            .partition(shape![1, O, H])
            .load([8i32, 0i32, 0i32])
            .reshape(shape![O, H]);
        let enc: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, O>(o_e, we, zeroh);

        let pwg = w_all.partition(shape![1, H, H]);
        let wg1_h: Tile<E, { [H, H] }> = pwg.load([0i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg1_g: Tile<E, { [H, H] }> = pwg.load([1i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg1_p: Tile<E, { [H, H] }> = pwg.load([2i32, 0i32, 0i32]).reshape(shape![H, H]);

        let enc_e: Tile<E, { [BM, H] }> = convert_tile(enc);
        let hid1: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(enc_e, wg1_h, zeroh);
        let gat1: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(enc_e, wg1_g, zeroh);
        let prj1: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(enc_e, wg1_p, zeroh);
        let z1: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(gat1 * nlog2e_h, ftz::Enabled));
        let s1: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(prj1 * nlog2e_h, ftz::Enabled));
        let sg1: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(hid1 * nlog2e_h, ftz::Enabled));
        let ht1: Tile<f32, { [BM, H] }> = select(ge_tile(hid1, zeroh), hid1 + halfh, sg1);
        h1 = h1 + z1 * (ht1 - h1);
        let x1: Tile<f32, { [BM, H] }> = s1 * h1 + (oneh - s1) * enc;

        let wg2_h: Tile<E, { [H, H] }> = pwg.load([4i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg2_g: Tile<E, { [H, H] }> = pwg.load([5i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg2_p: Tile<E, { [H, H] }> = pwg.load([6i32, 0i32, 0i32]).reshape(shape![H, H]);
        let x1_e: Tile<E, { [BM, H] }> = convert_tile(x1);
        let hid2: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(x1_e, wg2_h, zeroh);
        let gat2: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(x1_e, wg2_g, zeroh);
        let prj2: Tile<f32, { [BM, H] }> = mma_acc::<E, TF32, BM, H, H>(x1_e, wg2_p, zeroh);
        let z2: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(gat2 * nlog2e_h, ftz::Enabled));
        let s2: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(prj2 * nlog2e_h, ftz::Enabled));
        let sg2: Tile<f32, { [BM, H] }> = oneh / (oneh + exp2(hid2 * nlog2e_h, ftz::Enabled));
        let ht2: Tile<f32, { [BM, H] }> = select(ge_tile(hid2, zeroh), hid2 + halfh, sg2);
        h2 = h2 + z2 * (ht2 - h2);
        let x2: Tile<f32, { [BM, H] }> = s2 * h2 + (oneh - s2) * x1;

        let wd: Tile<E, { [H, D] }> = w_all
            .partition(shape![1, H, D])
            .load([12i32, 0i32, 0i32])
            .reshape(shape![H, D]);
        let x2_e: Tile<E, { [BM, H] }> = convert_tile(x2);
        let dec: Tile<f32, { [BM, D] }> = mma_acc::<E, TF32, BM, D, H>(x2_e, wd, zerod);

        (dec, h1, h2)
    }

    // The pre-reset successor uses the live history but must never advance it.
    fn record_timeout<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const H: i32,
        const O: i32,
        const D: i32,
        const VALUE: i32,
    >(
        aux: &mut Tensor<f32, { [BG, TB, 8] }>,
        final_obs: &Tensor<f32, { [-1, O] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        h1: Tile<f32, { [BM, H] }>,
        h2: Tile<f32, { [BM, H] }>,
        cutoff: Tile<f32, { [BM, 1] }>,
        rb: i32,
        t: i32,
    ) {
        let rows: Tile<f32, { [BM] }> = cutoff.reshape(shape![BM]);
        let active: Tile<f32, { [] }> = reduce_max(rows, 0i32);
        let active: f32 = tile_to_scalar(active);
        if active > 0.0f32 {
            let successor = final_obs.partition(shape![BM, O]).load([rb, 0i32]);
            let successor_e: Tile<E, { [BM, O] }> = convert_tile(successor);
            let ones: Tile<f32, { [BM, H] }> = constant(1.0f32, shape![BM, H]);
            let (d, _, _) = decode_step::<E, TF32, BM, H, O, D>(successor_e, h1, h2, ones, w_all);
            let value: Tile<f32, { [BM, 1] }> =
                extract(d, [scalar_to_tile(0i32), scalar_to_tile(VALUE)]);
            aux.partition_mut(shape![BG, B, 1])
                .store(value.reshape(shape![BG, B, 1]), [0i32, t, 6i32]);
        }
    }

    /// Spill-free rollout step for binary action spaces (`n_act == 2`, honoring `mask[A, 0..2]`):

    /// `BM = 16` agents (`BG = 4` groups of `B = 4`), compact `[A, 8]` `pst`, compile-time column extracts.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn policy_step_bin<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const H: i32,
        const O: i32,
        const D: i32,
        const EXACT: bool,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        h1_io: &mut Tensor<E, { [BM, H] }>,
        h2_io: &mut Tensor<E, { [BM, H] }>,
        act_out: &Tensor<f32, { [-1, 1] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        final_obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        mask: &Tensor<f32, { [-1, D] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        t: i32,
        row_b0: i32,
        rng_seed: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let ph = shape![BM, H];

        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        let mk2: Tile<f32, { [BM, 2] }> = mask.partition(shape![BM, 2]).load([rb, 0i32]);
        let st: Tile<f32, { [BM, 8] }> = load_tile_mut(pst_io);
        let step_i: Tile<i32, { [BM, 1] }> = load_tile_mut(step_io);
        let row = scalar_to_tile(0i32);
        let tick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(1i32)]);
        let ep_ret: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(2i32)]);
        let len_sum: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(4i32)]);
        let ep_cnt: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(5i32)]);
        let ret_sum: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(6i32)]);

        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half1: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let neg1: Tile<f32, { [BM, 1] }> = constant(-1.0e30f32, c1);
        let log2e1: Tile<f32, { [BM, 1] }> = constant(1.442_695f32, c1);
        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let live: Tile<f32, { [BM, 1] }> = one - done;
        let ret_n: Tile<f32, { [BM, 1] }> = ep_ret + r;
        let ret_sum_n: Tile<f32, { [BM, 1] }> = ret_sum + done * ret_n;
        let len_sum_n: Tile<f32, { [BM, 1] }> = len_sum + done * tick;
        let ep_cnt_n: Tile<f32, { [BM, 1] }> = ep_cnt + done;
        let ep_ret_n: Tile<f32, { [BM, 1] }> = live * ret_n;
        let tick_n: Tile<f32, { [BM, 1] }> = live * tick + one;

        let keep: Tile<f32, { [BM, H] }> = (one - done).broadcast(ph);
        let h1_0: Tile<E, { [BM, H] }> = load_tile_mut(h1_io);
        let h2_0: Tile<E, { [BM, H] }> = load_tile_mut(h2_io);
        let h1_f: Tile<f32, { [BM, H] }> = convert_tile(h1_0);
        let h2_f: Tile<f32, { [BM, H] }> = convert_tile(h2_0);
        if EXACT {
            record_timeout::<E, TF32, BM, BG, B, TB, H, O, D, 2>(
                aux_out,
                final_obs,
                w_all,
                h1_f,
                h2_f,
                tr - tm,
                rb,
                t - 1i32,
            );
        }
        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        let (dec, h1, h2) = decode_step::<E, TF32, BM, H, O, D>(o_e, h1_f, h2_f, keep, w_all);

        let l0_raw: Tile<f32, { [BM, 1] }> = extract(dec, [row, scalar_to_tile(0i32)]);
        let l1_raw: Tile<f32, { [BM, 1] }> = extract(dec, [row, scalar_to_tile(1i32)]);
        let val: Tile<f32, { [BM, 1] }> = extract(dec, [row, scalar_to_tile(2i32)]);
        let m0: Tile<f32, { [BM, 1] }> = extract(mk2, [row, scalar_to_tile(0i32)]);
        let m1: Tile<f32, { [BM, 1] }> = extract(mk2, [row, scalar_to_tile(1i32)]);
        let leg0: Tile<bool, { [BM, 1] }> = gt_tile(m0, half1);
        let leg1: Tile<bool, { [BM, 1] }> = gt_tile(m1, half1);
        let l0: Tile<f32, { [BM, 1] }> = select(leg0, l0_raw, neg1);
        let l1: Tile<f32, { [BM, 1] }> = select(leg1, l1_raw, neg1);
        let mx: Tile<f32, { [BM, 1] }> = max_tile(l0, l1);
        let e0: Tile<f32, { [BM, 1] }> = select(leg0, exp2((l0 - mx) * log2e1, ftz::Enabled), zero);
        let e1: Tile<f32, { [BM, 1] }> = select(leg1, exp2((l1 - mx) * log2e1, ftz::Enabled), zero);
        let den: Tile<f32, { [BM, 1] }> = e0 + e1;
        let logz: Tile<f32, { [BM, 1] }> = mx + log(den);

        let base_id: Tile<i32, { [BM] }> = (rb * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let env_i: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let seed_i: Tile<i32, { [BM, 1] }> = rng_seed.broadcast(c1);
        let k1: Tile<i32, { [BM, 1] }> = constant(1_103_515_245i32, c1);
        let k2: Tile<i32, { [BM, 1] }> = constant(1_013_904_223i32, c1);
        let k3: Tile<i32, { [BM, 1] }> = constant(1_664_525i32, c1);
        let s15: Tile<i32, { [BM, 1] }> = constant(15i32, c1);
        let s8: Tile<i32, { [BM, 1] }> = constant(8i32, c1);
        let mask23: Tile<i32, { [BM, 1] }> = constant(8_388_607i32, c1);
        let inv23: Tile<f32, { [BM, 1] }> = constant(0.000_000_119_209_29f32, c1);
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (step_i * k2) ^ seed_i;
        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let uf: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let u: Tile<f32, { [BM, 1] }> = uf * inv23;
        let thr: Tile<f32, { [BM, 1] }> = (one - u) * den;
        let pick1: Tile<bool, { [BM, 1] }> = lt_tile(e0, thr);
        let act: Tile<f32, { [BM, 1] }> = select(pick1, one, zero);
        let lp: Tile<f32, { [BM, 1] }> = select(pick1, l1_raw, l0_raw) - logz;

        let mut op = obs_out.partition_mut(shape![BG, B, O]);
        op.store(o_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);
        let a01: Tile<f32, { [BM, 2] }> = cat(act, lp, 1i32);
        let a23: Tile<f32, { [BM, 2] }> = cat(val, r, 1i32);
        let a03: Tile<f32, { [BM, 4] }> = cat(a01, a23, 1i32);
        let a45: Tile<f32, { [BM, 2] }> = cat(tm, tr, 1i32);
        let a67: Tile<f32, { [BM, 2] }> = cat(zero, zero, 1i32);
        let a47: Tile<f32, { [BM, 4] }> = cat(a45, a67, 1i32);
        let a07: Tile<f32, { [BM, 8] }> = cat(a03, a47, 1i32);
        let mut ap8 = aux_out.partition_mut(shape![BG, B, 8]);
        ap8.store(a07.reshape(shape![BG, B, 8]), [0i32, t, 0i32]);
        let done_e: Tile<E, { [BM, 1] }> = convert_tile(done);
        let mut tp = term_out.partition_mut(shape![BG, B, 1]);
        tp.store(done_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
        // SAFETY: `rb = row_b0 + pid.0` indexes this policy's disjoint slice in `act_out`.
        let mut act_p = unsafe { act_out.partition_full_mut(c1) };
        act_p.store(act, [rb, 0i32]);

        let one_i: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let step_next: Tile<i32, { [BM, 1] }> = step_i + one_i;
        step_io.store(step_next);
        let s01: Tile<f32, { [BM, 2] }> = cat(zero, tick_n, 1i32);
        let s23: Tile<f32, { [BM, 2] }> = cat(ep_ret_n, zero, 1i32);
        let s03: Tile<f32, { [BM, 4] }> = cat(s01, s23, 1i32);
        let s45: Tile<f32, { [BM, 2] }> = cat(len_sum_n, ep_cnt_n, 1i32);
        let s67: Tile<f32, { [BM, 2] }> = cat(ret_sum_n, zero, 1i32);
        let s47: Tile<f32, { [BM, 4] }> = cat(s45, s67, 1i32);
        let s07: Tile<f32, { [BM, 8] }> = cat(s03, s47, 1i32);
        pst_io.store(s07);
        let h1_o: Tile<E, { [BM, H] }> = convert_tile(h1);
        let h2_o: Tile<E, { [BM, H] }> = convert_tile(h2);
        h1_io.store(h1_o);
        h2_io.store(h2_o);
    }

    /// Single-wave recompute-fused Encoder + Layer-1 MinGRU forward (`grid = (mb / B, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn enc_gru1_fwd<
        E: ElementType,
        const TF32: bool,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const H: i32,
        const O: i32,
    >(
        enc_o: &mut Tensor<E, { [1, TB, H] }>,
        hp1_o: &mut Tensor<E, { [1, TB, H] }>,
        x1_o: &mut Tensor<E, { [1, TB, H] }>,
        obs: &Tensor<E, { [-1, TB, O] }>,
        term_buf: &Tensor<E, { [-1, TB, 1] }>,
        st1: &Tensor<E, { [-1, H] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        a0b: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let we: Tile<E, { [O, H] }> = w_all
            .partition(shape![1, O, H])
            .load([8i32, 0i32, 0i32])
            .reshape(shape![O, H]);
        let pwg = w_all.partition(shape![1, H, H]);
        let wh: Tile<E, { [H, H] }> = pwg.load([0i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg: Tile<E, { [H, H] }> = pwg.load([1i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wp: Tile<E, { [H, H] }> = pwg.load([2i32, 0i32, 0i32]).reshape(shape![H, H]);

        let po = obs.partition(shape![1, 16, O]);
        let pt = term_buf.partition(shape![1, 16, 1]);
        let mut pe = enc_o.partition_mut(shape![1, 16, H]);
        let mut php = hp1_o.partition_mut(shape![1, 16, H]);
        let mut px = x1_o.partition_mut(shape![1, 16, H]);

        let h0: Tile<E, { [B, H] }> = st1.partition(shape![B, H]).load([a0b + pid.0, 0i32]);
        let mut h: Tile<f32, { [B, H] }> = convert_tile(h0);
        let z16: Tile<f32, { [16, H] }> = constant(0.0f32, shape![16, H]);
        let one16: Tile<f32, { [16, H] }> = constant(1.0f32, shape![16, H]);
        let half16: Tile<f32, { [16, H] }> = constant(0.5f32, shape![16, H]);
        let nl16: Tile<f32, { [16, H] }> = constant(-1.442_695f32, shape![16, H]);
        let oneb: Tile<f32, { [B, H] }> = constant(1.0f32, shape![B, H]);
        let ph = shape![B, H];
        let p1 = shape![B, 1];
        let z0 = scalar_to_tile(0i32);

        for c in 0i32..TC {
            let o2: Tile<E, { [16, O] }> = po.load([a0b + pid.0, c, 0i32]).reshape(shape![16, O]);
            let enc_f: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, O>(o2, we, z16);
            let enc_e: Tile<E, { [16, H] }> = convert_tile(enc_f);
            pe.store(enc_e.reshape(shape![1, 16, H]), [0i32, c, 0i32]);

            let hid: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(enc_e, wh, z16);
            let gat: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(enc_e, wg, z16);
            let zc_e: Tile<E, { [16, H] }> =
                convert_tile(one16 / (one16 + exp2(gat * nl16, ftz::Enabled)));
            let sg: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(hid * nl16, ftz::Enabled));
            let htc_e: Tile<E, { [16, H] }> =
                convert_tile(select(ge_tile(hid, z16), hid + half16, sg));
            let tm_e: Tile<E, { [4, B, 1] }> =
                pt.load([a0b + pid.0, c, 0i32]).reshape(shape![4, B, 1]);

            let zc: Tile<E, { [4, B, H] }> = zc_e.reshape(shape![4, B, H]);
            let htc: Tile<E, { [4, B, H] }> = htc_e.reshape(shape![4, B, H]);

            // Minimal 4-step recurrence (`prj`/`s`/`x_out` hoisted out to keep ShMem <= 34 KiB).
            let tm0e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(0i32), z0, z0]);
            let z0e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(0i32), z0, z0]);
            let ht0e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(0i32), z0, z0]);
            let tm0: Tile<f32, { [B, 1] }> = convert_tile(tm0e.reshape(p1));
            h = h * (oneb - tm0.broadcast(ph));
            let hp0: Tile<E, { [B, H] }> = convert_tile(h);
            let z0f: Tile<f32, { [B, H] }> = convert_tile(z0e.reshape(ph));
            let ht0f: Tile<f32, { [B, H] }> = convert_tile(ht0e.reshape(ph));
            h = h + z0f * (ht0f - h);
            let hn0: Tile<E, { [B, H] }> = convert_tile(h);

            let tm1e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(1i32), z0, z0]);
            let z1e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(1i32), z0, z0]);
            let ht1e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(1i32), z0, z0]);
            let tm1: Tile<f32, { [B, 1] }> = convert_tile(tm1e.reshape(p1));
            h = h * (oneb - tm1.broadcast(ph));
            let hp1: Tile<E, { [B, H] }> = convert_tile(h);
            let z1f: Tile<f32, { [B, H] }> = convert_tile(z1e.reshape(ph));
            let ht1f: Tile<f32, { [B, H] }> = convert_tile(ht1e.reshape(ph));
            h = h + z1f * (ht1f - h);
            let hn1: Tile<E, { [B, H] }> = convert_tile(h);

            let tm2e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(2i32), z0, z0]);
            let z2e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(2i32), z0, z0]);
            let ht2e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(2i32), z0, z0]);
            let tm2: Tile<f32, { [B, 1] }> = convert_tile(tm2e.reshape(p1));
            h = h * (oneb - tm2.broadcast(ph));
            let hp2: Tile<E, { [B, H] }> = convert_tile(h);
            let z2f: Tile<f32, { [B, H] }> = convert_tile(z2e.reshape(ph));
            let ht2f: Tile<f32, { [B, H] }> = convert_tile(ht2e.reshape(ph));
            h = h + z2f * (ht2f - h);
            let hn2: Tile<E, { [B, H] }> = convert_tile(h);

            let tm3e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(3i32), z0, z0]);
            let z3e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(3i32), z0, z0]);
            let ht3e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(3i32), z0, z0]);
            let tm3: Tile<f32, { [B, 1] }> = convert_tile(tm3e.reshape(p1));
            h = h * (oneb - tm3.broadcast(ph));
            let hp3: Tile<E, { [B, H] }> = convert_tile(h);
            let z3f: Tile<f32, { [B, H] }> = convert_tile(z3e.reshape(ph));
            let ht3f: Tile<f32, { [B, H] }> = convert_tile(ht3e.reshape(ph));
            h = h + z3f * (ht3f - h);
            let hn3: Tile<E, { [B, H] }> = convert_tile(h);

            let hp01: Tile<E, { [8, H] }> = cat(hp0, hp1, 0i32);
            let hp23: Tile<E, { [8, H] }> = cat(hp2, hp3, 0i32);
            let hp_all: Tile<E, { [16, H] }> = cat(hp01, hp23, 0i32);
            php.store(hp_all.reshape(shape![1, 16, H]), [0i32, c, 0i32]);

            let hn01: Tile<E, { [8, H] }> = cat(hn0, hn1, 0i32);
            let hn23: Tile<E, { [8, H] }> = cat(hn2, hn3, 0i32);
            let hn_all: Tile<E, { [16, H] }> = cat(hn01, hn23, 0i32);
            let hn_f: Tile<f32, { [16, H] }> = convert_tile(hn_all);
            let prj: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(enc_e, wp, z16);
            let s_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(prj * nl16, ftz::Enabled));
            let x_all: Tile<E, { [16, H] }> = convert_tile(s_f * hn_f + (one16 - s_f) * enc_f);
            px.store(x_all.reshape(shape![1, 16, H]), [0i32, c, 0i32]);
            continue;
        }
    }

    /// Single-wave recompute-fused Layer-2 MinGRU forward (`grid = (mb / B, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn gru2_fwd<
        E: ElementType,
        const TF32: bool,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const H: i32,
    >(
        hp2_o: &mut Tensor<E, { [1, TB, H] }>,
        x2_o: &mut Tensor<E, { [1, TB, H] }>,
        x1: &Tensor<E, { [-1, TB, H] }>,
        term_buf: &Tensor<E, { [-1, TB, 1] }>,
        st2: &Tensor<E, { [-1, H] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        a0b: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pwg = w_all.partition(shape![1, H, H]);
        let wh: Tile<E, { [H, H] }> = pwg.load([4i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg: Tile<E, { [H, H] }> = pwg.load([5i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wp: Tile<E, { [H, H] }> = pwg.load([6i32, 0i32, 0i32]).reshape(shape![H, H]);

        let px1 = x1.partition(shape![1, 16, H]);
        let pt = term_buf.partition(shape![1, 16, 1]);
        let mut php = hp2_o.partition_mut(shape![1, 16, H]);
        let mut px2 = x2_o.partition_mut(shape![1, 16, H]);

        let h0: Tile<E, { [B, H] }> = st2.partition(shape![B, H]).load([a0b + pid.0, 0i32]);
        let mut h: Tile<f32, { [B, H] }> = convert_tile(h0);
        let z16: Tile<f32, { [16, H] }> = constant(0.0f32, shape![16, H]);
        let one16: Tile<f32, { [16, H] }> = constant(1.0f32, shape![16, H]);
        let half16: Tile<f32, { [16, H] }> = constant(0.5f32, shape![16, H]);
        let nl16: Tile<f32, { [16, H] }> = constant(-1.442_695f32, shape![16, H]);
        let oneb: Tile<f32, { [B, H] }> = constant(1.0f32, shape![B, H]);
        let ph = shape![B, H];
        let p1 = shape![B, 1];
        let z0 = scalar_to_tile(0i32);

        for c in 0i32..TC {
            let x1_e: Tile<E, { [16, H] }> = px1.load([pid.0, c, 0i32]).reshape(shape![16, H]);
            let hid: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x1_e, wh, z16);
            let gat: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x1_e, wg, z16);
            let zc_e: Tile<E, { [16, H] }> =
                convert_tile(one16 / (one16 + exp2(gat * nl16, ftz::Enabled)));
            let sg: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(hid * nl16, ftz::Enabled));
            let htc_e: Tile<E, { [16, H] }> =
                convert_tile(select(ge_tile(hid, z16), hid + half16, sg));
            let tm_e: Tile<E, { [4, B, 1] }> =
                pt.load([a0b + pid.0, c, 0i32]).reshape(shape![4, B, 1]);

            let zc: Tile<E, { [4, B, H] }> = zc_e.reshape(shape![4, B, H]);
            let htc: Tile<E, { [4, B, H] }> = htc_e.reshape(shape![4, B, H]);

            let tm0e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(0i32), z0, z0]);
            let z0e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(0i32), z0, z0]);
            let ht0e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(0i32), z0, z0]);
            let tm0: Tile<f32, { [B, 1] }> = convert_tile(tm0e.reshape(p1));
            h = h * (oneb - tm0.broadcast(ph));
            let hp0: Tile<E, { [B, H] }> = convert_tile(h);
            let z0f: Tile<f32, { [B, H] }> = convert_tile(z0e.reshape(ph));
            let ht0f: Tile<f32, { [B, H] }> = convert_tile(ht0e.reshape(ph));
            h = h + z0f * (ht0f - h);
            let hn0: Tile<E, { [B, H] }> = convert_tile(h);

            let tm1e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(1i32), z0, z0]);
            let z1e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(1i32), z0, z0]);
            let ht1e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(1i32), z0, z0]);
            let tm1: Tile<f32, { [B, 1] }> = convert_tile(tm1e.reshape(p1));
            h = h * (oneb - tm1.broadcast(ph));
            let hp1: Tile<E, { [B, H] }> = convert_tile(h);
            let z1f: Tile<f32, { [B, H] }> = convert_tile(z1e.reshape(ph));
            let ht1f: Tile<f32, { [B, H] }> = convert_tile(ht1e.reshape(ph));
            h = h + z1f * (ht1f - h);
            let hn1: Tile<E, { [B, H] }> = convert_tile(h);

            let tm2e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(2i32), z0, z0]);
            let z2e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(2i32), z0, z0]);
            let ht2e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(2i32), z0, z0]);
            let tm2: Tile<f32, { [B, 1] }> = convert_tile(tm2e.reshape(p1));
            h = h * (oneb - tm2.broadcast(ph));
            let hp2: Tile<E, { [B, H] }> = convert_tile(h);
            let z2f: Tile<f32, { [B, H] }> = convert_tile(z2e.reshape(ph));
            let ht2f: Tile<f32, { [B, H] }> = convert_tile(ht2e.reshape(ph));
            h = h + z2f * (ht2f - h);
            let hn2: Tile<E, { [B, H] }> = convert_tile(h);

            let tm3e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(3i32), z0, z0]);
            let z3e: Tile<E, { [1, B, H] }> = extract(zc, [scalar_to_tile(3i32), z0, z0]);
            let ht3e: Tile<E, { [1, B, H] }> = extract(htc, [scalar_to_tile(3i32), z0, z0]);
            let tm3: Tile<f32, { [B, 1] }> = convert_tile(tm3e.reshape(p1));
            h = h * (oneb - tm3.broadcast(ph));
            let hp3: Tile<E, { [B, H] }> = convert_tile(h);
            let z3f: Tile<f32, { [B, H] }> = convert_tile(z3e.reshape(ph));
            let ht3f: Tile<f32, { [B, H] }> = convert_tile(ht3e.reshape(ph));
            h = h + z3f * (ht3f - h);
            let hn3: Tile<E, { [B, H] }> = convert_tile(h);

            let hp01: Tile<E, { [8, H] }> = cat(hp0, hp1, 0i32);
            let hp23: Tile<E, { [8, H] }> = cat(hp2, hp3, 0i32);
            let hp_all: Tile<E, { [16, H] }> = cat(hp01, hp23, 0i32);
            php.store(hp_all.reshape(shape![1, 16, H]), [0i32, c, 0i32]);

            let hn01: Tile<E, { [8, H] }> = cat(hn0, hn1, 0i32);
            let hn23: Tile<E, { [8, H] }> = cat(hn2, hn3, 0i32);
            let hn_all: Tile<E, { [16, H] }> = cat(hn01, hn23, 0i32);
            let hn_f: Tile<f32, { [16, H] }> = convert_tile(hn_all);
            let x1_f: Tile<f32, { [16, H] }> = convert_tile(x1_e);
            let prj: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x1_e, wp, z16);
            let s_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(prj * nl16, ftz::Enabled));
            let x_all: Tile<E, { [16, H] }> = convert_tile(s_f * hn_f + (one16 - s_f) * x1_f);
            px2.store(x_all.reshape(shape![1, 16, H]), [0i32, c, 0i32]);
            continue;
        }
    }

    /// Large-tile decoder forward (`grid = (mb / B, 1, 1)`, `R = min(TB, 128)`, `NR = TB / R`, `f32` out).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn dec_fwd<
        E: ElementType,
        const TF32: bool,
        const TB: i32,
        const R: i32,
        const NR: i32,
        const H: i32,
    >(
        dec_o: &mut Tensor<f32, { [1, TB, 16] }>,
        x: &Tensor<E, { [-1, TB, H] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let px = x.partition(shape![1, R, H]);
        let mut pd = dec_o.partition_mut(shape![1, R, 16]);
        let wd: Tile<E, { [H, 16] }> = w_all
            .partition(shape![1, H, 16])
            .load([12i32, 0i32, 0i32])
            .reshape(shape![H, 16]);
        let z: Tile<f32, { [R, 16] }> = constant(0.0f32, shape![R, 16]);
        for r in 0i32..NR {
            let x2: Tile<E, { [R, H] }> = px.load([pid.0, r, 0i32]).reshape(shape![R, H]);
            pd.store(
                mma_acc::<E, TF32, R, 16, H>(x2, wd, z).reshape(shape![1, R, 16]),
                [0i32, r, 0i32],
            );
            continue;
        }
    }

    /// Large-tile decoder backward (`grid = (CH, 1, 1)`, `R = min(TB, 128)`, `NR = TB / R`, `NI = NB / CH`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn dec_bwd<
        E: ElementType,
        const TF32: bool,
        const TB: i32,
        const R: i32,
        const NR: i32,
        const H: i32,
        const NI: i32,
    >(
        gx_o: &mut Tensor<E, { [NI, TB, H] }>,
        dwp_o: &mut Tensor<f32, { [1, H, 16] }>,
        gdec: &Tensor<E, { [-1, TB, 16] }>,
        x2: &Tensor<E, { [-1, TB, H] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pg = gdec.partition(shape![1, R, 16]);
        let px = x2.partition(shape![1, R, H]);
        let wd: Tile<E, { [H, 16] }> = w_all
            .partition(shape![1, H, 16])
            .load([12i32, 0i32, 0i32])
            .reshape(shape![H, 16]);
        let wdt: Tile<E, { [16, H] }> = wd.transpose();
        let zr: Tile<f32, { [R, H] }> = constant(0.0f32, shape![R, H]);
        let mut acc: Tile<f32, { [H, 16] }> = constant(0.0f32, shape![H, 16]);
        let mut gp = gx_o.partition_mut(shape![1, R, H]);
        for i in 0i32..NI {
            let idx = pid.0 * NI + i;
            for r in 0i32..NR {
                let g2: Tile<E, { [R, 16] }> = pg.load([idx, r, 0i32]).reshape(shape![R, 16]);
                let gx_f: Tile<f32, { [R, H] }> = mma_acc::<E, TF32, R, H, 16>(g2, wdt, zr);
                let gx: Tile<E, { [R, H] }> = convert_tile(gx_f);
                gp.store(gx.reshape(shape![1, R, H]), [i, r, 0i32]);
                let xr: Tile<E, { [R, H] }> = px.load([idx, r, 0i32]).reshape(shape![R, H]);
                acc = mma_acc::<E, TF32, H, 16, R>(xr.transpose(), g2, acc);
                continue;
            }
            continue;
        }
        dwp_o.store(acc.reshape(shape![1, H, 16]));
    }

    /// Recompute-fused Layer-2 MinGRU backward (`grid = (CH, 1, 1)` = `128` CTAs at `mb >= 512`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn gru2_bwd_fused<
        E: ElementType,
        const TF32: bool,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const H: i32,
        const NI: i32,
    >(
        gx_o: &mut Tensor<E, { [NI, TB, H] }>,
        dwh_o: &mut Tensor<f32, { [1, H, H] }>,
        dwg_o: &mut Tensor<f32, { [1, H, H] }>,
        dwp_o: &mut Tensor<f32, { [1, H, H] }>,
        gout: &Tensor<E, { [-1, TB, H] }>,
        xin: &Tensor<E, { [-1, TB, H] }>,
        hprev: &Tensor<E, { [-1, TB, H] }>,
        term_buf: &Tensor<E, { [-1, TB, 1] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        a0b: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pwg = w_all.partition(shape![1, H, H]);
        let wh: Tile<E, { [H, H] }> = pwg.load([4i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg: Tile<E, { [H, H] }> = pwg.load([5i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wp: Tile<E, { [H, H] }> = pwg.load([6i32, 0i32, 0i32]).reshape(shape![H, H]);

        let pgo = gout.partition(shape![1, 16, H]);
        let px = xin.partition(shape![1, 16, H]);
        let php = hprev.partition(shape![1, 16, H]);
        let pt = term_buf.partition(shape![1, 16, 1]);
        let mut pgx = gx_o.partition_mut(shape![1, 16, H]);

        let mut acc_h: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc_g: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc_p: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let z16: Tile<f32, { [16, H] }> = constant(0.0f32, shape![16, H]);
        let one16: Tile<f32, { [16, H] }> = constant(1.0f32, shape![16, H]);
        let half16: Tile<f32, { [16, H] }> = constant(0.5f32, shape![16, H]);
        let nl16: Tile<f32, { [16, H] }> = constant(-1.442_695f32, shape![16, H]);
        let oneb: Tile<f32, { [B, H] }> = constant(1.0f32, shape![B, H]);
        let ph = shape![B, H];
        let p1 = shape![B, 1];
        let z0 = scalar_to_tile(0i32);

        for i in 0i32..NI {
            let idx = pid.0 * NI + i;
            let mut carry: Tile<f32, { [B, H] }> = constant(0.0f32, ph);
            for cc in 0i32..TC {
                let c = (TC - 1i32) - cc;
                let x_e: Tile<E, { [16, H] }> = px.load([idx, c, 0i32]).reshape(shape![16, H]);
                let go_e: Tile<E, { [16, H] }> = pgo.load([idx, c, 0i32]).reshape(shape![16, H]);
                let r_e: Tile<E, { [16, H] }> = php.load([idx, c, 0i32]).reshape(shape![16, H]);
                let tm_e: Tile<E, { [4, B, 1] }> =
                    pt.load([a0b + idx, c, 0i32]).reshape(shape![4, B, 1]);

                let hid: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wh, z16);
                let gat: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wg, z16);
                let prj: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wp, z16);
                let z_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(gat * nl16, ftz::Enabled));
                let s_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(prj * nl16, ftz::Enabled));
                let sg: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(hid * nl16, ftz::Enabled));
                let ht_f: Tile<f32, { [16, H] }> = select(ge_tile(hid, z16), hid + half16, sg);
                let dhd_f: Tile<f32, { [16, H] }> =
                    select(ge_tile(hid, z16), one16, sg * (one16 - sg));

                let x_f: Tile<f32, { [16, H] }> = convert_tile(x_e);
                let go_f: Tile<f32, { [16, H] }> = convert_tile(go_e);
                let r_f: Tile<f32, { [16, H] }> = convert_tile(r_e);
                let mut gx: Tile<f32, { [16, H] }> = go_f * (one16 - s_f);
                let hn_f: Tile<f32, { [16, H] }> = r_f + z_f * (ht_f - r_f);
                let dp_e: Tile<E, { [16, H] }> =
                    convert_tile(go_f * (hn_f - x_f) * s_f * (one16 - s_f));
                gx = mma_acc::<E, TF32, 16, H, H>(dp_e, wp.transpose(), gx);
                let xt: Tile<E, { [H, 16] }> = x_e.transpose();
                acc_p = mma_acc::<E, TF32, H, H, 16>(xt, dp_e, acc_p);

                let sgo3_e: Tile<E, { [16, H] }> = convert_tile(s_f * go_f);
                let z3_e: Tile<E, { [16, H] }> = convert_tile(z_f);
                let dhr3_e: Tile<E, { [16, H] }> = convert_tile(ht_f - r_f);
                let dhd3_e: Tile<E, { [16, H] }> = convert_tile(dhd_f);
                let sgo3: Tile<E, { [4, B, H] }> = sgo3_e.reshape(shape![4, B, H]);
                let z3: Tile<E, { [4, B, H] }> = z3_e.reshape(shape![4, B, H]);
                let dhr3: Tile<E, { [4, B, H] }> = dhr3_e.reshape(shape![4, B, H]);
                let dhd3: Tile<E, { [4, B, H] }> = dhd3_e.reshape(shape![4, B, H]);

                let sgo_3e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(3i32), z0, z0]);
                let z3re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(3i32), z0, z0]);
                let dhr_3e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(3i32), z0, z0]);
                let dhd_3e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(3i32), z0, z0]);
                let tm_3e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(3i32), z0, z0]);
                let sgo_3: Tile<f32, { [B, H] }> = convert_tile(sgo_3e.reshape(ph));
                let z3r: Tile<f32, { [B, H] }> = convert_tile(z3re.reshape(ph));
                let dhr_3: Tile<f32, { [B, H] }> = convert_tile(dhr_3e.reshape(ph));
                let dhd_3: Tile<f32, { [B, H] }> = convert_tile(dhd_3e.reshape(ph));
                let tm_3: Tile<f32, { [B, 1] }> = convert_tile(tm_3e.reshape(p1));
                let g3: Tile<f32, { [B, H] }> = sgo_3 + carry;
                let dh3: Tile<E, { [B, H] }> = convert_tile(g3 * z3r * dhd_3);
                let dg3: Tile<E, { [B, H] }> = convert_tile(g3 * dhr_3 * z3r * (oneb - z3r));
                carry = (oneb - z3r) * (oneb - tm_3.broadcast(ph)) * g3;

                let sgo_2e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(2i32), z0, z0]);
                let z2re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(2i32), z0, z0]);
                let dhr_2e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(2i32), z0, z0]);
                let dhd_2e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(2i32), z0, z0]);
                let tm_2e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(2i32), z0, z0]);
                let sgo_2: Tile<f32, { [B, H] }> = convert_tile(sgo_2e.reshape(ph));
                let z2r: Tile<f32, { [B, H] }> = convert_tile(z2re.reshape(ph));
                let dhr_2: Tile<f32, { [B, H] }> = convert_tile(dhr_2e.reshape(ph));
                let dhd_2: Tile<f32, { [B, H] }> = convert_tile(dhd_2e.reshape(ph));
                let tm_2: Tile<f32, { [B, 1] }> = convert_tile(tm_2e.reshape(p1));
                let g2: Tile<f32, { [B, H] }> = sgo_2 + carry;
                let dh2: Tile<E, { [B, H] }> = convert_tile(g2 * z2r * dhd_2);
                let dg2: Tile<E, { [B, H] }> = convert_tile(g2 * dhr_2 * z2r * (oneb - z2r));
                carry = (oneb - z2r) * (oneb - tm_2.broadcast(ph)) * g2;

                let sgo_1e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(1i32), z0, z0]);
                let z1re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(1i32), z0, z0]);
                let dhr_1e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(1i32), z0, z0]);
                let dhd_1e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(1i32), z0, z0]);
                let tm_1e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(1i32), z0, z0]);
                let sgo_1: Tile<f32, { [B, H] }> = convert_tile(sgo_1e.reshape(ph));
                let z1r: Tile<f32, { [B, H] }> = convert_tile(z1re.reshape(ph));
                let dhr_1: Tile<f32, { [B, H] }> = convert_tile(dhr_1e.reshape(ph));
                let dhd_1: Tile<f32, { [B, H] }> = convert_tile(dhd_1e.reshape(ph));
                let tm_1: Tile<f32, { [B, 1] }> = convert_tile(tm_1e.reshape(p1));
                let g1: Tile<f32, { [B, H] }> = sgo_1 + carry;
                let dh1: Tile<E, { [B, H] }> = convert_tile(g1 * z1r * dhd_1);
                let dg1: Tile<E, { [B, H] }> = convert_tile(g1 * dhr_1 * z1r * (oneb - z1r));
                carry = (oneb - z1r) * (oneb - tm_1.broadcast(ph)) * g1;

                let sgo_0e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(0i32), z0, z0]);
                let z0re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(0i32), z0, z0]);
                let dhr_0e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(0i32), z0, z0]);
                let dhd_0e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(0i32), z0, z0]);
                let tm_0e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(0i32), z0, z0]);
                let sgo_0: Tile<f32, { [B, H] }> = convert_tile(sgo_0e.reshape(ph));
                let z0r: Tile<f32, { [B, H] }> = convert_tile(z0re.reshape(ph));
                let dhr_0: Tile<f32, { [B, H] }> = convert_tile(dhr_0e.reshape(ph));
                let dhd_0: Tile<f32, { [B, H] }> = convert_tile(dhd_0e.reshape(ph));
                let tm_0: Tile<f32, { [B, 1] }> = convert_tile(tm_0e.reshape(p1));
                let g0: Tile<f32, { [B, H] }> = sgo_0 + carry;
                let dh0: Tile<E, { [B, H] }> = convert_tile(g0 * z0r * dhd_0);
                let dg0: Tile<E, { [B, H] }> = convert_tile(g0 * dhr_0 * z0r * (oneb - z0r));
                carry = (oneb - z0r) * (oneb - tm_0.broadcast(ph)) * g0;

                let dh01: Tile<E, { [8, H] }> = cat(dh0, dh1, 0i32);
                let dh23: Tile<E, { [8, H] }> = cat(dh2, dh3, 0i32);
                let dh_e: Tile<E, { [16, H] }> = cat(dh01, dh23, 0i32);
                gx = mma_acc::<E, TF32, 16, H, H>(dh_e, wh.transpose(), gx);
                acc_h = mma_acc::<E, TF32, H, H, 16>(xt, dh_e, acc_h);

                let dg01: Tile<E, { [8, H] }> = cat(dg0, dg1, 0i32);
                let dg23: Tile<E, { [8, H] }> = cat(dg2, dg3, 0i32);
                let dg_e: Tile<E, { [16, H] }> = cat(dg01, dg23, 0i32);
                gx = mma_acc::<E, TF32, 16, H, H>(dg_e, wg.transpose(), gx);
                acc_g = mma_acc::<E, TF32, H, H, 16>(xt, dg_e, acc_g);

                let gx_e: Tile<E, { [16, H] }> = convert_tile(gx);
                pgx.store(gx_e.reshape(shape![1, 16, H]), [i, c, 0i32]);
                continue;
            }
            continue;
        }
        dwh_o.store(acc_h.reshape(shape![1, H, H]));
        dwg_o.store(acc_g.reshape(shape![1, H, H]));
        dwp_o.store(acc_p.reshape(shape![1, H, H]));
    }

    /// Recompute-fused Layer-1 MinGRU + Encoder backward (`grid = (CH, 1, 1)` = `128` CTAs at `mb >= 512`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn gru1_enc_bwd_fused<
        E: ElementType,
        const TF32: bool,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const H: i32,
        const O: i32,
        const NI: i32,
    >(
        dwh_o: &mut Tensor<f32, { [1, H, H] }>,
        dwg_o: &mut Tensor<f32, { [1, H, H] }>,
        dwp_o: &mut Tensor<f32, { [1, H, H] }>,
        dwe_o: &mut Tensor<f32, { [1, O, H] }>,
        gout: &Tensor<E, { [-1, TB, H] }>,
        enc: &Tensor<E, { [-1, TB, H] }>,
        hprev: &Tensor<E, { [-1, TB, H] }>,
        obs: &Tensor<E, { [-1, TB, O] }>,
        term_buf: &Tensor<E, { [-1, TB, 1] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        a0b: i32,
        obs_dim: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pwg = w_all.partition(shape![1, H, H]);
        let wh: Tile<E, { [H, H] }> = pwg.load([0i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wg: Tile<E, { [H, H] }> = pwg.load([1i32, 0i32, 0i32]).reshape(shape![H, H]);
        let wp: Tile<E, { [H, H] }> = pwg.load([2i32, 0i32, 0i32]).reshape(shape![H, H]);

        let pgo = gout.partition(shape![1, 16, H]);
        let px = enc.partition(shape![1, 16, H]);
        let php = hprev.partition(shape![1, 16, H]);
        let po = obs.partition(shape![1, 16, O]);
        let pt = term_buf.partition(shape![1, 16, 1]);

        let mut acc_h: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc_g: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc_p: Tile<f32, { [H, H] }> = constant(0.0f32, shape![H, H]);
        let mut acc_e: Tile<f32, { [O, H] }> = constant(0.0f32, shape![O, H]);
        let z16: Tile<f32, { [16, H] }> = constant(0.0f32, shape![16, H]);
        let one16: Tile<f32, { [16, H] }> = constant(1.0f32, shape![16, H]);
        let half16: Tile<f32, { [16, H] }> = constant(0.5f32, shape![16, H]);
        let nl16: Tile<f32, { [16, H] }> = constant(-1.442_695f32, shape![16, H]);
        let oneb: Tile<f32, { [B, H] }> = constant(1.0f32, shape![B, H]);
        let ph = shape![B, H];
        let p1 = shape![B, 1];
        let z0 = scalar_to_tile(0i32);

        for i in 0i32..NI {
            let idx = pid.0 * NI + i;
            let mut carry: Tile<f32, { [B, H] }> = constant(0.0f32, ph);
            for cc in 0i32..TC {
                let c = (TC - 1i32) - cc;
                let x_e: Tile<E, { [16, H] }> = px.load([idx, c, 0i32]).reshape(shape![16, H]);
                let go_e: Tile<E, { [16, H] }> = pgo.load([idx, c, 0i32]).reshape(shape![16, H]);
                let r_e: Tile<E, { [16, H] }> = php.load([idx, c, 0i32]).reshape(shape![16, H]);
                let tm_e: Tile<E, { [4, B, 1] }> =
                    pt.load([a0b + idx, c, 0i32]).reshape(shape![4, B, 1]);

                let hid: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wh, z16);
                let gat: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wg, z16);
                let prj: Tile<f32, { [16, H] }> = mma_acc::<E, TF32, 16, H, H>(x_e, wp, z16);
                let z_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(gat * nl16, ftz::Enabled));
                let s_f: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(prj * nl16, ftz::Enabled));
                let sg: Tile<f32, { [16, H] }> = one16 / (one16 + exp2(hid * nl16, ftz::Enabled));
                let ht_f: Tile<f32, { [16, H] }> = select(ge_tile(hid, z16), hid + half16, sg);
                let dhd_f: Tile<f32, { [16, H] }> =
                    select(ge_tile(hid, z16), one16, sg * (one16 - sg));

                let x_f: Tile<f32, { [16, H] }> = convert_tile(x_e);
                let go_f: Tile<f32, { [16, H] }> = convert_tile(go_e);
                let r_f: Tile<f32, { [16, H] }> = convert_tile(r_e);
                let mut genc: Tile<f32, { [16, H] }> = go_f * (one16 - s_f);
                let hn_f: Tile<f32, { [16, H] }> = r_f + z_f * (ht_f - r_f);
                let dp_e: Tile<E, { [16, H] }> =
                    convert_tile(go_f * (hn_f - x_f) * s_f * (one16 - s_f));
                genc = mma_acc::<E, TF32, 16, H, H>(dp_e, wp.transpose(), genc);
                let xt: Tile<E, { [H, 16] }> = x_e.transpose();
                acc_p = mma_acc::<E, TF32, H, H, 16>(xt, dp_e, acc_p);

                let sgo3_e: Tile<E, { [16, H] }> = convert_tile(s_f * go_f);
                let z3_e: Tile<E, { [16, H] }> = convert_tile(z_f);
                let dhr3_e: Tile<E, { [16, H] }> = convert_tile(ht_f - r_f);
                let dhd3_e: Tile<E, { [16, H] }> = convert_tile(dhd_f);
                let sgo3: Tile<E, { [4, B, H] }> = sgo3_e.reshape(shape![4, B, H]);
                let z3: Tile<E, { [4, B, H] }> = z3_e.reshape(shape![4, B, H]);
                let dhr3: Tile<E, { [4, B, H] }> = dhr3_e.reshape(shape![4, B, H]);
                let dhd3: Tile<E, { [4, B, H] }> = dhd3_e.reshape(shape![4, B, H]);

                let sgo_3e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(3i32), z0, z0]);
                let z3re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(3i32), z0, z0]);
                let dhr_3e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(3i32), z0, z0]);
                let dhd_3e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(3i32), z0, z0]);
                let tm_3e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(3i32), z0, z0]);
                let sgo_3: Tile<f32, { [B, H] }> = convert_tile(sgo_3e.reshape(ph));
                let z3r: Tile<f32, { [B, H] }> = convert_tile(z3re.reshape(ph));
                let dhr_3: Tile<f32, { [B, H] }> = convert_tile(dhr_3e.reshape(ph));
                let dhd_3: Tile<f32, { [B, H] }> = convert_tile(dhd_3e.reshape(ph));
                let tm_3: Tile<f32, { [B, 1] }> = convert_tile(tm_3e.reshape(p1));
                let g3: Tile<f32, { [B, H] }> = sgo_3 + carry;
                let dh3: Tile<E, { [B, H] }> = convert_tile(g3 * z3r * dhd_3);
                let dg3: Tile<E, { [B, H] }> = convert_tile(g3 * dhr_3 * z3r * (oneb - z3r));
                carry = (oneb - z3r) * (oneb - tm_3.broadcast(ph)) * g3;

                let sgo_2e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(2i32), z0, z0]);
                let z2re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(2i32), z0, z0]);
                let dhr_2e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(2i32), z0, z0]);
                let dhd_2e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(2i32), z0, z0]);
                let tm_2e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(2i32), z0, z0]);
                let sgo_2: Tile<f32, { [B, H] }> = convert_tile(sgo_2e.reshape(ph));
                let z2r: Tile<f32, { [B, H] }> = convert_tile(z2re.reshape(ph));
                let dhr_2: Tile<f32, { [B, H] }> = convert_tile(dhr_2e.reshape(ph));
                let dhd_2: Tile<f32, { [B, H] }> = convert_tile(dhd_2e.reshape(ph));
                let tm_2: Tile<f32, { [B, 1] }> = convert_tile(tm_2e.reshape(p1));
                let g2: Tile<f32, { [B, H] }> = sgo_2 + carry;
                let dh2: Tile<E, { [B, H] }> = convert_tile(g2 * z2r * dhd_2);
                let dg2: Tile<E, { [B, H] }> = convert_tile(g2 * dhr_2 * z2r * (oneb - z2r));
                carry = (oneb - z2r) * (oneb - tm_2.broadcast(ph)) * g2;

                let sgo_1e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(1i32), z0, z0]);
                let z1re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(1i32), z0, z0]);
                let dhr_1e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(1i32), z0, z0]);
                let dhd_1e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(1i32), z0, z0]);
                let tm_1e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(1i32), z0, z0]);
                let sgo_1: Tile<f32, { [B, H] }> = convert_tile(sgo_1e.reshape(ph));
                let z1r: Tile<f32, { [B, H] }> = convert_tile(z1re.reshape(ph));
                let dhr_1: Tile<f32, { [B, H] }> = convert_tile(dhr_1e.reshape(ph));
                let dhd_1: Tile<f32, { [B, H] }> = convert_tile(dhd_1e.reshape(ph));
                let tm_1: Tile<f32, { [B, 1] }> = convert_tile(tm_1e.reshape(p1));
                let g1: Tile<f32, { [B, H] }> = sgo_1 + carry;
                let dh1: Tile<E, { [B, H] }> = convert_tile(g1 * z1r * dhd_1);
                let dg1: Tile<E, { [B, H] }> = convert_tile(g1 * dhr_1 * z1r * (oneb - z1r));
                carry = (oneb - z1r) * (oneb - tm_1.broadcast(ph)) * g1;

                let sgo_0e: Tile<E, { [1, B, H] }> = extract(sgo3, [scalar_to_tile(0i32), z0, z0]);
                let z0re: Tile<E, { [1, B, H] }> = extract(z3, [scalar_to_tile(0i32), z0, z0]);
                let dhr_0e: Tile<E, { [1, B, H] }> = extract(dhr3, [scalar_to_tile(0i32), z0, z0]);
                let dhd_0e: Tile<E, { [1, B, H] }> = extract(dhd3, [scalar_to_tile(0i32), z0, z0]);
                let tm_0e: Tile<E, { [1, B, 1] }> = extract(tm_e, [scalar_to_tile(0i32), z0, z0]);
                let sgo_0: Tile<f32, { [B, H] }> = convert_tile(sgo_0e.reshape(ph));
                let z0r: Tile<f32, { [B, H] }> = convert_tile(z0re.reshape(ph));
                let dhr_0: Tile<f32, { [B, H] }> = convert_tile(dhr_0e.reshape(ph));
                let dhd_0: Tile<f32, { [B, H] }> = convert_tile(dhd_0e.reshape(ph));
                let tm_0: Tile<f32, { [B, 1] }> = convert_tile(tm_0e.reshape(p1));
                let g0: Tile<f32, { [B, H] }> = sgo_0 + carry;
                let dh0: Tile<E, { [B, H] }> = convert_tile(g0 * z0r * dhd_0);
                let dg0: Tile<E, { [B, H] }> = convert_tile(g0 * dhr_0 * z0r * (oneb - z0r));
                carry = (oneb - z0r) * (oneb - tm_0.broadcast(ph)) * g0;

                let dh01: Tile<E, { [8, H] }> = cat(dh0, dh1, 0i32);
                let dh23: Tile<E, { [8, H] }> = cat(dh2, dh3, 0i32);
                let dh_e: Tile<E, { [16, H] }> = cat(dh01, dh23, 0i32);
                genc = mma_acc::<E, TF32, 16, H, H>(dh_e, wh.transpose(), genc);
                acc_h = mma_acc::<E, TF32, H, H, 16>(xt, dh_e, acc_h);

                let dg01: Tile<E, { [8, H] }> = cat(dg0, dg1, 0i32);
                let dg23: Tile<E, { [8, H] }> = cat(dg2, dg3, 0i32);
                let dg_e: Tile<E, { [16, H] }> = cat(dg01, dg23, 0i32);
                genc = mma_acc::<E, TF32, 16, H, H>(dg_e, wg.transpose(), genc);
                acc_g = mma_acc::<E, TF32, H, H, 16>(xt, dg_e, acc_g);

                let o2: Tile<E, { [16, O] }> = po.load([a0b + idx, c, 0i32]).reshape(shape![16, O]);
                let genc_e: Tile<E, { [16, H] }> = convert_tile(genc);
                acc_e = mma_acc::<E, TF32, O, H, 16>(o2.transpose(), genc_e, acc_e);
                continue;
            }
            continue;
        }
        dwh_o.store(acc_h.reshape(shape![1, H, H]));
        dwg_o.store(acc_g.reshape(shape![1, H, H]));
        dwp_o.store(acc_p.reshape(shape![1, H, H]));
        let kid: Tile<i32, { [O] }> = iota(shape![O]);
        let odim: Tile<i32, { [O] }> = obs_dim.broadcast(shape![O]);
        let one: Tile<f32, { [O] }> = constant(1.0f32, shape![O]);
        let zero: Tile<f32, { [O] }> = constant(0.0f32, shape![O]);
        let keep: Tile<f32, { [O] }> = select(lt_tile(kid, odim), one, zero);
        let keep2: Tile<f32, { [O, H] }> = keep.reshape(shape![O, 1]).broadcast(shape![O, H]);
        dwe_o.store((acc_e * keep2).reshape(shape![1, O, H]));
    }

    /// General recurrent rollout and read-only horizon bootstrap with an exact timeout value.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mingru_infer_with_final<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const VALUE: i32,
        const UPDATE_H: bool,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        h1_io: &mut Tensor<E, { [BM, H] }>,
        h2_io: &mut Tensor<E, { [BM, H] }>,
        aux: &mut Tensor<f32, { [BG, TB, 8] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        final_obs: &Tensor<f32, { [-1, O] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        row_b0: i32,
        previous: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let tm = term.partition(shape![BM, 1]).load([rb, 0i32]);
        let tr = trunc.partition(shape![BM, 1]).load([rb, 0i32]);
        let h1_f: Tile<f32, { [BM, H] }> = convert_tile(load_tile_mut(h1_io));
        let h2_f: Tile<f32, { [BM, H] }> = convert_tile(load_tile_mut(h2_io));
        record_timeout::<E, TF32, BM, BG, B, TB, H, O, 16, VALUE>(
            aux,
            final_obs,
            w_all,
            h1_f,
            h2_f,
            tr - tm,
            rb,
            previous,
        );
        let o = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, shape![BM, 1]);
        let keep: Tile<f32, { [BM, H] }> = (one - max_tile(tm, tr)).broadcast(shape![BM, H]);
        let (dec, h1, h2) = decode_step::<E, TF32, BM, H, O, 16>(o_e, h1_f, h2_f, keep, w_all);
        dec_out.store(dec);
        if UPDATE_H {
            let h1_o: Tile<E, { [BM, H] }> = convert_tile(h1);
            let h2_o: Tile<E, { [BM, H] }> = convert_tile(h2);
            h1_io.store(h1_o);
            h2_io.store(h2_o);
        }
    }

    /// Used when `MinGru` runs outside the specialized binary fast path (multi-action, masked, `O > 16`, or `H > 32`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mingru_infer<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
        const UPDATE_H: bool,
        const FINAL: bool,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        h1_io: &mut Tensor<E, { [BM, H] }>,
        h2_io: &mut Tensor<E, { [BM, H] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        row_b0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(shape![BM, 1]).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(shape![BM, 1]).load([rb, 0i32]);
        let active: bool = if FINAL {
            let cutoff = tr - tm;
            let cutoff_rows: Tile<f32, { [BM] }> = cutoff.reshape(shape![BM]);
            let active: Tile<f32, { [] }> = reduce_max(cutoff_rows, 0i32);
            let active: f32 = tile_to_scalar(active);
            active > 0.0f32
        } else {
            true
        };
        if active {
            let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
            let done: Tile<f32, { [BM, 1] }> = if FINAL { zero } else { max_tile(tm, tr) };
            let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, shape![BM, 1]);
            let keep: Tile<f32, { [BM, H] }> = (one1 - done).broadcast(shape![BM, H]);
            let h1_raw: Tile<E, { [BM, H] }> = load_tile_mut(h1_io);
            let h2_raw: Tile<E, { [BM, H] }> = load_tile_mut(h2_io);
            let h1_f: Tile<f32, { [BM, H] }> = convert_tile(h1_raw);
            let h2_f: Tile<f32, { [BM, H] }> = convert_tile(h2_raw);
            let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
            let (dec_v, h1, h2) =
                decode_step::<E, TF32, BM, H, O, 16>(o_e, h1_f, h2_f, keep, w_all);
            dec_out.store(dec_v);
            if UPDATE_H {
                let h1_o: Tile<E, { [BM, H] }> = convert_tile(h1);
                let h2_o: Tile<E, { [BM, H] }> = convert_tile(h2);
                h1_io.store(h1_o);
                h2_io.store(h2_o);
            }
        }
    }
}

pub use mingru_k::*;
