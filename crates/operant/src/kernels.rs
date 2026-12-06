//! All GPU kernels for [`crate::ppo::Ppo`], written in pure generic Rust and JIT-compiled by cuTile.
//!
//! Every rollout, forward, loss, and backward kernel is generic over `<E: ElementType>` (`bf16` or `f32`) with
//! zero `macro_rules!`:
//! - **`E = bf16`:** Native `bf16` storage, compressed `bf16` gate tiles in registers, and `bf16` Tensor Core `mma`.
//! - **`E = f32`:** Full `f32` storage/gates/accumulators and native Ampere `tf32` Tensor Core `mma`
//!   (`ftof(..., NearestAway)` -> `f32` accumulate, matching `cuBLASLt` `CUBLAS_COMPUTE_32F_FAST_TF32`).
//! - `convert_tile` is lowered by `cutile` as a zero-cost identity when `E = f32`, while `mma_acc`
//!   compiles only the active `const TF32: bool` branch (`mma` for `bf16`, `ftof(NearestAway) + mma` for `f32`).
#![allow(
    clippy::all,
    missing_debug_implementations,
    unreachable_pub,
    unused_parens
)]

#[cutile::module]
mod k {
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
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        act_out: &mut Tensor<f32, { [BM, 1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        h1_io: &mut Tensor<E, { [BM, H] }>,
        h2_io: &mut Tensor<E, { [BM, H] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        mask: &Tensor<f32, { [-1, D] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
        t: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let ph = shape![BM, H];
        let pd = shape![BM, D];
        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([pid.0, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([pid.0, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([pid.0, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([pid.0, 0i32]);
        let mk2: Tile<f32, { [BM, 2] }> = mask.partition(shape![BM, 2]).load([pid.0, 0i32]);
        let st: Tile<f32, { [BM, 8] }> = load_tile_mut(pst_io);
        let row = scalar_to_tile(0i32);
        let gtick: Tile<f32, { [BM, 1] }> = extract(st, [row, scalar_to_tile(0i32)]);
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
        let zeroh: Tile<f32, { [BM, H] }> = constant(0.0f32, ph);
        let oneh: Tile<f32, { [BM, H] }> = constant(1.0f32, ph);
        let halfh: Tile<f32, { [BM, H] }> = constant(0.5f32, ph);
        let nlog2e_h: Tile<f32, { [BM, H] }> = constant(-1.442_695f32, ph);
        let zerod: Tile<f32, { [BM, D] }> = constant(0.0f32, pd);

        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let live: Tile<f32, { [BM, 1] }> = one - done;
        let ret_n: Tile<f32, { [BM, 1] }> = ep_ret + r;
        let ret_sum_n: Tile<f32, { [BM, 1] }> = ret_sum + done * ret_n;
        let len_sum_n: Tile<f32, { [BM, 1] }> = len_sum + done * tick;
        let ep_cnt_n: Tile<f32, { [BM, 1] }> = ep_cnt + done;
        let ep_ret_n: Tile<f32, { [BM, 1] }> = live * ret_n;
        let tick_n: Tile<f32, { [BM, 1] }> = live * tick + one;

        let keep: Tile<f32, { [BM, H] }> = (one - tm).broadcast(ph);
        let h1_0: Tile<E, { [BM, H] }> = load_tile_mut(h1_io);
        let h2_0: Tile<E, { [BM, H] }> = load_tile_mut(h2_io);
        let h1_f: Tile<f32, { [BM, H] }> = convert_tile(h1_0);
        let h2_f: Tile<f32, { [BM, H] }> = convert_tile(h2_0);
        let mut h1: Tile<f32, { [BM, H] }> = h1_f * keep;
        let mut h2: Tile<f32, { [BM, H] }> = h2_f * keep;

        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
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

        let base_id: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let env_i: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let k1: Tile<i32, { [BM, 1] }> = constant(1_103_515_245i32, c1);
        let k2: Tile<i32, { [BM, 1] }> = constant(1_013_904_223i32, c1);
        let k3: Tile<i32, { [BM, 1] }> = constant(1_664_525i32, c1);
        let s15: Tile<i32, { [BM, 1] }> = constant(15i32, c1);
        let s8: Tile<i32, { [BM, 1] }> = constant(8i32, c1);
        let mask23: Tile<i32, { [BM, 1] }> = constant(8_388_607i32, c1);
        let inv23: Tile<f32, { [BM, 1] }> = constant(0.000_000_119_209_29f32, c1);
        let gt_i: Tile<i32, { [BM, 1] }> = convert_tile(gtick);
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (gt_i * k2);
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
        let tm_e: Tile<E, { [BM, 1] }> = convert_tile(tm);
        let mut tp = term_out.partition_mut(shape![BG, B, 1]);
        tp.store(tm_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
        act_out.store(act);

        let s01: Tile<f32, { [BM, 2] }> = cat(gtick + one, tick_n, 1i32);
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

    /// Vectorized `BT = 4` (`16` rows/chunk) binary sequence GAE + PPO loss (`grid = (mb / B, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq<
        E: ElementType,
        const B: i32,
        const T: i32,
        const TB: i32,
        const TC: i32,
    >(
        gdec_o: &mut Tensor<E, { [1, TB, 16] }>,
        stats_o: &mut Tensor<f32, { [B, 16] }>,
        dec: &Tensor<f32, { [-1, TB, 16] }>,
        aux: &Tensor<f32, { [-1, TB, 8] }>,
        a0b: i32,
        gamma: f32,
        lambda: f32,
        clip: f32,
        vf_clip: f32,
        vf_coef: f32,
        ent_coef: f32,
        inv_nt: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![B, 1];
        let c16 = shape![16, 1];
        let pd = dec.partition(shape![1, 16, 16]);
        let pa = aux.partition(shape![1, 16, 8]);
        let z0 = scalar_to_tile(0i32);

        let zero16: Tile<f32, { [16, 1] }> = constant(0.0f32, c16);
        let one16: Tile<f32, { [16, 1] }> = constant(1.0f32, c16);
        let half16: Tile<f32, { [16, 1] }> = constant(0.5f32, c16);
        let log2e16: Tile<f32, { [16, 1] }> = constant(1.442_695f32, c16);
        let lo16: Tile<f32, { [16, 1] }> = one16 - clip.broadcast(c16);
        let hi16: Tile<f32, { [16, 1] }> = one16 + clip.broadcast(c16);
        let vfc16: Tile<f32, { [16, 1] }> = vf_clip.broadcast(c16);
        let nvfc16: Tile<f32, { [16, 1] }> = zero16 - vfc16;
        let vfk16: Tile<f32, { [16, 1] }> = vf_coef.broadcast(c16);
        let entk16: Tile<f32, { [16, 1] }> = ent_coef.broadcast(c16);
        let invn16: Tile<f32, { [16, 1] }> = inv_nt.broadcast(c16);
        let clipk16: Tile<f32, { [16, 1] }> = clip.broadcast(c16);
        let z4_16: Tile<f32, { [16, 4] }> = constant(0.0f32, shape![16, 4]);
        let z8_16: Tile<f32, { [16, 8] }> = constant(0.0f32, shape![16, 8]);

        let zero: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [B, 1] }> = constant(1.0f32, c1);
        let gm: Tile<f32, { [B, 1] }> = gamma.broadcast(c1);
        let lm: Tile<f32, { [B, 1] }> = lambda.broadcast(c1);
        let z2: Tile<f32, { [B, 2] }> = constant(0.0f32, shape![B, 2]);
        let z4: Tile<f32, { [B, 4] }> = constant(0.0f32, shape![B, 4]);

        let mut next_v: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut next_r: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut next_d: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut lastlam: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_pg: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_vf: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_en: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_kl: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_cf: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_ret: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_ret2: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_err: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_err2: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut gp16 = gdec_o.partition_mut(shape![1, 16, 16]);

        for cc in 0i32..TC {
            let c = (TC - 1i32) - cc;
            let d16: Tile<f32, { [16, 16] }> = pd.load([pid.0, c, 0i32]).reshape(shape![16, 16]);
            let l0: Tile<f32, { [16, 1] }> = extract(d16, [z0, scalar_to_tile(0i32)]);
            let l1: Tile<f32, { [16, 1] }> = extract(d16, [z0, scalar_to_tile(1i32)]);
            let v: Tile<f32, { [16, 1] }> = extract(d16, [z0, scalar_to_tile(2i32)]);

            let a8: Tile<f32, { [16, 8] }> = pa.load([a0b + pid.0, c, 0i32]).reshape(shape![16, 8]);
            let act: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(0i32)]);
            let old_lp: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(1i32)]);
            let old_v: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(2i32)]);
            let rew: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(3i32)]);
            let trm: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(4i32)]);

            let mxl: Tile<f32, { [16, 1] }> = max_tile(l0, l1);
            let e0: Tile<f32, { [16, 1] }> = exp2((l0 - mxl) * log2e16, ftz::Enabled);
            let e1: Tile<f32, { [16, 1] }> = exp2((l1 - mxl) * log2e16, ftz::Enabled);
            let den: Tile<f32, { [16, 1] }> = e0 + e1;
            let logz: Tile<f32, { [16, 1] }> = mxl + log(den);
            let lp0: Tile<f32, { [16, 1] }> = l0 - logz;
            let lp1: Tile<f32, { [16, 1] }> = l1 - logz;
            let p0: Tile<f32, { [16, 1] }> = e0 / den;
            let p1: Tile<f32, { [16, 1] }> = e1 / den;
            let ent: Tile<f32, { [16, 1] }> = zero16 - (p0 * lp0 + p1 * lp1);
            let right: Tile<bool, { [16, 1] }> = gt_tile(act, half16);
            let new_lp: Tile<f32, { [16, 1] }> = select(right, lp1, lp0);
            let ind1: Tile<f32, { [16, 1] }> = select(right, one16, zero16);
            let ind0: Tile<f32, { [16, 1] }> = one16 - ind1;

            let v3: Tile<f32, { [4, B, 1] }> = v.reshape(shape![4, B, 1]);
            let r3: Tile<f32, { [4, B, 1] }> = rew.reshape(shape![4, B, 1]);
            let d3: Tile<f32, { [4, B, 1] }> = trm.reshape(shape![4, B, 1]);

            let v_3e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(3i32), z0, z0]);
            let r_3e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(3i32), z0, z0]);
            let d_3e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(3i32), z0, z0]);
            let v_3: Tile<f32, { [B, 1] }> = v_3e.reshape(c1);
            let r_3: Tile<f32, { [B, 1] }> = r_3e.reshape(c1);
            let d_3: Tile<f32, { [B, 1] }> = d_3e.reshape(c1);
            let mut adv3: Tile<f32, { [B, 1] }> = zero;
            if c < (TC - 1i32) {
                let nnt: Tile<f32, { [B, 1] }> = one - next_d;
                let delta: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt - v_3;
                lastlam = delta + gm * lm * lastlam * nnt;
                adv3 = lastlam;
            }
            next_v = v_3;
            next_r = r_3;
            next_d = d_3;

            let v_2e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(2i32), z0, z0]);
            let r_2e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(2i32), z0, z0]);
            let d_2e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(2i32), z0, z0]);
            let v_2: Tile<f32, { [B, 1] }> = v_2e.reshape(c1);
            let r_2: Tile<f32, { [B, 1] }> = r_2e.reshape(c1);
            let d_2: Tile<f32, { [B, 1] }> = d_2e.reshape(c1);
            let nnt2: Tile<f32, { [B, 1] }> = one - next_d;
            let delta2: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt2 - v_2;
            lastlam = delta2 + gm * lm * lastlam * nnt2;
            let adv2: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_2;
            next_r = r_2;
            next_d = d_2;

            let v_1e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(1i32), z0, z0]);
            let r_1e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(1i32), z0, z0]);
            let d_1e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(1i32), z0, z0]);
            let v_1: Tile<f32, { [B, 1] }> = v_1e.reshape(c1);
            let r_1: Tile<f32, { [B, 1] }> = r_1e.reshape(c1);
            let d_1: Tile<f32, { [B, 1] }> = d_1e.reshape(c1);
            let nnt1: Tile<f32, { [B, 1] }> = one - next_d;
            let delta1: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt1 - v_1;
            lastlam = delta1 + gm * lm * lastlam * nnt1;
            let adv1: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_1;
            next_r = r_1;
            next_d = d_1;

            let v_0e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(0i32), z0, z0]);
            let r_0e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(0i32), z0, z0]);
            let d_0e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(0i32), z0, z0]);
            let v_0: Tile<f32, { [B, 1] }> = v_0e.reshape(c1);
            let r_0: Tile<f32, { [B, 1] }> = r_0e.reshape(c1);
            let d_0: Tile<f32, { [B, 1] }> = d_0e.reshape(c1);
            let nnt0: Tile<f32, { [B, 1] }> = one - next_d;
            let delta0: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt0 - v_0;
            lastlam = delta0 + gm * lm * lastlam * nnt0;
            let adv0: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_0;
            next_r = r_0;
            next_d = d_0;

            let adv01: Tile<f32, { [8, 1] }> = cat(adv0, adv1, 0i32);
            let adv23: Tile<f32, { [8, 1] }> = cat(adv2, adv3, 0i32);
            let adv: Tile<f32, { [16, 1] }> = cat(adv01, adv23, 0i32);
            let ret: Tile<f32, { [16, 1] }> = v + adv;

            let logratio: Tile<f32, { [16, 1] }> = new_lp - old_lp;
            let ratio: Tile<f32, { [16, 1] }> = exp2(logratio * log2e16, ftz::Enabled);
            let ratio_c: Tile<f32, { [16, 1] }> = min_tile(max_tile(ratio, lo16), hi16);
            let wa: Tile<f32, { [16, 1] }> = zero16 - adv;
            let pg1: Tile<f32, { [16, 1] }> = wa * ratio;
            let pg2: Tile<f32, { [16, 1] }> = wa * ratio_c;
            let pg_loss: Tile<f32, { [16, 1] }> = max_tile(pg1, pg2);
            let outside_lo: Tile<bool, { [16, 1] }> = le_tile(ratio, lo16);
            let outside_hi: Tile<bool, { [16, 1] }> = ge_tile(ratio, hi16);
            let out_f: Tile<f32, { [16, 1] }> = max_tile(
                select(outside_lo, one16, zero16),
                select(outside_hi, one16, zero16),
            );
            let clipped_wins: Tile<f32, { [16, 1] }> = select(gt_tile(pg2, pg1), one16, zero16);
            let kill: Tile<f32, { [16, 1] }> = clipped_wins * out_f;
            let d_ratio: Tile<f32, { [16, 1] }> = wa * invn16 * (one16 - kill);
            let d_newlp: Tile<f32, { [16, 1] }> = d_ratio * ratio;

            let v_err: Tile<f32, { [16, 1] }> = v - old_v;
            let v_cl: Tile<f32, { [16, 1] }> = old_v + min_tile(max_tile(v_err, nvfc16), vfc16);
            let vu: Tile<f32, { [16, 1] }> = (v - ret) * (v - ret);
            let vc: Tile<f32, { [16, 1] }> = (v_cl - ret) * (v_cl - ret);
            let v_loss: Tile<f32, { [16, 1] }> = half16 * max_tile(vu, vc);
            let use_u: Tile<f32, { [16, 1] }> = select(gt_tile(vc, vu), zero16, one16);
            let g_v: Tile<f32, { [16, 1] }> = invn16 * vfk16 * (v - ret) * use_u;

            let d_ent: Tile<f32, { [16, 1] }> = zero16 - invn16 * entk16;
            let g0: Tile<f32, { [16, 1] }> =
                (ind0 - p0) * d_newlp + d_ent * p0 * (zero16 - ent - lp0);
            let g1: Tile<f32, { [16, 1] }> =
                (ind1 - p1) * d_newlp + d_ent * p1 * (zero16 - ent - lp1);
            let g01: Tile<f32, { [16, 2] }> = cat(g0, g1, 1i32);
            let g2z: Tile<f32, { [16, 2] }> = cat(g_v, zero16, 1i32);
            let g03: Tile<f32, { [16, 4] }> = cat(g01, g2z, 1i32);
            let g07: Tile<f32, { [16, 8] }> = cat(g03, z4_16, 1i32);
            let g015_f: Tile<f32, { [16, 16] }> = cat(g07, z8_16, 1i32);
            let g015: Tile<E, { [16, 16] }> = convert_tile(g015_f);
            gp16.store(g015.reshape(shape![1, 16, 16]), [0i32, c, 0i32]);

            let pg3: Tile<f32, { [4, B, 1] }> = (pg_loss * invn16).reshape(shape![4, B, 1]);
            let vf3: Tile<f32, { [4, B, 1] }> = (v_loss * invn16).reshape(shape![4, B, 1]);
            let en3: Tile<f32, { [4, B, 1] }> = (ent * invn16).reshape(shape![4, B, 1]);
            let kl3: Tile<f32, { [4, B, 1] }> =
                (((ratio - one16) - logratio) * invn16).reshape(shape![4, B, 1]);
            let cf3: Tile<f32, { [4, B, 1] }> =
                (select(gt_tile(absf(ratio - one16), clipk16), one16, zero16) * invn16)
                    .reshape(shape![4, B, 1]);
            let ret3: Tile<f32, { [4, B, 1] }> = (ret * invn16).reshape(shape![4, B, 1]);
            let ret23: Tile<f32, { [4, B, 1] }> = (ret * ret * invn16).reshape(shape![4, B, 1]);
            let err3: Tile<f32, { [4, B, 1] }> = (adv * invn16).reshape(shape![4, B, 1]);
            let err23: Tile<f32, { [4, B, 1] }> = (vu * invn16).reshape(shape![4, B, 1]);
            let pg_s: Tile<f32, { [B, 1] }> = reduce_sum(pg3, 0i32);
            let vf_s: Tile<f32, { [B, 1] }> = reduce_sum(vf3, 0i32);
            let en_s: Tile<f32, { [B, 1] }> = reduce_sum(en3, 0i32);
            let kl_s: Tile<f32, { [B, 1] }> = reduce_sum(kl3, 0i32);
            let cf_s: Tile<f32, { [B, 1] }> = reduce_sum(cf3, 0i32);
            let ret_s: Tile<f32, { [B, 1] }> = reduce_sum(ret3, 0i32);
            let ret2_s: Tile<f32, { [B, 1] }> = reduce_sum(ret23, 0i32);
            let err_s: Tile<f32, { [B, 1] }> = reduce_sum(err3, 0i32);
            let err2_s: Tile<f32, { [B, 1] }> = reduce_sum(err23, 0i32);
            s_pg = s_pg + pg_s;
            s_vf = s_vf + vf_s;
            s_en = s_en + en_s;
            s_kl = s_kl + kl_s;
            s_cf = s_cf + cf_s;
            s_ret = s_ret + ret_s;
            s_ret2 = s_ret2 + ret2_s;
            s_err = s_err + err_s;
            s_err2 = s_err2 + err2_s;
            continue;
        }

        let s01: Tile<f32, { [B, 2] }> = cat(s_pg, s_vf, 1i32);
        let s23: Tile<f32, { [B, 2] }> = cat(s_en, s_kl, 1i32);
        let s03: Tile<f32, { [B, 4] }> = cat(s01, s23, 1i32);
        let s45: Tile<f32, { [B, 2] }> = cat(s_cf, s_ret, 1i32);
        let s67: Tile<f32, { [B, 2] }> = cat(s_ret2, s_err2, 1i32);
        let s47: Tile<f32, { [B, 4] }> = cat(s45, s67, 1i32);
        let s07: Tile<f32, { [B, 8] }> = cat(s03, s47, 1i32);
        let s89: Tile<f32, { [B, 2] }> = cat(s_err, zero, 1i32);
        let s811: Tile<f32, { [B, 4] }> = cat(s89, z2, 1i32);
        let s815: Tile<f32, { [B, 8] }> = cat(s811, z4, 1i32);
        let s015: Tile<f32, { [B, 16] }> = cat(s07, s815, 1i32);
        stats_o.store(s015);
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

    /// Copy `[N, F]` rows (`f32` or `bf16` recurrent state / env initial observations).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn copy_row<E: ElementType, const B: i32, const F: i32>(
        out: &mut Tensor<E, { [B, F] }>,
        src: &Tensor<E, { [-1, F] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<E, { [B, F] }> = src.partition(shape![B, F]).load([pid.0, 0i32]);
        out.store(t);
    }

    /// Copies contiguous `[N_dst, F]` rows starting at block `block_start` from `src` into `dst`.
    /// Grid: `(N_dst / BM, 1, 1)`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn copy_rows_from<const BM: i32, const F: i32>(
        dst: &mut Tensor<f32, { [BM, F] }>,
        src: &Tensor<f32, { [-1, F] }>,
        block_start: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<f32, { [BM, F] }> = src
            .partition(shape![BM, F])
            .load([pid.0 + block_start, 0i32]);
        dst.store(t);
    }

    /// Copies all rows of `src` into `dst` at block range `[block_start, block_end)`.
    /// Grid: `(N_dst / BM, 1, 1)`. Blocks outside `[block_start, block_end)` are no-ops.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn copy_rows_into<const BM: i32, const F: i32>(
        dst: &mut Tensor<f32, { [BM, F] }>,
        src: &Tensor<f32, { [-1, F] }>,
        block_start: i32,
        block_end: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.0 >= block_start && pid.0 < block_end {
            let t: Tile<f32, { [BM, F] }> = src
                .partition(shape![BM, F])
                .load([pid.0 - block_start, 0i32]);
            dst.store(t);
        }
    }

    /// Cosine learning-rate schedule evaluated on the device: `lr = min + 0.5 (base - min)(1 + cos(pi it / total))`,
    /// then `it += 1` (one call per training iteration).
    #[cutile::entry()]
    pub fn lr_sched(
        lr_o: &mut Tensor<f32, { [1] }>,
        it: &mut Tensor<f32, { [1] }>,
        base: f32,
        min_lr: f32,
        total: f32,
    ) {
        let i: Tile<f32, { [1] }> = load_tile_mut(it);
        let u: Tile<f32, { [1] }> = i / total.broadcast(shape![1]);
        let pi: Tile<f32, { [1] }> = constant(3.141_592_7f32, shape![1]);
        let half: Tile<f32, { [1] }> = constant(0.5f32, shape![1]);
        let one: Tile<f32, { [1] }> = constant(1.0f32, shape![1]);
        let mn: Tile<f32, { [1] }> = min_lr.broadcast(shape![1]);
        let bs: Tile<f32, { [1] }> = base.broadcast(shape![1]);
        lr_o.store(mn + half * (bs - mn) * (one + cos(pi * u)));
        it.store(i + one);
    }

    /// Single-block sums of the 16 diagnostic columns of `stats` into `out[16]`.
    #[cutile::entry()]
    pub fn loss_sums<const BS: i32, const N: i32>(
        out: &mut Tensor<f32, { [16] }>,
        stats: &Tensor<f32, { [-1, 16] }>,
    ) {
        let part = stats.partition(shape![BS, 16]);
        let mut acc: Tile<f32, { [16] }> = constant(0.0f32, shape![16]);
        for i in 0i32..(N / BS) {
            let t: Tile<f32, { [BS, 16] }> = part.load([i, 0i32]);
            let r: Tile<f32, { [16] }> = reduce_sum(t, 0i32);
            acc = acc + r;
            continue;
        }
        out.store(acc);
    }

    /// Accumulates per-step custom environment metrics into per-slot running (`m_cur`) and
    /// completed-episode (`m_tot`) totals (`grid = (A / BM, 1, 1)`, `M in {1, 2, 4, 8, 16}`).
    ///
    /// Runs right before `Env::record_step` so completed-episode boundaries match `pst` (`[A, 8]`)
    /// step-for-step.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn accum_metrics<const BM: i32, const M: i32>(
        m_cur: &mut Tensor<f32, { [BM, M] }>,
        m_tot: &mut Tensor<f32, { [BM, M] }>,
        step_m: &Tensor<f32, { [-1, M] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let cm = shape![BM, M];
        let zero1: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let zerom: Tile<f32, { [BM, M] }> = constant(0.0f32, cm);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([pid.0, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([pid.0, 0i32]);
        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let is_done1: Tile<bool, { [BM, 1] }> = gt_tile(done, zero1);
        let is_done: Tile<bool, { [BM, M] }> = is_done1.broadcast(cm);
        let cur: Tile<f32, { [BM, M] }> = load_tile_mut(m_cur);
        let tot: Tile<f32, { [BM, M] }> = load_tile_mut(m_tot);
        let sm: Tile<f32, { [BM, M] }> = step_m.partition(cm).load([pid.0, 0i32]);
        let acc: Tile<f32, { [BM, M] }> = cur + sm;
        let tot_n: Tile<f32, { [BM, M] }> = select(is_done, tot + acc, tot);
        let cur_n: Tile<f32, { [BM, M] }> = select(is_done, zerom, acc);
        m_tot.store(tot_n);
        m_cur.store(cur_n);
    }

    /// Device-side `f64` reduction of completed-episode totals from compact `pst: [A, 8]` (cols `4..8`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ep_totals_f64<const BS: i32, const A: i32>(
        out: &mut Tensor<f64, { [4] }>,
        pst: &Tensor<f32, { [-1, 8] }>,
    ) {
        let pe = pst.partition(shape![BS, 4]);
        let mut acc: Tile<f64, { [4] }> = constant(0.0f64, shape![4]);
        for i in 0i32..(A / BS) {
            let t32: Tile<f32, { [BS, 4] }> = pe.load([i, 1i32]);
            let t64: Tile<f64, { [BS, 4] }> = convert_tile(t32);
            let r64: Tile<f64, { [4] }> = reduce_sum(t64, 0i32);
            acc = acc + r64;
            continue;
        }
        out.store(acc);
    }

    /// Model-agnostic masked categorical rollout sampler, episode tracker, and block-time-major recorder.
    /// Supports `N_ACT` in `2..=15` (value at column `N_ACT` of `dec`), honors `mask[A, 0..N_ACT]`,
    /// and writes `mask_out` when `SAVE_MASK = true`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn sample_categorical<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
        const N_ACT: i32,
        const SAVE_MASK: bool,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        mask_out: &mut Tensor<f32, { [BG, TB, 16] }>,
        act_out: &mut Tensor<f32, { [BM, 1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        mask: &Tensor<f32, { [-1, 16] }>,
        t: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let c16 = shape![BM, 16];
        let row = scalar_to_tile(0i32);

        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([pid.0, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([pid.0, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([pid.0, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([pid.0, 0i32]);
        let mk: Tile<f32, { [BM, 16] }> = mask.partition(c16).load([pid.0, 0i32]);
        let d: Tile<f32, { [BM, 16] }> = dec.partition(c16).load([pid.0, 0i32]);

        let zero1: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half1: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let qtr1: Tile<f32, { [BM, 1] }> = constant(0.25f32, c1);
        let zero16: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let one16: Tile<f32, { [BM, 16] }> = constant(1.0f32, c16);
        let half16: Tile<f32, { [BM, 16] }> = constant(0.5f32, c16);
        let neg16: Tile<f32, { [BM, 16] }> = constant(-1.0e9f32, c16);
        let log2e16: Tile<f32, { [BM, 16] }> = constant(1.442_695f32, c16);

        let pst: Tile<f32, { [BM, 8] }> = load_tile_mut(pst_io);
        let elen: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(0i32)]);
        let eret: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(1i32)]);
        let tick: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(2i32)]);
        let tot_l: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(4i32)]);
        let tot_c: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(5i32)]);
        let tot_r: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(6i32)]);

        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let is_done: Tile<bool, { [BM, 1] }> = gt_tile(done, zero1);
        let elen1: Tile<f32, { [BM, 1] }> = elen + one1;
        let eret1: Tile<f32, { [BM, 1] }> = eret + r;
        let has_step: Tile<bool, { [BM, 1] }> = gt_tile(tick, zero1);
        let elen_s: Tile<f32, { [BM, 1] }> = select(has_step, elen1, elen);
        let eret_s: Tile<f32, { [BM, 1] }> = select(has_step, eret1, eret);
        let tot_l_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_l + elen_s, tot_l);
        let tot_c_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_c + one1, tot_c);
        let tot_r_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_r + eret_s, tot_r);
        let elen_n: Tile<f32, { [BM, 1] }> = select(is_done, zero1, elen_s);
        let eret_n: Tile<f32, { [BM, 1] }> = select(is_done, zero1, eret_s);

        let col_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col: Tile<i32, { [BM, 16] }> = col_1d.reshape(shape![1, 16]).broadcast(c16);
        let in_range: Tile<bool, { [BM, 16] }> = lt_tile(col, N_ACT.broadcast(c16));
        let mk_ok: Tile<f32, { [BM, 16] }> = select(gt_tile(mk, half16), one16, zero16);
        let valid_f: Tile<f32, { [BM, 16] }> = select(in_range, mk_ok, zero16);
        let valid: Tile<bool, { [BM, 16] }> = gt_tile(valid_f, half16);
        let logits: Tile<f32, { [BM, 16] }> = select(valid, d, neg16);
        let mxl_r: Tile<f32, { [BM] }> = reduce_max(logits, 1i32);
        let mxl: Tile<f32, { [BM, 16] }> = mxl_r.reshape(c1).broadcast(c16);
        let exps: Tile<f32, { [BM, 16] }> =
            select(valid, exp2((logits - mxl) * log2e16, ftz::Enabled), zero16);
        let den_r: Tile<f32, { [BM] }> = reduce_sum(exps, 1i32);
        let den1: Tile<f32, { [BM, 1] }> = den_r.reshape(c1);
        let logz: Tile<f32, { [BM, 16] }> = mxl + log(den1).broadcast(c16);
        let lp_all: Tile<f32, { [BM, 16] }> = logits - logz;
        let probs: Tile<f32, { [BM, 16] }> = exps / den1.broadcast(c16);

        let is_val: Tile<bool, { [BM, 16] }> = eq_tile(col, N_ACT.broadcast(c16));
        let val_sel: Tile<f32, { [BM, 16] }> = select(is_val, d, zero16);
        let val_r: Tile<f32, { [BM] }> = reduce_sum(val_sel, 1i32);
        let val: Tile<f32, { [BM, 1] }> = val_r.reshape(c1);

        let base_id: Tile<i32, { [BM] }> = (pid.0 * BM).broadcast(shape![BM]);
        let lane_id: Tile<i32, { [BM] }> = iota(shape![BM]);
        let env_i: Tile<i32, { [BM, 1] }> = (base_id + lane_id).reshape(c1);
        let tick_i: Tile<i32, { [BM, 1] }> = convert_tile(tick);
        let k1: Tile<i32, { [BM, 1] }> = constant(1_103_515_245i32, c1);
        let k2: Tile<i32, { [BM, 1] }> = constant(1_013_904_223i32, c1);
        let k3: Tile<i32, { [BM, 1] }> = constant(1_664_525i32, c1);
        let s15: Tile<i32, { [BM, 1] }> = constant(15i32, c1);
        let s8: Tile<i32, { [BM, 1] }> = constant(8i32, c1);
        let mask23: Tile<i32, { [BM, 1] }> = constant(8_388_607i32, c1);
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (tick_i * k2);
        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let uf: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let u: Tile<f32, { [BM, 1] }> = uf * constant(1.192_092_9e-7f32, c1);

        let mut cdf: Tile<f32, { [BM, 1] }> = zero1;
        let mut act_f: Tile<f32, { [BM, 1] }> = zero1;
        let mut picked: Tile<f32, { [BM, 1] }> = zero1;
        let mut last_leg: Tile<f32, { [BM, 1] }> = zero1;
        for a in 0i32..N_ACT {
            let is_a: Tile<bool, { [BM, 16] }> = eq_tile(col, a.broadcast(c16));
            let pa_sel: Tile<f32, { [BM, 16] }> = select(is_a, probs, zero16);
            let pa_r: Tile<f32, { [BM] }> = reduce_sum(pa_sel, 1i32);
            let pa: Tile<f32, { [BM, 1] }> = pa_r.reshape(c1);
            let la_sel: Tile<f32, { [BM, 16] }> = select(is_a, valid_f, zero16);
            let la_r: Tile<f32, { [BM] }> = reduce_sum(la_sel, 1i32);
            let la: Tile<f32, { [BM, 1] }> = la_r.reshape(c1);
            let af: Tile<f32, { [BM, 1] }> = convert_tile(a.broadcast(c1));
            last_leg = select(gt_tile(la, half1), af, last_leg);
            cdf = cdf + pa;
            let hit_cdf: Tile<f32, { [BM, 1] }> = select(gt_tile(cdf, u), one1, zero1);
            let take_f: Tile<f32, { [BM, 1] }> = select(gt_tile(picked, half1), zero1, hit_cdf);
            act_f = select(gt_tile(take_f, half1), af, act_f);
            picked = max_tile(picked, take_f);
            continue;
        }
        act_f = select(gt_tile(picked, half1), act_f, last_leg);
        let act_i1: Tile<i32, { [BM, 1] }> = convert_tile(act_f + qtr1);
        let act_i: Tile<i32, { [BM, 16] }> = act_i1.broadcast(c16);
        let is_taken: Tile<bool, { [BM, 16] }> = eq_tile(col, act_i);
        let lp_sel: Tile<f32, { [BM, 16] }> = select(is_taken, lp_all, zero16);
        let logp_r: Tile<f32, { [BM] }> = reduce_sum(lp_sel, 1i32);
        let logp: Tile<f32, { [BM, 1] }> = logp_r.reshape(c1);

        act_out.store(act_f);

        let p01: Tile<f32, { [BM, 2] }> = cat(elen_n, eret_n, 1i32);
        let p23: Tile<f32, { [BM, 2] }> = cat(tick + one1, zero1, 1i32);
        let p03: Tile<f32, { [BM, 4] }> = cat(p01, p23, 1i32);
        let p45: Tile<f32, { [BM, 2] }> = cat(tot_l_n, tot_c_n, 1i32);
        let p67: Tile<f32, { [BM, 2] }> = cat(tot_r_n, zero1, 1i32);
        let p47: Tile<f32, { [BM, 4] }> = cat(p45, p67, 1i32);
        let pst_n: Tile<f32, { [BM, 8] }> = cat(p03, p47, 1i32);
        pst_io.store(pst_n);

        let a01: Tile<f32, { [BM, 2] }> = cat(act_f, logp, 1i32);
        let a23: Tile<f32, { [BM, 2] }> = cat(val, r, 1i32);
        let a03: Tile<f32, { [BM, 4] }> = cat(a01, a23, 1i32);
        let a45: Tile<f32, { [BM, 2] }> = cat(tm, zero1, 1i32);
        let a67: Tile<f32, { [BM, 2] }> = cat(zero1, zero1, 1i32);
        let a47: Tile<f32, { [BM, 4] }> = cat(a45, a67, 1i32);
        let a07: Tile<f32, { [BM, 8] }> = cat(a03, a47, 1i32);

        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        let tm_e: Tile<E, { [BM, 1] }> = convert_tile(tm);
        obs_out
            .partition_mut(shape![BG, B, O])
            .store(o_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);
        aux_out
            .partition_mut(shape![BG, B, 8])
            .store(a07.reshape(shape![BG, B, 8]), [0i32, t, 0i32]);
        term_out
            .partition_mut(shape![BG, B, 1])
            .store(tm_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
        if SAVE_MASK {
            mask_out
                .partition_mut(shape![BG, B, 16])
                .store(mk.reshape(shape![BG, B, 16]), [0i32, t, 0i32]);
        }
    }

    /// Vectorized `BT = 4` (`16` rows/chunk) general masked categorical (`2..=15` actions) sequence GAE + PPO loss.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_cat<
        E: ElementType,
        const B: i32,
        const T: i32,
        const TB: i32,
        const TC: i32,
        const N_ACT: i32,
    >(
        gdec_o: &mut Tensor<E, { [1, TB, 16] }>,
        stats_o: &mut Tensor<f32, { [B, 16] }>,
        dec: &Tensor<f32, { [-1, TB, 16] }>,
        aux: &Tensor<f32, { [-1, TB, 8] }>,
        mask: &Tensor<f32, { [-1, TB, 16] }>,
        a0b: i32,
        gamma: f32,
        lambda: f32,
        clip: f32,
        vf_clip: f32,
        vf_coef: f32,
        ent_coef: f32,
        inv_nt: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![B, 1];
        let c16 = shape![16, 1];
        let c16x16 = shape![16, 16];
        let pd = dec.partition(shape![1, 16, 16]);
        let pa = aux.partition(shape![1, 16, 8]);
        let pm = mask.partition(shape![1, 16, 16]);
        let z0 = scalar_to_tile(0i32);

        let zero16: Tile<f32, { [16, 1] }> = constant(0.0f32, c16);
        let one16: Tile<f32, { [16, 1] }> = constant(1.0f32, c16);
        let half16: Tile<f32, { [16, 1] }> = constant(0.5f32, c16);
        let qtr16: Tile<f32, { [16, 1] }> = constant(0.25f32, c16);
        let log2e16: Tile<f32, { [16, 1] }> = constant(1.442_695f32, c16);
        let zero16x16: Tile<f32, { [16, 16] }> = constant(0.0f32, c16x16);
        let one16x16: Tile<f32, { [16, 16] }> = constant(1.0f32, c16x16);
        let half16x16: Tile<f32, { [16, 16] }> = constant(0.5f32, c16x16);
        let neg16x16: Tile<f32, { [16, 16] }> = constant(-1.0e9f32, c16x16);
        let log2e16x16: Tile<f32, { [16, 16] }> = constant(1.442_695f32, c16x16);
        let col_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col: Tile<i32, { [16, 16] }> = col_1d.reshape(shape![1, 16]).broadcast(c16x16);
        let in_range: Tile<bool, { [16, 16] }> = lt_tile(col, N_ACT.broadcast(c16x16));
        let is_val: Tile<bool, { [16, 16] }> = eq_tile(col, N_ACT.broadcast(c16x16));

        let lo16: Tile<f32, { [16, 1] }> = one16 - clip.broadcast(c16);
        let hi16: Tile<f32, { [16, 1] }> = one16 + clip.broadcast(c16);
        let vfc16: Tile<f32, { [16, 1] }> = vf_clip.broadcast(c16);
        let nvfc16: Tile<f32, { [16, 1] }> = zero16 - vfc16;
        let vfk16: Tile<f32, { [16, 1] }> = vf_coef.broadcast(c16);
        let entk16: Tile<f32, { [16, 1] }> = ent_coef.broadcast(c16);
        let invn16: Tile<f32, { [16, 1] }> = inv_nt.broadcast(c16);
        let clipk16: Tile<f32, { [16, 1] }> = clip.broadcast(c16);

        let zero: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [B, 1] }> = constant(1.0f32, c1);
        let gm: Tile<f32, { [B, 1] }> = gamma.broadcast(c1);
        let lm: Tile<f32, { [B, 1] }> = lambda.broadcast(c1);
        let z2: Tile<f32, { [B, 2] }> = constant(0.0f32, shape![B, 2]);
        let z4: Tile<f32, { [B, 4] }> = constant(0.0f32, shape![B, 4]);

        let mut next_v: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut next_r: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut next_d: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut lastlam: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_pg: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_vf: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_en: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_kl: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_cf: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_ret: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_ret2: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_err: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut s_err2: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
        let mut gp16 = gdec_o.partition_mut(shape![1, 16, 16]);

        for cc in 0i32..TC {
            let c = (TC - 1i32) - cc;
            let d16: Tile<f32, { [16, 16] }> = pd.load([pid.0, c, 0i32]).reshape(c16x16);
            let a8: Tile<f32, { [16, 8] }> = pa.load([a0b + pid.0, c, 0i32]).reshape(shape![16, 8]);
            let mk: Tile<f32, { [16, 16] }> = pm.load([a0b + pid.0, c, 0i32]).reshape(c16x16);

            let act: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(0i32)]);
            let old_lp: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(1i32)]);
            let old_v: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(2i32)]);
            let rew: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(3i32)]);
            let trm: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(4i32)]);

            let mk_ok: Tile<f32, { [16, 16] }> =
                select(gt_tile(mk, half16x16), one16x16, zero16x16);
            let valid_f: Tile<f32, { [16, 16] }> = select(in_range, mk_ok, zero16x16);
            let valid: Tile<bool, { [16, 16] }> = gt_tile(valid_f, half16x16);
            let logits: Tile<f32, { [16, 16] }> = select(valid, d16, neg16x16);
            let mxl_r: Tile<f32, { [16] }> = reduce_max(logits, 1i32);
            let mxl: Tile<f32, { [16, 16] }> = mxl_r.reshape(c16).broadcast(c16x16);
            let exps: Tile<f32, { [16, 16] }> = select(
                valid,
                exp2((logits - mxl) * log2e16x16, ftz::Enabled),
                zero16x16,
            );
            let den_r: Tile<f32, { [16] }> = reduce_sum(exps, 1i32);
            let den: Tile<f32, { [16, 1] }> = den_r.reshape(c16);
            let logz: Tile<f32, { [16, 16] }> = mxl + log(den).broadcast(c16x16);
            let lp: Tile<f32, { [16, 16] }> = logits - logz;
            let probs: Tile<f32, { [16, 16] }> = exps / den.broadcast(c16x16);

            let act_i1: Tile<i32, { [16, 1] }> = convert_tile(act + qtr16);
            let act_i: Tile<i32, { [16, 16] }> = act_i1.broadcast(c16x16);
            let is_taken: Tile<bool, { [16, 16] }> = eq_tile(col, act_i);
            let ind: Tile<f32, { [16, 16] }> = select(is_taken, one16x16, zero16x16);
            let nlp_sel: Tile<f32, { [16, 16] }> = select(is_taken, lp, zero16x16);
            let new_lp_r: Tile<f32, { [16] }> = reduce_sum(nlp_sel, 1i32);
            let new_lp: Tile<f32, { [16, 1] }> = new_lp_r.reshape(c16);
            let ent_sel: Tile<f32, { [16, 16] }> = select(valid, probs * lp, zero16x16);
            let ent_r: Tile<f32, { [16] }> = reduce_sum(ent_sel, 1i32);
            let ent: Tile<f32, { [16, 1] }> = zero16 - ent_r.reshape(c16);
            let v_sel: Tile<f32, { [16, 16] }> = select(is_val, d16, zero16x16);
            let v_r: Tile<f32, { [16] }> = reduce_sum(v_sel, 1i32);
            let v: Tile<f32, { [16, 1] }> = v_r.reshape(c16);

            let v3: Tile<f32, { [4, B, 1] }> = v.reshape(shape![4, B, 1]);
            let r3: Tile<f32, { [4, B, 1] }> = rew.reshape(shape![4, B, 1]);
            let d3: Tile<f32, { [4, B, 1] }> = trm.reshape(shape![4, B, 1]);

            let v_3e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(3i32), z0, z0]);
            let r_3e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(3i32), z0, z0]);
            let d_3e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(3i32), z0, z0]);
            let v_3: Tile<f32, { [B, 1] }> = v_3e.reshape(c1);
            let r_3: Tile<f32, { [B, 1] }> = r_3e.reshape(c1);
            let d_3: Tile<f32, { [B, 1] }> = d_3e.reshape(c1);
            let adv3: Tile<f32, { [B, 1] }> = if cc == 0i32 {
                zero
            } else {
                let nnt: Tile<f32, { [B, 1] }> = one - next_d;
                let delta: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt - v_3;
                lastlam = delta + gm * lm * lastlam * nnt;
                lastlam
            };
            next_v = v_3;
            next_r = r_3;
            next_d = d_3;

            let v_2e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(2i32), z0, z0]);
            let r_2e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(2i32), z0, z0]);
            let d_2e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(2i32), z0, z0]);
            let v_2: Tile<f32, { [B, 1] }> = v_2e.reshape(c1);
            let r_2: Tile<f32, { [B, 1] }> = r_2e.reshape(c1);
            let d_2: Tile<f32, { [B, 1] }> = d_2e.reshape(c1);
            let nnt2: Tile<f32, { [B, 1] }> = one - next_d;
            let delta2: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt2 - v_2;
            lastlam = delta2 + gm * lm * lastlam * nnt2;
            let adv2: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_2;
            next_r = r_2;
            next_d = d_2;

            let v_1e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(1i32), z0, z0]);
            let r_1e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(1i32), z0, z0]);
            let d_1e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(1i32), z0, z0]);
            let v_1: Tile<f32, { [B, 1] }> = v_1e.reshape(c1);
            let r_1: Tile<f32, { [B, 1] }> = r_1e.reshape(c1);
            let d_1: Tile<f32, { [B, 1] }> = d_1e.reshape(c1);
            let nnt1: Tile<f32, { [B, 1] }> = one - next_d;
            let delta1: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt1 - v_1;
            lastlam = delta1 + gm * lm * lastlam * nnt1;
            let adv1: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_1;
            next_r = r_1;
            next_d = d_1;

            let v_0e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(0i32), z0, z0]);
            let r_0e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(0i32), z0, z0]);
            let d_0e: Tile<f32, { [1, B, 1] }> = extract(d3, [scalar_to_tile(0i32), z0, z0]);
            let v_0: Tile<f32, { [B, 1] }> = v_0e.reshape(c1);
            let r_0: Tile<f32, { [B, 1] }> = r_0e.reshape(c1);
            let d_0: Tile<f32, { [B, 1] }> = d_0e.reshape(c1);
            let nnt0: Tile<f32, { [B, 1] }> = one - next_d;
            let delta0: Tile<f32, { [B, 1] }> = next_r + gm * next_v * nnt0 - v_0;
            lastlam = delta0 + gm * lm * lastlam * nnt0;
            let adv0: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_0;
            next_r = r_0;
            next_d = d_0;

            let adv01: Tile<f32, { [8, 1] }> = cat(adv0, adv1, 0i32);
            let adv23: Tile<f32, { [8, 1] }> = cat(adv2, adv3, 0i32);
            let adv: Tile<f32, { [16, 1] }> = cat(adv01, adv23, 0i32);
            let ret: Tile<f32, { [16, 1] }> = v + adv;

            let logratio: Tile<f32, { [16, 1] }> = new_lp - old_lp;
            let ratio: Tile<f32, { [16, 1] }> = exp2(logratio * log2e16, ftz::Enabled);
            let ratio_c: Tile<f32, { [16, 1] }> = min_tile(max_tile(ratio, lo16), hi16);
            let wa: Tile<f32, { [16, 1] }> = zero16 - adv;
            let pg1: Tile<f32, { [16, 1] }> = wa * ratio;
            let pg2: Tile<f32, { [16, 1] }> = wa * ratio_c;
            let pg_loss: Tile<f32, { [16, 1] }> = max_tile(pg1, pg2);
            let outside_lo: Tile<bool, { [16, 1] }> = le_tile(ratio, lo16);
            let outside_hi: Tile<bool, { [16, 1] }> = ge_tile(ratio, hi16);
            let out_f: Tile<f32, { [16, 1] }> = max_tile(
                select(outside_lo, one16, zero16),
                select(outside_hi, one16, zero16),
            );
            let clipped_wins: Tile<f32, { [16, 1] }> = select(gt_tile(pg2, pg1), one16, zero16);
            let kill: Tile<f32, { [16, 1] }> = clipped_wins * out_f;
            let d_ratio: Tile<f32, { [16, 1] }> = wa * invn16 * (one16 - kill);
            let d_newlp: Tile<f32, { [16, 1] }> = d_ratio * ratio;

            let v_err: Tile<f32, { [16, 1] }> = v - old_v;
            let v_cl: Tile<f32, { [16, 1] }> = old_v + min_tile(max_tile(v_err, nvfc16), vfc16);
            let vu: Tile<f32, { [16, 1] }> = (v - ret) * (v - ret);
            let vc: Tile<f32, { [16, 1] }> = (v_cl - ret) * (v_cl - ret);
            let v_loss: Tile<f32, { [16, 1] }> = half16 * max_tile(vu, vc);
            let use_u: Tile<f32, { [16, 1] }> = select(gt_tile(vc, vu), zero16, one16);
            let g_v: Tile<f32, { [16, 1] }> = invn16 * vfk16 * (v - ret) * use_u;

            let d_ent: Tile<f32, { [16, 1] }> = zero16 - invn16 * entk16;
            let g_act: Tile<f32, { [16, 16] }> = (ind - probs) * d_newlp.broadcast(c16x16)
                + d_ent.broadcast(c16x16) * probs * (zero16x16 - ent.broadcast(c16x16) - lp);
            let g_val_col: Tile<f32, { [16, 16] }> =
                select(is_val, g_v.broadcast(c16x16), zero16x16);
            let g015_f: Tile<f32, { [16, 16] }> = select(valid, g_act, g_val_col);
            let g015: Tile<E, { [16, 16] }> = convert_tile(g015_f);
            gp16.store(g015.reshape(shape![1, 16, 16]), [0i32, c, 0i32]);

            let pg3: Tile<f32, { [4, B, 1] }> = (pg_loss * invn16).reshape(shape![4, B, 1]);
            let vf3: Tile<f32, { [4, B, 1] }> = (v_loss * invn16).reshape(shape![4, B, 1]);
            let en3: Tile<f32, { [4, B, 1] }> = (ent * invn16).reshape(shape![4, B, 1]);
            let kl3: Tile<f32, { [4, B, 1] }> =
                (((ratio - one16) - logratio) * invn16).reshape(shape![4, B, 1]);
            let cf_sel: Tile<f32, { [16, 1] }> =
                select(gt_tile(absf(ratio - one16), clipk16), one16, zero16);
            let cf3: Tile<f32, { [4, B, 1] }> = (cf_sel * invn16).reshape(shape![4, B, 1]);
            let ret3: Tile<f32, { [4, B, 1] }> = (ret * invn16).reshape(shape![4, B, 1]);
            let ret23: Tile<f32, { [4, B, 1] }> = (ret * ret * invn16).reshape(shape![4, B, 1]);
            let err3: Tile<f32, { [4, B, 1] }> = (adv * invn16).reshape(shape![4, B, 1]);
            let err23: Tile<f32, { [4, B, 1] }> = (vu * invn16).reshape(shape![4, B, 1]);
            let pg_s: Tile<f32, { [B, 1] }> = reduce_sum(pg3, 0i32);
            let vf_s: Tile<f32, { [B, 1] }> = reduce_sum(vf3, 0i32);
            let en_s: Tile<f32, { [B, 1] }> = reduce_sum(en3, 0i32);
            let kl_s: Tile<f32, { [B, 1] }> = reduce_sum(kl3, 0i32);
            let cf_s: Tile<f32, { [B, 1] }> = reduce_sum(cf3, 0i32);
            let ret_s: Tile<f32, { [B, 1] }> = reduce_sum(ret3, 0i32);
            let ret2_s: Tile<f32, { [B, 1] }> = reduce_sum(ret23, 0i32);
            let err_s: Tile<f32, { [B, 1] }> = reduce_sum(err3, 0i32);
            let err2_s: Tile<f32, { [B, 1] }> = reduce_sum(err23, 0i32);
            s_pg = s_pg + pg_s;
            s_vf = s_vf + vf_s;
            s_en = s_en + en_s;
            s_kl = s_kl + kl_s;
            s_cf = s_cf + cf_s;
            s_ret = s_ret + ret_s;
            s_ret2 = s_ret2 + ret2_s;
            s_err = s_err + err_s;
            s_err2 = s_err2 + err2_s;
            continue;
        }

        let s01: Tile<f32, { [B, 2] }> = cat(s_pg, s_vf, 1i32);
        let s23: Tile<f32, { [B, 2] }> = cat(s_en, s_kl, 1i32);
        let s03: Tile<f32, { [B, 4] }> = cat(s01, s23, 1i32);
        let s45: Tile<f32, { [B, 2] }> = cat(s_cf, s_ret, 1i32);
        let s67: Tile<f32, { [B, 2] }> = cat(s_ret2, s_err2, 1i32);
        let s47: Tile<f32, { [B, 4] }> = cat(s45, s67, 1i32);
        let s07: Tile<f32, { [B, 8] }> = cat(s03, s47, 1i32);
        let s89: Tile<f32, { [B, 2] }> = cat(s_err, zero, 1i32);
        let s811: Tile<f32, { [B, 4] }> = cat(s89, z2, 1i32);
        let s815: Tile<f32, { [B, 8] }> = cat(s811, z4, 1i32);
        let s015: Tile<f32, { [B, 16] }> = cat(s07, s815, 1i32);
        stats_o.store(s015);
    }

    /// Single-step MinGRU inference (`obs [A, O] -> dec [A, 16]`, updating recurrent states `h1, h2`).
    /// Used when `MinGru` runs outside the specialized binary fast path (multi-action, masked, `O > 16`, or `H > 32`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mingru_infer<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        h1_io: &mut Tensor<E, { [BM, H] }>,
        h2_io: &mut Tensor<E, { [BM, H] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        w_all: &Tensor<E, { [16, H, H] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([pid.0, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(shape![BM, 1]).load([pid.0, 0i32]);
        let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, shape![BM, 1]);
        let zeroh: Tile<f32, { [BM, H] }> = constant(0.0f32, shape![BM, H]);
        let oneh: Tile<f32, { [BM, H] }> = constant(1.0f32, shape![BM, H]);
        let halfh: Tile<f32, { [BM, H] }> = constant(0.5f32, shape![BM, H]);
        let nlog2e_h: Tile<f32, { [BM, H] }> = constant(-1.442_695f32, shape![BM, H]);
        let zerod: Tile<f32, { [BM, 16] }> = constant(0.0f32, shape![BM, 16]);

        let keep: Tile<f32, { [BM, H] }> = (one1 - tm).broadcast(shape![BM, H]);
        let h1_raw: Tile<E, { [BM, H] }> = load_tile_mut(h1_io);
        let h2_raw: Tile<E, { [BM, H] }> = load_tile_mut(h2_io);
        let h1_f: Tile<f32, { [BM, H] }> = convert_tile(h1_raw);
        let h2_f: Tile<f32, { [BM, H] }> = convert_tile(h2_raw);
        let mut h1: Tile<f32, { [BM, H] }> = h1_f * keep;
        let mut h2: Tile<f32, { [BM, H] }> = h2_f * keep;

        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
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

        let wd: Tile<E, { [H, 16] }> = w_all
            .partition(shape![1, H, 16])
            .load([12i32, 0i32, 0i32])
            .reshape(shape![H, 16]);
        let x2_e: Tile<E, { [BM, H] }> = convert_tile(x2);
        let dec_v: Tile<f32, { [BM, 16] }> = mma_acc::<E, TF32, BM, 16, H>(x2_e, wd, zerod);
        let h1_o: Tile<E, { [BM, H] }> = convert_tile(h1);
        let h2_o: Tile<E, { [BM, H] }> = convert_tile(h2);
        dec_out.store(dec_v);
        h1_io.store(h1_o);
        h2_io.store(h2_o);
    }

    /// Single-step 2-layer SiLU MLP inference (`obs [A, O] -> dec [A, 16]`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn mlp_infer<
        E: ElementType,
        const TF32: bool,
        const BM: i32,
        const H: i32,
        const O: i32,
    >(
        dec_out: &mut Tensor<f32, { [BM, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        w1: &Tensor<E, { [O, H] }>,
        w2: &Tensor<E, { [H, H] }>,
        w3: &Tensor<E, { [H, 16] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let o_f: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([pid.0, 0i32]);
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
        dec_out.store(mma_acc::<E, TF32, BM, 16, H>(a2, w3_t, zd));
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

pub use k::*;
