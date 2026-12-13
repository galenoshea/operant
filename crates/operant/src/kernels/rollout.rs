//! cuTile rollout sampling (masked and unmasked categorical) and tail-bootstrap packing kernels.

#[cutile::module]
mod rollout_k {
    use cutile::core::*;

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
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        act_out: &Tensor<f32, { [-1, 1] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        mask: &Tensor<f32, { [-1, 16] }>,
        t: i32,
        row_b0: i32,
        rng_seed: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let c16 = shape![BM, 16];
        let row = scalar_to_tile(0i32);

        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        let mk: Tile<f32, { [BM, 16] }> = mask.partition(c16).load([rb, 0i32]);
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
        let step_i: Tile<i32, { [BM, 1] }> = load_tile_mut(step_io);
        let elen: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(0i32)]);
        let eret: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(1i32)]);
        let tot_l: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(4i32)]);
        let tot_c: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(5i32)]);
        let tot_r: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(6i32)]);

        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let is_done: Tile<bool, { [BM, 1] }> = gt_tile(done, zero1);
        let elen1: Tile<f32, { [BM, 1] }> = elen + one1;
        let eret1: Tile<f32, { [BM, 1] }> = eret + r;
        let zero_i: Tile<i32, { [BM, 1] }> = constant(0i32, c1);
        let one_i: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let has_step: Tile<bool, { [BM, 1] }> = gt_tile(step_i, zero_i);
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
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (step_i * k2) ^ seed_i;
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

        // SAFETY: `rb = row_b0 + pid.0` indexes this policy's disjoint slice in `act_out`.
        let mut act_p = unsafe { act_out.partition_full_mut(c1) };
        act_p.store(act_f, [rb, 0i32]);

        let step_next: Tile<i32, { [BM, 1] }> = step_i + one_i;
        step_io.store(step_next);
        let p01: Tile<f32, { [BM, 2] }> = cat(elen_n, eret_n, 1i32);
        let p23: Tile<f32, { [BM, 2] }> = cat(zero1, zero1, 1i32);
        let p03: Tile<f32, { [BM, 4] }> = cat(p01, p23, 1i32);
        let p45: Tile<f32, { [BM, 2] }> = cat(tot_l_n, tot_c_n, 1i32);
        let p67: Tile<f32, { [BM, 2] }> = cat(tot_r_n, zero1, 1i32);
        let p47: Tile<f32, { [BM, 4] }> = cat(p45, p67, 1i32);
        let pst_n: Tile<f32, { [BM, 8] }> = cat(p03, p47, 1i32);
        pst_io.store(pst_n);

        let a01: Tile<f32, { [BM, 2] }> = cat(act_f, logp, 1i32);
        let a23: Tile<f32, { [BM, 2] }> = cat(val, r, 1i32);
        let a03: Tile<f32, { [BM, 4] }> = cat(a01, a23, 1i32);
        let a45: Tile<f32, { [BM, 2] }> = cat(tm, tr, 1i32);
        let a67: Tile<f32, { [BM, 2] }> = cat(zero1, zero1, 1i32);
        let a47: Tile<f32, { [BM, 4] }> = cat(a45, a67, 1i32);
        let a07: Tile<f32, { [BM, 8] }> = cat(a03, a47, 1i32);

        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        let done_e: Tile<E, { [BM, 1] }> = convert_tile(done);
        obs_out
            .partition_mut(shape![BG, B, O])
            .store(o_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);
        aux_out
            .partition_mut(shape![BG, B, 8])
            .store(a07.reshape(shape![BG, B, 8]), [0i32, t, 0i32]);
        term_out
            .partition_mut(shape![BG, B, 1])
            .store(done_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
        if SAVE_MASK {
            mask_out
                .partition_mut(shape![BG, B, 16])
                .store(mk.reshape(shape![BG, B, 16]), [0i32, t, 0i32]);
        }
    }

    /// Unmasked categorical rollout sampler (`N_ACT` in `2..=15`), skipping all `mask` loads/stores.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn sample_categorical_unmasked<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
        const N_ACT: i32,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        act_out: &Tensor<f32, { [-1, 1] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        t: i32,
        row_b0: i32,
        rng_seed: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let c16 = shape![BM, 16];
        let row = scalar_to_tile(0i32);

        let o: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        let d: Tile<f32, { [BM, 16] }> = dec.partition(c16).load([pid.0, 0i32]);

        let zero1: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one1: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let half1: Tile<f32, { [BM, 1] }> = constant(0.5f32, c1);
        let qtr1: Tile<f32, { [BM, 1] }> = constant(0.25f32, c1);
        let zero16: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let neg16: Tile<f32, { [BM, 16] }> = constant(-1.0e9f32, c16);
        let log2e16: Tile<f32, { [BM, 16] }> = constant(1.442_695f32, c16);

        let pst: Tile<f32, { [BM, 8] }> = load_tile_mut(pst_io);
        let step_i: Tile<i32, { [BM, 1] }> = load_tile_mut(step_io);
        let elen: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(0i32)]);
        let eret: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(1i32)]);
        let tot_l: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(4i32)]);
        let tot_c: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(5i32)]);
        let tot_r: Tile<f32, { [BM, 1] }> = extract(pst, [row, scalar_to_tile(6i32)]);

        let done: Tile<f32, { [BM, 1] }> = max_tile(tm, tr);
        let is_done: Tile<bool, { [BM, 1] }> = gt_tile(done, zero1);
        let elen1: Tile<f32, { [BM, 1] }> = elen + one1;
        let eret1: Tile<f32, { [BM, 1] }> = eret + r;
        let zero_i: Tile<i32, { [BM, 1] }> = constant(0i32, c1);
        let one_i: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let has_step: Tile<bool, { [BM, 1] }> = gt_tile(step_i, zero_i);
        let elen_s: Tile<f32, { [BM, 1] }> = select(has_step, elen1, elen);
        let eret_s: Tile<f32, { [BM, 1] }> = select(has_step, eret1, eret);
        let tot_l_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_l + elen_s, tot_l);
        let tot_c_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_c + one1, tot_c);
        let tot_r_n: Tile<f32, { [BM, 1] }> = select(is_done, tot_r + eret_s, tot_r);
        let elen_n: Tile<f32, { [BM, 1] }> = select(is_done, zero1, elen_s);
        let eret_n: Tile<f32, { [BM, 1] }> = select(is_done, zero1, eret_s);

        let col_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col: Tile<i32, { [BM, 16] }> = col_1d.reshape(shape![1, 16]).broadcast(c16);
        let valid: Tile<bool, { [BM, 16] }> = lt_tile(col, N_ACT.broadcast(c16));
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
        let mut hh: Tile<i32, { [BM, 1] }> = (env_i * k1) ^ (step_i * k2) ^ seed_i;
        hh = (hh ^ (hh >> s15)) * k3;
        hh = hh ^ (hh >> s15);
        let uf: Tile<f32, { [BM, 1] }> = convert_tile((hh >> s8) & mask23);
        let u: Tile<f32, { [BM, 1] }> = uf * constant(1.192_092_9e-7f32, c1);

        let mut cdf: Tile<f32, { [BM, 1] }> = zero1;
        let mut act_f: Tile<f32, { [BM, 1] }> = zero1;
        let mut picked: Tile<f32, { [BM, 1] }> = zero1;
        let last_leg: Tile<f32, { [BM, 1] }> = convert_tile((N_ACT - 1i32).broadcast(c1));
        for a in 0i32..N_ACT {
            let is_a: Tile<bool, { [BM, 16] }> = eq_tile(col, a.broadcast(c16));
            let pa_sel: Tile<f32, { [BM, 16] }> = select(is_a, probs, zero16);
            let pa_r: Tile<f32, { [BM] }> = reduce_sum(pa_sel, 1i32);
            let pa: Tile<f32, { [BM, 1] }> = pa_r.reshape(c1);
            let af: Tile<f32, { [BM, 1] }> = convert_tile(a.broadcast(c1));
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

        // SAFETY: `rb = row_b0 + pid.0` indexes this policy's disjoint slice in `act_out`.
        let mut act_p = unsafe { act_out.partition_full_mut(c1) };
        act_p.store(act_f, [rb, 0i32]);

        let step_next: Tile<i32, { [BM, 1] }> = step_i + one_i;
        step_io.store(step_next);
        let p01: Tile<f32, { [BM, 2] }> = cat(elen_n, eret_n, 1i32);
        let p23: Tile<f32, { [BM, 2] }> = cat(zero1, zero1, 1i32);
        let p03: Tile<f32, { [BM, 4] }> = cat(p01, p23, 1i32);
        let p45: Tile<f32, { [BM, 2] }> = cat(tot_l_n, tot_c_n, 1i32);
        let p67: Tile<f32, { [BM, 2] }> = cat(tot_r_n, zero1, 1i32);
        let p47: Tile<f32, { [BM, 4] }> = cat(p45, p67, 1i32);
        let pst_n: Tile<f32, { [BM, 8] }> = cat(p03, p47, 1i32);
        pst_io.store(pst_n);

        let a01: Tile<f32, { [BM, 2] }> = cat(act_f, logp, 1i32);
        let a23: Tile<f32, { [BM, 2] }> = cat(val, r, 1i32);
        let a03: Tile<f32, { [BM, 4] }> = cat(a01, a23, 1i32);
        let a45: Tile<f32, { [BM, 2] }> = cat(tm, tr, 1i32);
        let a67: Tile<f32, { [BM, 2] }> = cat(zero1, zero1, 1i32);
        let a47: Tile<f32, { [BM, 4] }> = cat(a45, a67, 1i32);
        let a07: Tile<f32, { [BM, 8] }> = cat(a03, a47, 1i32);

        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        let done_e: Tile<E, { [BM, 1] }> = convert_tile(done);
        obs_out
            .partition_mut(shape![BG, B, O])
            .store(o_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);
        aux_out
            .partition_mut(shape![BG, B, 8])
            .store(a07.reshape(shape![BG, B, 8]), [0i32, t, 0i32]);
        term_out
            .partition_mut(shape![BG, B, 1])
            .store(done_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
    }

    /// Stores the final successor value in column 6 of the current transition.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn pack_final_value<
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const VALUE: i32,
    >(
        aux: &mut Tensor<f32, { [BG, TB, 8] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        t: i32,
        row_b0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let flags = shape![BM, 1];
        let rb = row_b0 + pid.0;
        let tm = term.partition(flags).load([rb, 0i32]);
        let tr = trunc.partition(flags).load([rb, 0i32]);
        let cutoff = tr - tm;
        let cutoff_rows: Tile<f32, { [BM] }> = cutoff.reshape(shape![BM]);
        let active: Tile<f32, { [] }> = reduce_max(cutoff_rows, 0i32);
        let active: f32 = tile_to_scalar(active);
        if active > 0.0f32 {
            let zero = scalar_to_tile(0i32);
            let d: Tile<f32, { [BM, 16] }> = dec.partition(shape![BM, 16]).load([pid.0, 0i32]);
            let v: Tile<f32, { [BM, 1] }> = extract(d, [zero, scalar_to_tile(VALUE)]);
            aux.partition_mut(shape![BG, B, 1])
                .store(v.reshape(shape![BG, B, 1]), [0i32, t, 6i32]);
        }
    }

    /// Packs end-of-rollout bootstrap tuple `[v_H, r_{H-1}, term_{H-1}, trunc_{H-1}]` into `tail_out [A, 4]`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn pack_rollout_tail<const BM: i32, const N_ACT: i32>(
        tail_out: &mut Tensor<f32, { [BM, 4] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        row_b0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let c16 = shape![BM, 16];
        let d: Tile<f32, { [BM, 16] }> = dec.partition(c16).load([pid.0, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        let zero16: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let col_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col: Tile<i32, { [BM, 16] }> = col_1d.reshape(shape![1, 16]).broadcast(c16);
        let is_val: Tile<bool, { [BM, 16] }> = eq_tile(col, N_ACT.broadcast(c16));
        let val_sel: Tile<f32, { [BM, 16] }> = select(is_val, d, zero16);
        let val_r: Tile<f32, { [BM] }> = reduce_sum(val_sel, 1i32);
        let val: Tile<f32, { [BM, 1] }> = val_r.reshape(c1);
        let vr: Tile<f32, { [BM, 2] }> = cat(val, r, 1i32);
        let tt: Tile<f32, { [BM, 2] }> = cat(tm, tr, 1i32);
        let tl4: Tile<f32, { [BM, 4] }> = cat(vr, tt, 1i32);
        tail_out.store(tl4);
    }
}

pub use rollout_k::*;
