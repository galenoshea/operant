//! cuTile sequence GAE + PPO clipped surrogate loss and gradient kernels (binary and categorical).

#[cutile::module]
mod ppo_loss_k {
    use cutile::core::*;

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
        tail: &Tensor<f32, { [-1, 4] }>,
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
        let pt_tail = tail.partition(shape![B, 4]);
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
        let half: Tile<f32, { [B, 1] }> = constant(0.5f32, c1);
        let gm: Tile<f32, { [B, 1] }> = gamma.broadcast(c1);
        let lm: Tile<f32, { [B, 1] }> = lambda.broadcast(c1);
        let z2: Tile<f32, { [B, 2] }> = constant(0.0f32, shape![B, 2]);
        let z4: Tile<f32, { [B, 4] }> = constant(0.0f32, shape![B, 4]);

        let tl4: Tile<f32, { [B, 4] }> = pt_tail.load([a0b + pid.0, 0i32]);
        let mut next_v: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(0i32)]);
        let mut next_r: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(1i32)]);
        let mut next_tm: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(2i32)]);
        let mut next_tr: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(3i32)]);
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
            let trc: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(5i32)]);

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
            let tm3: Tile<f32, { [4, B, 1] }> = trm.reshape(shape![4, B, 1]);
            let tr3: Tile<f32, { [4, B, 1] }> = trc.reshape(shape![4, B, 1]);

            let v_3e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(3i32), z0, z0]);
            let r_3e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(3i32), z0, z0]);
            let tm_3e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(3i32), z0, z0]);
            let tr_3e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(3i32), z0, z0]);
            let v_3: Tile<f32, { [B, 1] }> = v_3e.reshape(c1);
            let r_3: Tile<f32, { [B, 1] }> = r_3e.reshape(c1);
            let tm_3: Tile<f32, { [B, 1] }> = tm_3e.reshape(c1);
            let tr_3: Tile<f32, { [B, 1] }> = tr_3e.reshape(c1);
            let is_tr3: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv3: Tile<f32, { [B, 1] }> = select(is_tr3, v_3, next_v) * (one - next_tm);
            let ct3: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta3: Tile<f32, { [B, 1] }> = next_r + gm * bv3 - v_3;
            lastlam = delta3 + gm * lm * lastlam * ct3;
            let adv3: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_3;
            next_r = r_3;
            next_tm = tm_3;
            next_tr = tr_3;

            let v_2e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(2i32), z0, z0]);
            let r_2e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(2i32), z0, z0]);
            let tm_2e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(2i32), z0, z0]);
            let tr_2e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(2i32), z0, z0]);
            let v_2: Tile<f32, { [B, 1] }> = v_2e.reshape(c1);
            let r_2: Tile<f32, { [B, 1] }> = r_2e.reshape(c1);
            let tm_2: Tile<f32, { [B, 1] }> = tm_2e.reshape(c1);
            let tr_2: Tile<f32, { [B, 1] }> = tr_2e.reshape(c1);
            let is_tr2: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv2: Tile<f32, { [B, 1] }> = select(is_tr2, v_2, next_v) * (one - next_tm);
            let ct2: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta2: Tile<f32, { [B, 1] }> = next_r + gm * bv2 - v_2;
            lastlam = delta2 + gm * lm * lastlam * ct2;
            let adv2: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_2;
            next_r = r_2;
            next_tm = tm_2;
            next_tr = tr_2;

            let v_1e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(1i32), z0, z0]);
            let r_1e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(1i32), z0, z0]);
            let tm_1e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(1i32), z0, z0]);
            let tr_1e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(1i32), z0, z0]);
            let v_1: Tile<f32, { [B, 1] }> = v_1e.reshape(c1);
            let r_1: Tile<f32, { [B, 1] }> = r_1e.reshape(c1);
            let tm_1: Tile<f32, { [B, 1] }> = tm_1e.reshape(c1);
            let tr_1: Tile<f32, { [B, 1] }> = tr_1e.reshape(c1);
            let is_tr1: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv1: Tile<f32, { [B, 1] }> = select(is_tr1, v_1, next_v) * (one - next_tm);
            let ct1: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta1: Tile<f32, { [B, 1] }> = next_r + gm * bv1 - v_1;
            lastlam = delta1 + gm * lm * lastlam * ct1;
            let adv1: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_1;
            next_r = r_1;
            next_tm = tm_1;
            next_tr = tr_1;

            let v_0e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(0i32), z0, z0]);
            let r_0e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(0i32), z0, z0]);
            let tm_0e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(0i32), z0, z0]);
            let tr_0e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(0i32), z0, z0]);
            let v_0: Tile<f32, { [B, 1] }> = v_0e.reshape(c1);
            let r_0: Tile<f32, { [B, 1] }> = r_0e.reshape(c1);
            let tm_0: Tile<f32, { [B, 1] }> = tm_0e.reshape(c1);
            let tr_0: Tile<f32, { [B, 1] }> = tr_0e.reshape(c1);
            let is_tr0: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv0: Tile<f32, { [B, 1] }> = select(is_tr0, v_0, next_v) * (one - next_tm);
            let ct0: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta0: Tile<f32, { [B, 1] }> = next_r + gm * bv0 - v_0;
            lastlam = delta0 + gm * lm * lastlam * ct0;
            let adv0: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_0;
            next_r = r_0;
            next_tm = tm_0;
            next_tr = tr_0;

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
        tail: &Tensor<f32, { [-1, 4] }>,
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
        let pt_tail = tail.partition(shape![B, 4]);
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
        let half: Tile<f32, { [B, 1] }> = constant(0.5f32, c1);
        let gm: Tile<f32, { [B, 1] }> = gamma.broadcast(c1);
        let lm: Tile<f32, { [B, 1] }> = lambda.broadcast(c1);
        let z2: Tile<f32, { [B, 2] }> = constant(0.0f32, shape![B, 2]);
        let z4: Tile<f32, { [B, 4] }> = constant(0.0f32, shape![B, 4]);

        let tl4: Tile<f32, { [B, 4] }> = pt_tail.load([a0b + pid.0, 0i32]);
        let mut next_v: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(0i32)]);
        let mut next_r: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(1i32)]);
        let mut next_tm: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(2i32)]);
        let mut next_tr: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(3i32)]);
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
            let trc: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(5i32)]);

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
            let tm3: Tile<f32, { [4, B, 1] }> = trm.reshape(shape![4, B, 1]);
            let tr3: Tile<f32, { [4, B, 1] }> = trc.reshape(shape![4, B, 1]);

            let v_3e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(3i32), z0, z0]);
            let r_3e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(3i32), z0, z0]);
            let tm_3e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(3i32), z0, z0]);
            let tr_3e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(3i32), z0, z0]);
            let v_3: Tile<f32, { [B, 1] }> = v_3e.reshape(c1);
            let r_3: Tile<f32, { [B, 1] }> = r_3e.reshape(c1);
            let tm_3: Tile<f32, { [B, 1] }> = tm_3e.reshape(c1);
            let tr_3: Tile<f32, { [B, 1] }> = tr_3e.reshape(c1);
            let is_tr3: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv3: Tile<f32, { [B, 1] }> = select(is_tr3, v_3, next_v) * (one - next_tm);
            let ct3: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta3: Tile<f32, { [B, 1] }> = next_r + gm * bv3 - v_3;
            lastlam = delta3 + gm * lm * lastlam * ct3;
            let adv3: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_3;
            next_r = r_3;
            next_tm = tm_3;
            next_tr = tr_3;

            let v_2e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(2i32), z0, z0]);
            let r_2e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(2i32), z0, z0]);
            let tm_2e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(2i32), z0, z0]);
            let tr_2e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(2i32), z0, z0]);
            let v_2: Tile<f32, { [B, 1] }> = v_2e.reshape(c1);
            let r_2: Tile<f32, { [B, 1] }> = r_2e.reshape(c1);
            let tm_2: Tile<f32, { [B, 1] }> = tm_2e.reshape(c1);
            let tr_2: Tile<f32, { [B, 1] }> = tr_2e.reshape(c1);
            let is_tr2: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv2: Tile<f32, { [B, 1] }> = select(is_tr2, v_2, next_v) * (one - next_tm);
            let ct2: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta2: Tile<f32, { [B, 1] }> = next_r + gm * bv2 - v_2;
            lastlam = delta2 + gm * lm * lastlam * ct2;
            let adv2: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_2;
            next_r = r_2;
            next_tm = tm_2;
            next_tr = tr_2;

            let v_1e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(1i32), z0, z0]);
            let r_1e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(1i32), z0, z0]);
            let tm_1e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(1i32), z0, z0]);
            let tr_1e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(1i32), z0, z0]);
            let v_1: Tile<f32, { [B, 1] }> = v_1e.reshape(c1);
            let r_1: Tile<f32, { [B, 1] }> = r_1e.reshape(c1);
            let tm_1: Tile<f32, { [B, 1] }> = tm_1e.reshape(c1);
            let tr_1: Tile<f32, { [B, 1] }> = tr_1e.reshape(c1);
            let is_tr1: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv1: Tile<f32, { [B, 1] }> = select(is_tr1, v_1, next_v) * (one - next_tm);
            let ct1: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta1: Tile<f32, { [B, 1] }> = next_r + gm * bv1 - v_1;
            lastlam = delta1 + gm * lm * lastlam * ct1;
            let adv1: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_1;
            next_r = r_1;
            next_tm = tm_1;
            next_tr = tr_1;

            let v_0e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(0i32), z0, z0]);
            let r_0e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(0i32), z0, z0]);
            let tm_0e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(0i32), z0, z0]);
            let tr_0e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(0i32), z0, z0]);
            let v_0: Tile<f32, { [B, 1] }> = v_0e.reshape(c1);
            let r_0: Tile<f32, { [B, 1] }> = r_0e.reshape(c1);
            let tm_0: Tile<f32, { [B, 1] }> = tm_0e.reshape(c1);
            let tr_0: Tile<f32, { [B, 1] }> = tr_0e.reshape(c1);
            let is_tr0: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv0: Tile<f32, { [B, 1] }> = select(is_tr0, v_0, next_v) * (one - next_tm);
            let ct0: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta0: Tile<f32, { [B, 1] }> = next_r + gm * bv0 - v_0;
            lastlam = delta0 + gm * lm * lastlam * ct0;
            let adv0: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_0;
            next_r = r_0;
            next_tm = tm_0;
            next_tr = tr_0;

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

    /// Vectorized `BT = 4` (`16` rows/chunk) unmasked categorical (`2..=15` actions) sequence GAE + PPO loss.
    /// Avoids all per-step action-mask HBM reads when `Env::uses_action_mask() == false`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_cat_unmasked<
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
        tail: &Tensor<f32, { [-1, 4] }>,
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
        let pt_tail = tail.partition(shape![B, 4]);
        let z0 = scalar_to_tile(0i32);

        let zero16: Tile<f32, { [16, 1] }> = constant(0.0f32, c16);
        let one16: Tile<f32, { [16, 1] }> = constant(1.0f32, c16);
        let half16: Tile<f32, { [16, 1] }> = constant(0.5f32, c16);
        let qtr16: Tile<f32, { [16, 1] }> = constant(0.25f32, c16);
        let log2e16: Tile<f32, { [16, 1] }> = constant(1.442_695f32, c16);
        let zero16x16: Tile<f32, { [16, 16] }> = constant(0.0f32, c16x16);
        let one16x16: Tile<f32, { [16, 16] }> = constant(1.0f32, c16x16);
        let neg16x16: Tile<f32, { [16, 16] }> = constant(-1.0e9f32, c16x16);
        let log2e16x16: Tile<f32, { [16, 16] }> = constant(1.442_695f32, c16x16);
        let col_1d: Tile<i32, { [16] }> = iota(shape![16]);
        let col: Tile<i32, { [16, 16] }> = col_1d.reshape(shape![1, 16]).broadcast(c16x16);
        let valid: Tile<bool, { [16, 16] }> = lt_tile(col, N_ACT.broadcast(c16x16));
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
        let half: Tile<f32, { [B, 1] }> = constant(0.5f32, c1);
        let gm: Tile<f32, { [B, 1] }> = gamma.broadcast(c1);
        let lm: Tile<f32, { [B, 1] }> = lambda.broadcast(c1);
        let z2: Tile<f32, { [B, 2] }> = constant(0.0f32, shape![B, 2]);
        let z4: Tile<f32, { [B, 4] }> = constant(0.0f32, shape![B, 4]);

        let tl4: Tile<f32, { [B, 4] }> = pt_tail.load([a0b + pid.0, 0i32]);
        let mut next_v: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(0i32)]);
        let mut next_r: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(1i32)]);
        let mut next_tm: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(2i32)]);
        let mut next_tr: Tile<f32, { [B, 1] }> = extract(tl4, [z0, scalar_to_tile(3i32)]);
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

            let act: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(0i32)]);
            let old_lp: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(1i32)]);
            let old_v: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(2i32)]);
            let rew: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(3i32)]);
            let trm: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(4i32)]);
            let trc: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(5i32)]);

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
            let tm3: Tile<f32, { [4, B, 1] }> = trm.reshape(shape![4, B, 1]);
            let tr3: Tile<f32, { [4, B, 1] }> = trc.reshape(shape![4, B, 1]);

            let v_3e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(3i32), z0, z0]);
            let r_3e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(3i32), z0, z0]);
            let tm_3e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(3i32), z0, z0]);
            let tr_3e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(3i32), z0, z0]);
            let v_3: Tile<f32, { [B, 1] }> = v_3e.reshape(c1);
            let r_3: Tile<f32, { [B, 1] }> = r_3e.reshape(c1);
            let tm_3: Tile<f32, { [B, 1] }> = tm_3e.reshape(c1);
            let tr_3: Tile<f32, { [B, 1] }> = tr_3e.reshape(c1);
            let is_tr3: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv3: Tile<f32, { [B, 1] }> = select(is_tr3, v_3, next_v) * (one - next_tm);
            let ct3: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta3: Tile<f32, { [B, 1] }> = next_r + gm * bv3 - v_3;
            lastlam = delta3 + gm * lm * lastlam * ct3;
            let adv3: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_3;
            next_r = r_3;
            next_tm = tm_3;
            next_tr = tr_3;

            let v_2e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(2i32), z0, z0]);
            let r_2e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(2i32), z0, z0]);
            let tm_2e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(2i32), z0, z0]);
            let tr_2e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(2i32), z0, z0]);
            let v_2: Tile<f32, { [B, 1] }> = v_2e.reshape(c1);
            let r_2: Tile<f32, { [B, 1] }> = r_2e.reshape(c1);
            let tm_2: Tile<f32, { [B, 1] }> = tm_2e.reshape(c1);
            let tr_2: Tile<f32, { [B, 1] }> = tr_2e.reshape(c1);
            let is_tr2: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv2: Tile<f32, { [B, 1] }> = select(is_tr2, v_2, next_v) * (one - next_tm);
            let ct2: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta2: Tile<f32, { [B, 1] }> = next_r + gm * bv2 - v_2;
            lastlam = delta2 + gm * lm * lastlam * ct2;
            let adv2: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_2;
            next_r = r_2;
            next_tm = tm_2;
            next_tr = tr_2;

            let v_1e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(1i32), z0, z0]);
            let r_1e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(1i32), z0, z0]);
            let tm_1e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(1i32), z0, z0]);
            let tr_1e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(1i32), z0, z0]);
            let v_1: Tile<f32, { [B, 1] }> = v_1e.reshape(c1);
            let r_1: Tile<f32, { [B, 1] }> = r_1e.reshape(c1);
            let tm_1: Tile<f32, { [B, 1] }> = tm_1e.reshape(c1);
            let tr_1: Tile<f32, { [B, 1] }> = tr_1e.reshape(c1);
            let is_tr1: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv1: Tile<f32, { [B, 1] }> = select(is_tr1, v_1, next_v) * (one - next_tm);
            let ct1: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta1: Tile<f32, { [B, 1] }> = next_r + gm * bv1 - v_1;
            lastlam = delta1 + gm * lm * lastlam * ct1;
            let adv1: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_1;
            next_r = r_1;
            next_tm = tm_1;
            next_tr = tr_1;

            let v_0e: Tile<f32, { [1, B, 1] }> = extract(v3, [scalar_to_tile(0i32), z0, z0]);
            let r_0e: Tile<f32, { [1, B, 1] }> = extract(r3, [scalar_to_tile(0i32), z0, z0]);
            let tm_0e: Tile<f32, { [1, B, 1] }> = extract(tm3, [scalar_to_tile(0i32), z0, z0]);
            let tr_0e: Tile<f32, { [1, B, 1] }> = extract(tr3, [scalar_to_tile(0i32), z0, z0]);
            let v_0: Tile<f32, { [B, 1] }> = v_0e.reshape(c1);
            let r_0: Tile<f32, { [B, 1] }> = r_0e.reshape(c1);
            let tm_0: Tile<f32, { [B, 1] }> = tm_0e.reshape(c1);
            let tr_0: Tile<f32, { [B, 1] }> = tr_0e.reshape(c1);
            let is_tr0: Tile<bool, { [B, 1] }> = gt_tile(next_tr * (one - next_tm), half);
            let bv0: Tile<f32, { [B, 1] }> = select(is_tr0, v_0, next_v) * (one - next_tm);
            let ct0: Tile<f32, { [B, 1] }> = one - max_tile(next_tm, next_tr);
            let delta0: Tile<f32, { [B, 1] }> = next_r + gm * bv0 - v_0;
            lastlam = delta0 + gm * lm * lastlam * ct0;
            let adv0: Tile<f32, { [B, 1] }> = lastlam;
            next_v = v_0;
            next_r = r_0;
            next_tm = tm_0;
            next_tr = tr_0;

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
}

pub use ppo_loss_k::*;
