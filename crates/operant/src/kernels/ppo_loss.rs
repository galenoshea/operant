//! PPO loss, action sampling, and shared sequence GAE kernels.

#[cutile::module]
mod ppo_loss_k {
    use cutile::core::*;

    fn gaussian_log_std<const B: i32, const AS: i32>(
        raw: Tile<f32, { [B, AS] }>,
    ) -> Tile<f32, { [B, AS] }> {
        let shape = shape![B, AS];
        let two: Tile<f32, { [B, AS] }> = constant(2.0f32, shape);
        let one: Tile<f32, { [B, AS] }> = constant(1.0f32, shape);
        two * tanh(raw) - one
    }

    fn gaussian_log_prob<const B: i32, const AS: i32>(
        standardized: Tile<f32, { [B, AS] }>,
        log_std: Tile<f32, { [B, AS] }>,
    ) -> Tile<f32, { [B, AS] }> {
        let shape = shape![B, AS];
        let neg_half: Tile<f32, { [B, AS] }> = constant(-0.5f32, shape);
        let log_normalizer: Tile<f32, { [B, AS] }> = constant(0.918_938_5f32, shape);
        neg_half * standardized * standardized - log_std - log_normalizer
    }

    fn gaussian_loss_terms<const AS: i32, const PAIR: i32, const DIMS: i32>(
        decoder: Tile<f32, { [16, 16] }>,
        samples: Tile<f32, { [16, PAIR] }>,
    ) -> (
        Tile<f32, { [16, 1] }>,
        Tile<f32, { [16, 1] }>,
        Tile<f32, { [16, 16] }>,
        Tile<f32, { [16, 16] }>,
    ) {
        let shape = shape![16, AS];
        let z0 = scalar_to_tile(0i32);
        let mean: Tile<f32, { [16, AS] }> = extract(decoder, [z0, z0]);
        let raw: Tile<f32, { [16, AS] }> = extract(decoder, [z0, scalar_to_tile(8i32 / AS)]);
        let latent: Tile<f32, { [16, AS] }> = extract(samples, [z0, z0]);
        let noise: Tile<f32, { [16, AS] }> = extract(samples, [z0, scalar_to_tile(1i32)]);
        let col: Tile<i32, { [AS] }> = iota(shape![AS]);
        let valid = lt_tile(
            col.reshape(shape![1, AS]).broadcast(shape),
            DIMS.broadcast(shape),
        );
        let zero: Tile<f32, { [16, AS] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [16, AS] }> = constant(1.0f32, shape);
        let two: Tile<f32, { [16, AS] }> = constant(2.0f32, shape);
        let log_std = gaussian_log_std::<16, AS>(raw);
        let inv_std = exp(zero - log_std);
        let standardized = (latent - mean) * inv_std;
        // The tanh Jacobian cancels from the likelihood ratio at the saved latent action.
        let lp = gaussian_log_prob::<16, AS>(standardized, log_std);
        let lp_row: Tile<f32, { [16] }> = reduce_sum(select(valid, lp, zero), 1i32);
        let log_prob = lp_row.reshape(shape![16, 1]);
        let scale_grad = two * (one - tanh(raw) * tanh(raw));
        let score_mean = select(valid, standardized * inv_std, zero);
        let score_scale = select(
            valid,
            (standardized * standardized - one) * scale_grad,
            zero,
        );

        // Reparameterize with the rollout's standard-normal draw to estimate current-policy entropy.
        let offset = exp(log_std) * noise;
        let current = mean + offset;
        let magnitude = absf(current);
        let log_jac = two
            * (constant(0.693_147_2f32, shape)
                - magnitude
                - log(one + exp(zero - two * magnitude)));
        let ent = log_jac - gaussian_log_prob::<16, AS>(noise, log_std);
        let entropy_row: Tile<f32, { [16] }> = reduce_sum(select(valid, ent, zero), 1i32);
        let entropy = entropy_row.reshape(shape![16, 1]);
        let jac_grad = zero - two * tanh(current);
        let ent_mean = select(valid, jac_grad, zero);
        let ent_scale = select(valid, (one + jac_grad * offset) * scale_grad, zero);

        let blank: Tile<f32, { [16, 16] }> = constant(0.0f32, shape![16, 16]);
        let scale_col = scalar_to_tile(8i32 / AS);
        // SAFETY: AS divides 8 and is at most 8. Both inserts stay within the respective
        // 8-column head partitions, with padded coordinates already zeroed.
        let (score, entropy_grad) = unsafe {
            let mean_score: Tile<f32, { [16, 16] }> = insert(score_mean, blank, [z0, z0]);
            let mean_entropy: Tile<f32, { [16, 16] }> = insert(ent_mean, blank, [z0, z0]);
            let score: Tile<f32, { [16, 16] }> = insert(score_scale, mean_score, [z0, scale_col]);
            let entropy_grad: Tile<f32, { [16, 16] }> =
                insert(ent_scale, mean_entropy, [z0, scale_col]);
            (score, entropy_grad)
        };
        (log_prob, entropy, score, entropy_grad)
    }

    fn uniform<const B: i32, const AS: i32>(
        bits: Tile<i32, { [B, AS] }>,
    ) -> Tile<f32, { [B, AS] }> {
        let s = shape![B, AS];
        let shift: Tile<i32, { [B, AS] }> = constant(15i32, s);
        let multiplier: Tile<i32, { [B, AS] }> = constant(1_664_525i32, s);
        let h = (bits ^ (bits >> shift)) * multiplier;
        let h = h ^ (h >> shift);
        let mask: Tile<i32, { [B, AS] }> = constant(8_388_607i32, s);
        let frac: Tile<f32, { [B, AS] }> = convert_tile(h & mask);
        let half: Tile<f32, { [B, AS] }> = constant(0.5f32, s);
        let unit: Tile<f32, { [B, AS] }> = constant(1.192_092_9e-7f32, s);
        (frac + half) * unit
    }

    /// Samples bounded actions and records observations, latent actions, noise, and PPO bookkeeping.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn sample_gaussian<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
        const DIMS: i32,
        const AS: i32,
        const PAIR: i32,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        sample_out: &mut Tensor<f32, { [BG, TB, PAIR] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        act_out: &Tensor<f32, { [-1, AS] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        t: i32,
        row_b0: i32,
        seed: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let c_action = shape![BM, AS];
        let z0 = scalar_to_tile(0i32);
        let obs_sample: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        let decoder: Tile<f32, { [BM, 16] }> = dec.partition(shape![BM, 16]).load([pid.0, 0i32]);
        let mean: Tile<f32, { [BM, AS] }> = extract(decoder, [z0, z0]);
        let raw_scale: Tile<f32, { [BM, AS] }> = extract(decoder, [z0, scalar_to_tile(8i32 / AS)]);
        let value: Tile<f32, { [BM, 1] }> = extract(decoder, [z0, scalar_to_tile(15i32)]);

        let step: Tile<i32, { [BM, 1] }> = load_tile_mut(step_io);
        let lanes: Tile<i32, { [BM] }> = iota(shape![BM]);
        let ids = ((rb * BM).broadcast(shape![BM]) + lanes)
            .reshape(c1)
            .broadcast(c_action);
        let cols: Tile<i32, { [AS] }> = iota(shape![AS]);
        let col = cols.reshape(shape![1, AS]).broadcast(c_action);
        let k1: Tile<i32, { [BM, AS] }> = constant(1_103_515_245i32, c_action);
        let k2: Tile<i32, { [BM, AS] }> = constant(1_013_904_223i32, c_action);
        let k3: Tile<i32, { [BM, AS] }> = constant(1_597_334_677i32, c_action);
        let phase_key: Tile<i32, { [BM, AS] }> = constant(1_882_543_197i32, c_action);
        let key =
            (ids * k1) ^ (step.broadcast(c_action) * k2) ^ (col * k3) ^ seed.broadcast(c_action);
        let u = uniform::<BM, AS>(key);
        let phase = uniform::<BM, AS>(key ^ phase_key);
        let neg_two: Tile<f32, { [BM, AS] }> = constant(-2.0f32, c_action);
        let tau: Tile<f32, { [BM, AS] }> = constant(6.283_185_5f32, c_action);
        let radius = sqrt(neg_two * log(u), rounding::NearestEven, ftz::Enabled);
        let noise = radius * cos(tau * phase);
        let log_std = gaussian_log_std::<BM, AS>(raw_scale);
        let latent = mean + exp(log_std) * noise;
        let zero_action: Tile<f32, { [BM, AS] }> = constant(0.0f32, c_action);
        let standardized = (latent - mean) * exp(zero_action - log_std);
        let valid = lt_tile(col, DIMS.broadcast(c_action));
        let lp = gaussian_log_prob::<BM, AS>(standardized, log_std);
        let lp_row: Tile<f32, { [BM] }> = reduce_sum(select(valid, lp, zero_action), 1i32);
        let log_prob = lp_row.reshape(c1);
        let action = select(valid, tanh(latent), zero_action);
        // SAFETY: rb is this block's exclusive row range, inside this policy's disjoint action slice.
        let mut actions = unsafe { act_out.partition_full_mut(c_action) };
        actions.store(action, [rb, 0i32]);
        let pair: Tile<f32, { [BM, PAIR] }> = cat(latent, noise, 1i32);
        sample_out
            .partition_mut(shape![BG, B, PAIR])
            .store(pair.reshape(shape![BG, B, PAIR]), [0i32, t, 0i32]);

        let token: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        record_vector_transition::<E, BM, BG, B, TB, O>(
            obs_out, aux_out, term_out, pst_io, step_io, step, obs_sample, r, tm, tr, token,
            log_prob, value, t,
        );
    }

    fn record_vector_transition<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        step: Tile<i32, { [BM, 1] }>,
        obs_sample: Tile<f32, { [BM, O] }>,
        r: Tile<f32, { [BM, 1] }>,
        tm: Tile<f32, { [BM, 1] }>,
        tr: Tile<f32, { [BM, 1] }>,
        token: Tile<f32, { [BM, 1] }>,
        log_prob: Tile<f32, { [BM, 1] }>,
        value: Tile<f32, { [BM, 1] }>,
        t: i32,
    ) {
        let c1 = shape![BM, 1];
        let z0 = scalar_to_tile(0i32);
        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, c1);
        let done = max_tile(tm, tr);
        let ended = gt_tile(done, zero);
        let pst: Tile<f32, { [BM, 8] }> = load_tile_mut(pst_io);
        let len: Tile<f32, { [BM, 1] }> = extract(pst, [z0, z0]);
        let ret: Tile<f32, { [BM, 1] }> = extract(pst, [z0, scalar_to_tile(1i32)]);
        let tot_len: Tile<f32, { [BM, 1] }> = extract(pst, [z0, scalar_to_tile(4i32)]);
        let tot_cnt: Tile<f32, { [BM, 1] }> = extract(pst, [z0, scalar_to_tile(5i32)]);
        let tot_ret: Tile<f32, { [BM, 1] }> = extract(pst, [z0, scalar_to_tile(6i32)]);
        let step_zero: Tile<i32, { [BM, 1] }> = constant(0i32, c1);
        let step_one: Tile<i32, { [BM, 1] }> = constant(1i32, c1);
        let has_prev = gt_tile(step, step_zero);
        let len = len + select(has_prev, one, zero);
        let ret = ret + select(has_prev, r, zero);
        let p01: Tile<f32, { [BM, 2] }> =
            cat(select(ended, zero, len), select(ended, zero, ret), 1i32);
        let zero_pair: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape![BM, 2]);
        let p03: Tile<f32, { [BM, 4] }> = cat(p01, zero_pair, 1i32);
        let p45: Tile<f32, { [BM, 2] }> = cat(
            tot_len + select(ended, len, zero),
            tot_cnt + select(ended, one, zero),
            1i32,
        );
        let p67: Tile<f32, { [BM, 2] }> = cat(tot_ret + select(ended, ret, zero), zero, 1i32);
        let p47: Tile<f32, { [BM, 4] }> = cat(p45, p67, 1i32);
        let new_pst: Tile<f32, { [BM, 8] }> = cat(p03, p47, 1i32);
        pst_io.store(new_pst);
        step_io.store(step + step_one);

        let a01: Tile<f32, { [BM, 2] }> = cat(token, log_prob, 1i32);
        let a23: Tile<f32, { [BM, 2] }> = cat(value, r, 1i32);
        let a45: Tile<f32, { [BM, 2] }> = cat(tm, tr, 1i32);
        let a03: Tile<f32, { [BM, 4] }> = cat(a01, a23, 1i32);
        let a47: Tile<f32, { [BM, 4] }> = cat(a45, zero_pair, 1i32);
        let aux: Tile<f32, { [BM, 8] }> = cat(a03, a47, 1i32);
        let obs_e: Tile<E, { [BM, O] }> = convert_tile(obs_sample);
        let done_e: Tile<E, { [BM, 1] }> = convert_tile(done);
        aux_out
            .partition_mut(shape![BG, B, 8])
            .store(aux.reshape(shape![BG, B, 8]), [0i32, t, 0i32]);
        obs_out
            .partition_mut(shape![BG, B, O])
            .store(obs_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);
        term_out
            .partition_mut(shape![BG, B, 1])
            .store(done_e.reshape(shape![BG, B, 1]), [0i32, t, 0i32]);
    }

    fn branch_log_probs<const BM: i32>(
        decoder: Tile<f32, { [BM, 16] }>,
        valid: Tile<bool, { [BM, 16] }>,
    ) -> (Tile<f32, { [BM, 16] }>, Tile<f32, { [BM, 16] }>) {
        let c16 = shape![BM, 16];
        let zero: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let invalid: Tile<f32, { [BM, 16] }> = constant(-1.0e9f32, c16);
        let log2e: Tile<f32, { [BM, 16] }> = constant(1.442_695f32, c16);
        let logits = select(valid, decoder, invalid);
        let high: Tile<f32, { [BM] }> = reduce_max(logits, 1i32);
        let shifted = logits - high.reshape(shape![BM, 1]).broadcast(c16);
        let exp_weight = select(valid, exp2(shifted * log2e, ftz::Enabled), zero);
        let sum: Tile<f32, { [BM] }> = reduce_sum(exp_weight, 1i32);
        // A malformed, fully masked branch gets zero probability mass and zero gradient.
        let tiny: Tile<f32, { [BM] }> = constant(1.0e-20f32, shape![BM]);
        let norm = max_tile(sum, tiny).reshape(shape![BM, 1]).broadcast(c16);
        (shifted - log(norm), exp_weight / norm)
    }

    fn branch_loss_terms<const COUNT: i32, const PACKED: i32>(
        decoder: Tile<f32, { [16, 16] }>,
        chosen: Tile<f32, { [16, 1] }>,
        legal_mask: Tile<f32, { [16, 16] }>,
    ) -> (
        Tile<f32, { [16, 1] }>,
        Tile<f32, { [16, 1] }>,
        Tile<f32, { [16, 16] }>,
        Tile<f32, { [16, 16] }>,
    ) {
        let c16 = shape![16, 16];
        let col: Tile<i32, { [16] }> = iota(shape![16]);
        let col = col.reshape(shape![1, 16]).broadcast(c16);
        let bits: Tile<i32, { [16, 1] }> = convert_tile(chosen);
        let zero_i: Tile<i32, { [16, 16] }> = constant(0i32, c16);
        let one_i: Tile<i32, { [16, 16] }> = constant(1i32, c16);
        let zero: Tile<f32, { [16, 16] }> = constant(0.0f32, c16);
        let one: Tile<f32, { [16, 16] }> = constant(1.0f32, c16);
        let chosen = gt_tile(bits.broadcast(c16) & (one_i << col), zero_i);
        let legal = gt_tile(legal_mask, zero);
        let mut joint_lp: Tile<f32, { [16, 1] }> = constant(0.0f32, shape![16, 1]);
        let mut joint_ent = joint_lp;
        let mut grad_lp = zero;
        let mut grad_ent = zero;
        let mut start = 0i32;
        let mut sizes = PACKED;
        for _branch in 0i32..COUNT {
            let end = start + (sizes & 15i32);
            let valid =
                ge_tile(col, start.broadcast(c16)) & lt_tile(col, end.broadcast(c16)) & legal;
            let (lp, prob) = branch_log_probs::<16>(decoder, valid);
            let pick = chosen & valid;
            let selected: Tile<f32, { [16] }> = reduce_sum(select(pick, lp, zero), 1i32);
            joint_lp = joint_lp + selected.reshape(shape![16, 1]);
            let neg_ent: Tile<f32, { [16] }> = reduce_sum(select(valid, prob * lp, zero), 1i32);
            let ent = neg_ent.reshape(shape![16, 1]);
            joint_ent = joint_ent - ent;
            grad_lp = grad_lp + select(pick, one, zero) - prob;
            grad_ent = grad_ent + select(valid, prob * (ent.broadcast(c16) - lp), zero);
            start = end;
            sizes = sizes >> 4i32;
            continue;
        }
        (joint_lp, joint_ent, grad_lp, grad_ent)
    }

    /// Samples one categorical action per branch and records their joint log probability.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn sample_multi_discrete<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
        const N_ACT: i32,
        const AS: i32,
        const COUNT: i32,
        const PACKED: i32,
        const MASKED: bool,
    >(
        obs_out: &mut Tensor<E, { [BG, TB, O] }>,
        aux_out: &mut Tensor<f32, { [BG, TB, 8] }>,
        term_out: &mut Tensor<E, { [BG, TB, 1] }>,
        mask_out: &Tensor<f32, { [-1, -1, -1] }>,
        pst_io: &mut Tensor<f32, { [BM, 8] }>,
        step_io: &mut Tensor<i32, { [BM, 1] }>,
        act_out: &Tensor<f32, { [-1, AS] }>,
        dec: &Tensor<f32, { [-1, 16] }>,
        obs: &Tensor<f32, { [-1, O] }>,
        rew: &Tensor<f32, { [-1, 1] }>,
        term: &Tensor<f32, { [-1, 1] }>,
        trunc: &Tensor<f32, { [-1, 1] }>,
        mask: &Tensor<f32, { [-1, 16] }>,
        t: i32,
        row_b0: i32,
        seed: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let rb = row_b0 + pid.0;
        let c1 = shape![BM, 1];
        let c16 = shape![BM, 16];
        let ca = shape![BM, AS];
        let z0 = scalar_to_tile(0i32);
        let step: Tile<i32, { [BM, 1] }> = load_tile_mut(step_io);
        let decoder: Tile<f32, { [BM, 16] }> = dec.partition(c16).load([pid.0, 0i32]);
        let value: Tile<f32, { [BM, 1] }> = extract(decoder, [z0, scalar_to_tile(N_ACT)]);
        let lanes: Tile<i32, { [BM] }> = iota(shape![BM]);
        let ids = ((rb * BM).broadcast(shape![BM]) + lanes)
            .reshape(c1)
            .broadcast(c16);
        let cols: Tile<i32, { [16] }> = iota(shape![16]);
        let col = cols.reshape(shape![1, 16]).broadcast(c16);
        let k1: Tile<i32, { [BM, 16] }> = constant(1_103_515_245i32, c16);
        let k2: Tile<i32, { [BM, 16] }> = constant(1_013_904_223i32, c16);
        let k3: Tile<i32, { [BM, 16] }> = constant(1_597_334_677i32, c16);
        let key = (ids * k1) ^ (step.broadcast(c16) * k2) ^ (col * k3) ^ seed.broadcast(c16);
        let zero: Tile<f32, { [BM, 16] }> = constant(0.0f32, c16);
        let noise = zero - log(zero - log(uniform::<BM, 16>(key)));
        let invalid: Tile<f32, { [BM, 16] }> = constant(-1.0e9f32, c16);
        let one_i: Tile<i32, { [BM, 16] }> = constant(1i32, c16);
        let sentinel: Tile<i32, { [BM, 16] }> = constant(16i32, c16);
        let zero_i: Tile<i32, { [BM, 16] }> = constant(0i32, c16);
        let all_legal: Tile<f32, { [BM, 16] }> = constant(1.0f32, c16);
        let legal_mask: Tile<f32, { [BM, 16] }> = if MASKED {
            let m: Tile<f32, { [BM, 16] }> = mask.partition(c16).load([rb, 0i32]);
            // SAFETY: pid.0 and t identify one disjoint rollout block. Mask storage is
            // allocated at full rollout size only for MASKED captures.
            let mut saved_mask = unsafe { mask_out.partition_full_mut(shape![BG, B, 16]) };
            saved_mask.store(m.reshape(shape![BG, B, 16]), [pid.0, t, 0i32]);
            m
        } else {
            all_legal
        };
        let legal = gt_tile(legal_mask, zero);
        let action_cols: Tile<i32, { [AS] }> = iota(shape![AS]);
        let action_cols = action_cols.reshape(shape![1, AS]).broadcast(ca);
        let mut action: Tile<f32, { [BM, AS] }> = constant(0.0f32, ca);
        let mut selected: Tile<i32, { [BM, 1] }> = constant(0i32, c1);
        let mut joint_lp: Tile<f32, { [BM, 1] }> = constant(0.0f32, c1);
        let mut start = 0i32;
        let mut sizes = PACKED;
        for branch in 0i32..COUNT {
            let end = start + (sizes & 15i32);
            let valid =
                ge_tile(col, start.broadcast(c16)) & lt_tile(col, end.broadcast(c16)) & legal;
            let (lp, _) = branch_log_probs::<BM>(decoder, valid);
            let draws = select(valid, decoder + noise, invalid);
            let maximum: Tile<f32, { [BM] }> = reduce_max(draws, 1i32);
            let best = eq_tile(draws, maximum.reshape(c1).broadcast(c16)) & valid;
            let idx: Tile<i32, { [BM] }> = reduce_min(select(best, col, sentinel), 1i32);
            let idx = idx.reshape(c1);
            let pick = eq_tile(col, idx.broadcast(c16));
            let lp_selected: Tile<f32, { [BM] }> = reduce_sum(select(pick, lp, zero), 1i32);
            let bit: Tile<i32, { [BM] }> = reduce_sum(select(pick, one_i << col, zero_i), 1i32);
            joint_lp = joint_lp + lp_selected.reshape(c1);
            selected = selected | bit.reshape(c1);
            let safe_idx = select(lt_tile(idx, 16i32.broadcast(c1)), idx, start.broadcast(c1));
            let local: Tile<f32, { [BM, 1] }> = convert_tile(safe_idx - start.broadcast(c1));
            action = select(
                eq_tile(action_cols, branch.broadcast(ca)),
                local.broadcast(ca),
                action,
            );
            start = end;
            sizes = sizes >> 4i32;
            continue;
        }
        // SAFETY: rb selects this block's exclusive action rows within the policy slice.
        let mut actions = unsafe { act_out.partition_full_mut(ca) };
        actions.store(action, [rb, 0i32]);

        let token: Tile<f32, { [BM, 1] }> = convert_tile(selected);
        let obs_sample: Tile<f32, { [BM, O] }> = obs.partition(shape![BM, O]).load([rb, 0i32]);
        let r: Tile<f32, { [BM, 1] }> = rew.partition(c1).load([rb, 0i32]);
        let tm: Tile<f32, { [BM, 1] }> = term.partition(c1).load([rb, 0i32]);
        let tr: Tile<f32, { [BM, 1] }> = trunc.partition(c1).load([rb, 0i32]);
        record_vector_transition::<E, BM, BG, B, TB, O>(
            obs_out, aux_out, term_out, pst_io, step_io, step, obs_sample, r, tm, tr, token,
            joint_lp, value, t,
        );
    }

    // Scan four timesteps backward. The returned tail becomes the next chunk's bootstrap state.
    #[allow(clippy::too_many_arguments)]
    fn gae_chunk<const B: i32, const EXACT: bool>(
        baseline: Tile<f32, { [16, 1] }>,
        final_v: Tile<f32, { [16, 1] }>,
        rew: Tile<f32, { [16, 1] }>,
        trm: Tile<f32, { [16, 1] }>,
        trc: Tile<f32, { [16, 1] }>,
        next_v: Tile<f32, { [B, 1] }>,
        next_r: Tile<f32, { [B, 1] }>,
        next_tm: Tile<f32, { [B, 1] }>,
        next_tr: Tile<f32, { [B, 1] }>,
        lastlam: Tile<f32, { [B, 1] }>,
        gm: Tile<f32, { [B, 1] }>,
        lm: Tile<f32, { [B, 1] }>,
    ) -> (
        Tile<f32, { [16, 1] }>,
        Tile<f32, { [B, 1] }>,
        Tile<f32, { [B, 1] }>,
        Tile<f32, { [B, 1] }>,
        Tile<f32, { [B, 1] }>,
        Tile<f32, { [B, 1] }>,
    ) {
        let c1 = shape![B, 1];
        let z0 = scalar_to_tile(0i32);
        let one: Tile<f32, { [B, 1] }> = constant(1.0f32, c1);
        let half: Tile<f32, { [B, 1] }> = constant(0.5f32, c1);
        let mut next_v = next_v;
        let mut next_r = next_r;
        let mut next_tm = next_tm;
        let mut next_tr = next_tr;
        let mut lastlam = lastlam;
        let v3: Tile<f32, { [4, B, 1] }> = baseline.reshape(shape![4, B, 1]);
        let fv3: Tile<f32, { [4, B, 1] }> = final_v.reshape(shape![4, B, 1]);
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
        let timeout_v: Tile<f32, { [B, 1] }> = if EXACT {
            let tile: Tile<f32, { [1, B, 1] }> = extract(fv3, [scalar_to_tile(3i32), z0, z0]);
            tile.reshape(c1)
        } else {
            v_3
        };
        let bv3: Tile<f32, { [B, 1] }> = select(is_tr3, timeout_v, next_v) * (one - next_tm);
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
        let timeout_v: Tile<f32, { [B, 1] }> = if EXACT {
            let tile: Tile<f32, { [1, B, 1] }> = extract(fv3, [scalar_to_tile(2i32), z0, z0]);
            tile.reshape(c1)
        } else {
            v_2
        };
        let bv2: Tile<f32, { [B, 1] }> = select(is_tr2, timeout_v, next_v) * (one - next_tm);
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
        let timeout_v: Tile<f32, { [B, 1] }> = if EXACT {
            let tile: Tile<f32, { [1, B, 1] }> = extract(fv3, [scalar_to_tile(1i32), z0, z0]);
            tile.reshape(c1)
        } else {
            v_1
        };
        let bv1: Tile<f32, { [B, 1] }> = select(is_tr1, timeout_v, next_v) * (one - next_tm);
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
        let timeout_v: Tile<f32, { [B, 1] }> = if EXACT {
            let tile: Tile<f32, { [1, B, 1] }> = extract(fv3, [scalar_to_tile(0i32), z0, z0]);
            tile.reshape(c1)
        } else {
            v_0
        };
        let bv0: Tile<f32, { [B, 1] }> = select(is_tr0, timeout_v, next_v) * (one - next_tm);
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
        (adv, next_v, next_r, next_tm, next_tr, lastlam)
    }

    /// Vectorized `BT = 4` (`16` rows/chunk) binary sequence GAE + PPO loss (`grid = (mb / B, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq<
        E: ElementType,
        const B: i32,
        const T: i32,
        const TB: i32,
        const TC: i32,
        const EXACT: bool,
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

            let final_v: Tile<f32, { [16, 1] }> = if EXACT {
                let cutoff: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(6i32)]);
                cutoff
            } else {
                zero16
            };
            let (adv, v0, r0, tm0, tr0, adv0) = gae_chunk::<B, EXACT>(
                v, final_v, rew, trm, trc, next_v, next_r, next_tm, next_tr, lastlam, gm, lm,
            );
            next_v = v0;
            next_r = r0;
            next_tm = tm0;
            next_tr = tr0;
            lastlam = adv0;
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
        const EXACT: bool,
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
        ppo_sequence::<E, B, TB, TC, N_ACT, 0, 4, 8, false, 0, 0, true, EXACT>(
            gdec_o, stats_o, dec, aux, tail, aux, mask, a0b, gamma, lambda, clip, vf_clip, vf_coef,
            ent_coef, inv_nt,
        );
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_cat_mode<
        E: ElementType,
        const B: i32,
        const T: i32,
        const TB: i32,
        const TC: i32,
        const N_ACT: i32,
        const OLD_VALUES: bool,
        const EXACT: bool,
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
        ppo_sequence::<E, B, TB, TC, N_ACT, 0, 4, 8, OLD_VALUES, 0, 0, true, EXACT>(
            gdec_o, stats_o, dec, aux, tail, aux, mask, a0b, gamma, lambda, clip, vf_clip, vf_coef,
            ent_coef, inv_nt,
        );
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
        const EXACT: bool,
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
        ppo_sequence::<E, B, TB, TC, N_ACT, 0, 4, 8, false, 0, 0, false, EXACT>(
            gdec_o, stats_o, dec, aux, tail, aux, dec, a0b, gamma, lambda, clip, vf_clip, vf_coef,
            ent_coef, inv_nt,
        );
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_cat_unmasked_mode<
        E: ElementType,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const N_ACT: i32,
        const OLD_VALUES: bool,
        const EXACT: bool,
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
        ppo_sequence::<E, B, TB, TC, N_ACT, 0, 4, 8, OLD_VALUES, 0, 0, false, EXACT>(
            gdec_o, stats_o, dec, aux, tail, aux, dec, a0b, gamma, lambda, clip, vf_clip, vf_coef,
            ent_coef, inv_nt,
        );
    }

    /// Bounded Gaussian PPO using saved latent actions and standard-normal draws.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_gaussian<
        E: ElementType,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const DIMS: i32,
        const AS: i32,
        const PAIR: i32,
        const EXACT: bool,
    >(
        gdec_o: &mut Tensor<E, { [1, TB, 16] }>,
        stats_o: &mut Tensor<f32, { [B, 16] }>,
        dec: &Tensor<f32, { [-1, TB, 16] }>,
        aux: &Tensor<f32, { [-1, TB, 8] }>,
        tail: &Tensor<f32, { [-1, 4] }>,
        samples: &Tensor<f32, { [-1, TB, PAIR] }>,
        a0b: i32,
        gamma: f32,
        lambda: f32,
        clip: f32,
        vf_clip: f32,
        vf_coef: f32,
        ent_coef: f32,
        inv_nt: f32,
    ) {
        ppo_sequence::<E, B, TB, TC, 0, DIMS, AS, PAIR, true, 0, 0, false, EXACT>(
            gdec_o, stats_o, dec, aux, tail, samples, dec, a0b, gamma, lambda, clip, vf_clip,
            vf_coef, ent_coef, inv_nt,
        );
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn ppo_seq_multi_discrete<
        E: ElementType,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const N_ACT: i32,
        const COUNT: i32,
        const PACKED: i32,
        const MASKED: bool,
        const EXACT: bool,
    >(
        gdec_o: &mut Tensor<E, { [1, TB, 16] }>,
        stats_o: &mut Tensor<f32, { [B, 16] }>,
        dec: &Tensor<f32, { [-1, TB, 16] }>,
        aux: &Tensor<f32, { [-1, TB, 8] }>,
        tail: &Tensor<f32, { [-1, 4] }>,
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
        ppo_sequence::<E, B, TB, TC, N_ACT, 0, 4, 8, true, COUNT, PACKED, MASKED, EXACT>(
            gdec_o, stats_o, dec, aux, tail, aux, mask, a0b, gamma, lambda, clip, vf_clip, vf_coef,
            ent_coef, inv_nt,
        );
    }

    fn ppo_sequence<
        E: ElementType,
        const B: i32,
        const TB: i32,
        const TC: i32,
        const N_ACT: i32,
        const DIMS: i32,
        const AS: i32,
        const PAIR: i32,
        const OLD_VALUES: bool,
        const COUNT: i32,
        const PACKED: i32,
        const MASKED: bool,
        const EXACT: bool,
    >(
        gdec_o: &mut Tensor<E, { [1, TB, 16] }>,
        stats_o: &mut Tensor<f32, { [B, 16] }>,
        dec: &Tensor<f32, { [-1, TB, 16] }>,
        aux: &Tensor<f32, { [-1, TB, 8] }>,
        tail: &Tensor<f32, { [-1, 4] }>,
        samples: &Tensor<f32, { [-1, TB, PAIR] }>,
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
        let in_range: Tile<bool, { [16, 16] }> = lt_tile(col, N_ACT.broadcast(c16x16));
        let value_col = if DIMS == 0 { N_ACT } else { 15i32 };
        let is_val: Tile<bool, { [16, 16] }> = eq_tile(col, value_col.broadcast(c16x16));

        let lo16: Tile<f32, { [16, 1] }> = one16 - clip.broadcast(c16);
        let hi16: Tile<f32, { [16, 1] }> = one16 + clip.broadcast(c16);
        let vfc16: Tile<f32, { [16, 1] }> = vf_clip.broadcast(c16);
        let nvfc16: Tile<f32, { [16, 1] }> = zero16 - vfc16;
        let vfk16: Tile<f32, { [16, 1] }> = vf_coef.broadcast(c16);
        let entk16: Tile<f32, { [16, 1] }> = ent_coef.broadcast(c16);
        let invn16: Tile<f32, { [16, 1] }> = inv_nt.broadcast(c16);
        let clipk16: Tile<f32, { [16, 1] }> = clip.broadcast(c16);

        let zero: Tile<f32, { [B, 1] }> = constant(0.0f32, c1);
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

            let legal: Tile<f32, { [16, 16] }> = if MASKED {
                mask.partition(shape![1, 16, 16])
                    .load([a0b + pid.0, c, 0i32])
                    .reshape(c16x16)
            } else {
                one16x16
            };
            let (new_lp, ent, score, ent_grad) = if COUNT != 0 {
                branch_loss_terms::<COUNT, PACKED>(d16, act, legal)
            } else if DIMS == 0 {
                let valid = if MASKED {
                    let half16x16: Tile<f32, { [16, 16] }> = constant(0.5f32, c16x16);
                    in_range & gt_tile(legal, half16x16)
                } else {
                    in_range
                };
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
                let score: Tile<f32, { [16, 16] }> = select(valid, ind - probs, zero16x16);
                let ent_grad: Tile<f32, { [16, 16] }> = select(
                    valid,
                    probs * (zero16x16 - ent.broadcast(c16x16) - lp),
                    zero16x16,
                );
                (new_lp, ent, score, ent_grad)
            } else {
                let pair: Tile<f32, { [16, PAIR] }> = samples
                    .partition(shape![1, 16, PAIR])
                    .load([a0b + pid.0, c, 0i32])
                    .reshape(shape![16, PAIR]);
                gaussian_loss_terms::<AS, PAIR, DIMS>(d16, pair)
            };
            let v_sel: Tile<f32, { [16, 16] }> = select(is_val, d16, zero16x16);
            let v_r: Tile<f32, { [16] }> = reduce_sum(v_sel, 1i32);
            let v: Tile<f32, { [16, 1] }> = v_r.reshape(c16);

            let baseline = if OLD_VALUES { old_v } else { v };
            let final_v: Tile<f32, { [16, 1] }> = if EXACT {
                let cutoff: Tile<f32, { [16, 1] }> = extract(a8, [z0, scalar_to_tile(6i32)]);
                cutoff
            } else {
                zero16
            };
            let (adv, v0, r0, tm0, tr0, adv0) = gae_chunk::<B, EXACT>(
                baseline, final_v, rew, trm, trc, next_v, next_r, next_tm, next_tr, lastlam, gm, lm,
            );
            next_v = v0;
            next_r = r0;
            next_tm = tm0;
            next_tr = tr0;
            lastlam = adv0;
            let ret: Tile<f32, { [16, 1] }> = baseline + adv;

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
            let g_act: Tile<f32, { [16, 16] }> =
                score * d_newlp.broadcast(c16x16) + ent_grad * d_ent.broadcast(c16x16);
            let g_val_col: Tile<f32, { [16, 16] }> =
                select(is_val, g_v.broadcast(c16x16), zero16x16);
            let g015_f: Tile<f32, { [16, 16] }> = g_act + g_val_col;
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
            let value_error = if OLD_VALUES { ret - v } else { adv };
            let err3: Tile<f32, { [4, B, 1] }> = (value_error * invn16).reshape(shape![4, B, 1]);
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
