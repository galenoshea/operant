//! cuTile utility kernels (row copy, cosine LR schedule, loss/episode reductions, metric accumulation).

#[cutile::module]
mod util_k {
    use cutile::core::*;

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
        // Repeated training calls must not restart the cosine schedule.
        lr_o.store(mn + half * (bs - mn) * (one + cos(pi * min_tile(u, one))));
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

    /// Computes `rew[i] = sum_k step_m[i, k] * weights[i, k]` across `M in {2, 4, 8, 16}`
    /// metric channels (`grid = (A / BM, 1, 1)`).
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn combine_rewards<const BM: i32, const M: i32>(
        rew_out: &mut Tensor<f32, { [BM, 1] }>,
        step_m: &Tensor<f32, { [-1, M] }>,
        weights: &Tensor<f32, { [-1, M] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let cm = shape![BM, M];
        let sm: Tile<f32, { [BM, M] }> = step_m.partition(cm).load([pid.0, 0i32]);
        let wt: Tile<f32, { [BM, M] }> = weights.partition(cm).load([pid.0, 0i32]);
        let prod: Tile<f32, { [BM, M] }> = sm * wt;
        let sum1: Tile<f32, { [BM] }> = reduce_sum(prod, 1i32);
        rew_out.store(sum1.reshape(shape![BM, 1]));
    }

    /// Single-channel specialization (`M == 1`) of [`combine_rewards`].
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn combine_rewards_1<const BM: i32>(
        rew_out: &mut Tensor<f32, { [BM, 1] }>,
        step_m: &Tensor<f32, { [-1, 1] }>,
        weights: &Tensor<f32, { [-1, 1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let c1 = shape![BM, 1];
        let sm: Tile<f32, { [BM, 1] }> = step_m.partition(c1).load([pid.0, 0i32]);
        let wt: Tile<f32, { [BM, 1] }> = weights.partition(c1).load([pid.0, 0i32]);
        rew_out.store(sm * wt);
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
}

pub use util_k::*;
