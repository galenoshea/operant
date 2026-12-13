//! Packed centralized observations and value-column routing for PPO.

#[cutile::module]
mod critic_k {
    use cutile::core::*;

    fn actor_with_value<const B: i32, const VALUE: i32>(
        actor: Tile<f32, { [B, 16] }>,
        critic: Tile<f32, { [B, 16] }>,
    ) -> Tile<f32, { [B, 16] }> {
        let zero = scalar_to_tile(0i32);
        let value: Tile<f32, { [B, 1] }> = extract(critic, [zero, scalar_to_tile(2i32)]);
        // SAFETY: VALUE is the validated actor value column in 2..16.
        let merged: Tile<f32, { [B, 16] }> =
            unsafe { insert(value, actor, [zero, scalar_to_tile(VALUE)]) };
        merged
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn record_critic_step<
        E: ElementType,
        const BM: i32,
        const BG: i32,
        const B: i32,
        const TB: i32,
        const O: i32,
        const VALUE: i32,
    >(
        observations_out: &mut Tensor<E, { [BG, TB, O] }>,
        actor: &mut Tensor<f32, { [BM, 16] }>,
        critic: &Tensor<f32, { [-1, 16] }>,
        observations: &Tensor<f32, { [-1, O] }>,
        t: i32,
        row_b0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let o: Tile<f32, { [BM, O] }> = observations
            .partition(shape![BM, O])
            .load([row_b0 + pid.0, 0i32]);
        let o_e: Tile<E, { [BM, O] }> = convert_tile(o);
        observations_out
            .partition_mut(shape![BG, B, O])
            .store(o_e.reshape(shape![BG, B, O]), [0i32, t, 0i32]);

        let actor_tile: Tile<f32, { [BM, 16] }> = load_tile_mut(actor);
        let critic_tile: Tile<f32, { [BM, 16] }> =
            critic.partition(shape![BM, 16]).load([pid.0, 0i32]);
        let merged = actor_with_value::<BM, VALUE>(actor_tile, critic_tile);
        actor.store(merged);
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn merge_critic_values<const VALUE: i32>(
        actor: &mut Tensor<f32, { [1, 16, 16] }>,
        critic: &Tensor<f32, { [-1, -1, 16] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let actor_tile: Tile<f32, { [1, 16, 16] }> = load_tile_mut(actor);
        let critic_tile: Tile<f32, { [1, 16, 16] }> = critic
            .partition(shape![1, 16, 16])
            .load([pid.0, pid.1, 0i32]);
        let merged = actor_with_value::<16, VALUE>(
            actor_tile.reshape(shape![16, 16]),
            critic_tile.reshape(shape![16, 16]),
        );
        actor.store(merged.reshape(shape![1, 16, 16]));
    }

    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn split_critic_gradients<E: ElementType, const VALUE: i32>(
        actor: &mut Tensor<E, { [1, 16, 16] }>,
        critic: &mut Tensor<E, { [1, 16, 16] }>,
    ) {
        let zero_index = scalar_to_tile(0i32);
        let actor_col = scalar_to_tile(VALUE);
        let packed: Tile<E, { [1, 16, 16] }> = load_tile_mut(actor);
        let value: Tile<E, { [1, 16, 1] }> = extract(packed, [zero_index, zero_index, actor_col]);
        let zero: Tile<f32, { [1, 16, 1] }> = constant(0.0f32, shape![1, 16, 1]);
        let zero_row: Tile<f32, { [1, 16, 16] }> = constant(0.0f32, shape![1, 16, 16]);
        let empty: Tile<E, { [1, 16, 1] }> = convert_tile(zero);
        let empty_row: Tile<E, { [1, 16, 16] }> = convert_tile(zero_row);
        // SAFETY: the actor value column is validated in 2..16. The critic uses column 2.
        let (actor_grad, critic_grad) = unsafe {
            let a: Tile<E, { [1, 16, 16] }> =
                insert(empty, packed, [zero_index, zero_index, actor_col]);
            let c: Tile<E, { [1, 16, 16] }> = insert(
                value,
                empty_row,
                [zero_index, zero_index, scalar_to_tile(2i32)],
            );
            (a, c)
        };
        actor.store(actor_grad);
        critic.store(critic_grad);
    }
}

pub(crate) use critic_k::{merge_critic_values, record_critic_step, split_critic_gradients};
