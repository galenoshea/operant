//! Small multi-discrete environment shared by the training example and benchmark.

use std::sync::Arc;

use operant::prelude::*;

const BM: usize = 16;

pub(super) struct TwoChoices {
    slots: usize,
    branches: ActionBranches,
    obs: GpuTensor<f32>,
    targets: GpuTensor<f32>,
    mask: Option<GpuTensor<f32>>,
}

impl TwoChoices {
    pub(super) fn new(stream: &Arc<CudaStream>, slots: usize, masked: bool) -> Result<Self> {
        if slots == 0 || !slots.is_multiple_of(BM) {
            return Err(Error::Config(format!(
                "TwoChoices needs a nonzero multiple of {BM} slots"
            )));
        }
        let branches = ActionBranches::new(&[3, 2])?;
        let mut obs = vec![0.0; slots * ROW];
        let mut actions = Vec::with_capacity(slots * 2);
        let mut mask = masked.then(|| vec![1.0; slots * ROW]);
        for (i, row) in obs.as_chunks_mut::<ROW>().0.iter_mut().enumerate() {
            let (first, second) = (i % 3, (i / 3) % 2);
            row[first] = 1.0;
            row[3 + second] = 1.0;
            actions.extend([first as f32, second as f32]);
            if let Some(mask) = &mut mask {
                mask[i * ROW + (first + 1) % 3] = 0.0;
            }
        }
        Ok(Self {
            slots,
            branches,
            obs: tensor_from_host(stream, &obs, &[slots, ROW])?,
            targets: tensor_from_host(stream, &actions, &[slots, 2])?,
            mask: mask
                .as_ref()
                .map(|m| tensor_from_host(stream, m, &[slots, ROW]))
                .transpose()?,
        })
    }
}

impl Env for TwoChoices {
    fn spec(&self) -> EnvSpec {
        let spec = EnvSpec::multi_discrete(self.slots, 5, self.branches);
        if self.mask.is_some() {
            spec.masked()
        } else {
            spec
        }
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        copy_tensor_2d(stream, io.obs, &self.obs)?;
        if let Some(mask) = &self.mask {
            copy_tensor_2d(stream, io.mask, mask)?;
        }
        Ok(())
    }

    fn record_step(&mut self, scope: &Scope, io: &mut StepIo<'_>) -> Result<()> {
        // SAFETY: the validated layout gives each block BM rows of two actions and
        // one reward/flag per row. The target rows are in the same slot order.
        unsafe {
            scope.record(
                kernels::step(
                    io.rewards.partition([BM, 1]),
                    io.terminated.partition([BM, 1]),
                    io.truncated.partition([BM, 1]),
                    io.actions,
                    &self.targets,
                )
                .generics(generics![BM]),
            )?;
        }
        Ok(())
    }
}

#[cutile::module]
mod kernels {
    use cutile::core::*;

    #[cutile::entry(unchecked_accesses = true)]
    pub(super) unsafe fn step<const BM: i32>(
        reward: &mut Tensor<f32, { [BM, 1] }>,
        terminated: &mut Tensor<f32, { [BM, 1] }>,
        truncated: &mut Tensor<f32, { [BM, 1] }>,
        action: &Tensor<f32, { [-1, 2] }>,
        target: &Tensor<f32, { [-1, 2] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let shape = shape![BM, 2];
        let a: Tile<f32, { [BM, 2] }> = action.partition(shape).load([pid.0, 0i32]);
        let t: Tile<f32, { [BM, 2] }> = target.partition(shape).load([pid.0, 0i32]);
        let yes: Tile<f32, { [BM, 2] }> = constant(1.0f32, shape);
        let no: Tile<f32, { [BM, 2] }> = constant(0.0f32, shape);
        let correct: Tile<f32, { [BM] }> = reduce_min(select(eq_tile(a, t), yes, no), 1i32);
        let one: Tile<f32, { [BM, 1] }> = constant(1.0f32, shape![BM, 1]);
        let zero: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        reward.store(correct.reshape(shape![BM, 1]));
        terminated.store(one);
        truncated.store(zero);
    }
}
