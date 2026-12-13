//! Joint probability, entropy, and PPO gradients for independent categorical branches.

#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use cutile::prelude::*;
use operant::kernels::ppo_seq_multi_discrete;
use operant::prelude::*;

fn categorical(decoder: &[f64], legal: &[f32], picked: usize) -> (f64, f64) {
    let sum: f64 = decoder
        .iter()
        .zip(legal)
        .filter(|&(_, &mask)| mask > 0.0)
        .map(|(&x, _)| x.exp())
        .sum();
    let logz = sum.ln();
    let entropy = decoder
        .iter()
        .zip(legal)
        .filter(|&(_, &mask)| mask > 0.0)
        .map(|(&x, _)| (logz - x) * (x - logz).exp())
        .sum();
    (decoder[picked] - logz, entropy)
}

fn joint(decoder: &[f64; ROW], mask: &[f32; ROW]) -> (f64, f64) {
    let (p1, h1) = categorical(&decoder[..3], &mask[..3], 2);
    let (p2, h2) = categorical(&decoder[3..5], &mask[3..5], 0);
    (p1 + p2, h1 + h2)
}

#[test]
fn multi_discrete_gradients_match_joint_cpu_objective() {
    if !cuda::gpu_available("multi_discrete_gradients_match_joint_cpu_objective") {
        return;
    }
    const B: usize = 4;
    const TB: usize = 16;
    const ADV: f32 = 0.275;
    const REWARD: f32 = 0.4;
    const ENT: f32 = 0.03;
    const GAMMA: f32 = 0.5;
    const FINAL_VALUE: f32 = 0.75;
    const RETURN: f32 = REWARD + GAMMA * FINAL_VALUE;
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let mut decoder = [12.0; ROW];
    decoder[..6].copy_from_slice(&[0.2, -0.3, 0.7, 0.4, -0.1, 0.25]);
    let dec64 = decoder.map(f64::from);
    let dec = tensor_from_host(&stream, &decoder.repeat(TB), &[1, TB, ROW]).unwrap();
    let tail = tensor_from_host(&stream, &[12.0, REWARD, 0.0, 1.0].repeat(B), &[B, 4]).unwrap();
    for masked in [false, true] {
        let mut legal = [1.0; ROW];
        if masked {
            legal[1] = 0.0;
        }
        let (old_lp, entropy) = joint(&dec64, &legal);
        let action_bits = ((1u32 << 2) | (1u32 << 3)) as f32;
        let aux = [
            action_bits,
            old_lp as f32,
            RETURN - ADV,
            REWARD,
            0.0,
            1.0,
            FINAL_VALUE,
            0.0,
        ];
        let aux = tensor_from_host(&stream, &aux.repeat(TB), &[1, TB, 8]).unwrap();
        let mask = tensor_from_host(&stream, &legal.repeat(TB), &[1, TB, ROW]).unwrap();
        let mut gradient = zeros::<f32>(&stream, &[1, TB, ROW]).unwrap();
        let mut stats = zeros::<f32>(&stream, &[B, ROW]).unwrap();
        // SAFETY: one block covers four steps of four slots, all inputs and outputs have the
        // corresponding contiguous shapes, and 0x23 encodes branches of sizes three and two.
        unsafe {
            ppo_seq_multi_discrete(
                (&mut gradient).partition([1, TB, ROW]),
                (&mut stats).partition([B, ROW]),
                &dec,
                &aux,
                &tail,
                &mask,
                0,
                GAMMA,
                0.0,
                0.2,
                1.0,
                0.5,
                ENT,
                1.0 / TB as f32,
            )
            .generics(generics!["f32", B, TB, 1, 5, 2, 0x23, masked, true])
            .sync_on(&stream)
        }
        .unwrap();
        let grid = tensor_to_host(&gradient, &stream).unwrap();
        let stats = tensor_to_host(&stats, &stream).unwrap();
        let gpu_entropy: f32 = stats.as_chunks::<ROW>().0.iter().map(|s| s[2]).sum();
        assert!((f64::from(gpu_entropy) - entropy).abs() < 1e-5);

        let objective = |x: &[f64; ROW]| {
            let (lp, entropy) = joint(x, &legal);
            (-f64::from(ADV) * (lp - old_lp).exp() - f64::from(ENT) * entropy
                + 0.25 * (x[5] - f64::from(RETURN)).powi(2))
                / TB as f64
        };
        for (col, &gpu) in grid[..ROW].iter().enumerate() {
            let mut lo = dec64;
            let mut hi = dec64;
            lo[col] -= 1e-5;
            hi[col] += 1e-5;
            let expected = (objective(&hi) - objective(&lo)) / 2e-5;
            assert!(
                (f64::from(gpu) - expected).abs() < 2e-6,
                "masked={masked}, column {col}: GPU {gpu}, CPU {expected}"
            );
        }
    }
}

#[test]
fn multi_discrete_sampler_respects_each_mask_and_pads_actions() {
    if !cuda::gpu_available("multi_discrete_sampler_respects_each_mask_and_pads_actions") {
        return;
    }
    const BM: usize = 16;
    const B: usize = 4;
    const BG: usize = BM / B;
    const TB: usize = 16;
    const STRIDE: usize = 4;
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let obs = zeros::<f32>(&stream, &[BM, ROW]).unwrap();
    let decoder = zeros::<f32>(&stream, &[BM, ROW]).unwrap();
    let flags = zeros::<f32>(&stream, &[BM, 1]).unwrap();
    let mut legal = [0.0; ROW];
    for index in [2, 4, 8] {
        legal[index] = 1.0;
    }
    let mask = tensor_from_host(&stream, &legal.repeat(BM), &[BM, ROW]).unwrap();
    let mut rollout_obs = zeros::<f32>(&stream, &[BG, TB, ROW]).unwrap();
    let mut aux = zeros::<f32>(&stream, &[BG, TB, 8]).unwrap();
    let mut term = zeros::<f32>(&stream, &[BG, TB, 1]).unwrap();
    let saved_mask = zeros::<f32>(&stream, &[BG, TB, ROW]).unwrap();
    let mut episode = zeros::<f32>(&stream, &[BM, 8]).unwrap();
    let mut step = zeros::<i32>(&stream, &[BM, 1]).unwrap();
    let actions = zeros::<f32>(&stream, &[BM, STRIDE]).unwrap();
    // SAFETY: one block owns all slots and the rollout tensors have the corresponding
    // contiguous layouts. The count and packing describe [3, 2, 4] with one legal choice each.
    unsafe {
        operant::kernels::sample_multi_discrete(
            (&mut rollout_obs).partition([BG, TB, ROW]),
            (&mut aux).partition([BG, TB, 8]),
            (&mut term).partition([BG, TB, 1]),
            &saved_mask,
            (&mut episode).partition([BM, 8]),
            (&mut step).partition([BM, 1]),
            &actions,
            &decoder,
            &obs,
            &flags,
            &flags,
            &flags,
            &mask,
            0,
            0,
            23,
        )
        .generics(generics![
            "f32", BM, BG, B, TB, ROW, 9, STRIDE, 3, 0x423, true
        ])
        .sync_on(&stream)
    }
    .unwrap();
    let actions = tensor_to_host(&actions, &stream).unwrap();
    for row in actions.as_chunks::<STRIDE>().0 {
        assert_eq!(*row, [2.0, 1.0, 3.0, 0.0]);
    }
    let saved = tensor_to_host(&saved_mask, &stream).unwrap();
    for group in saved.as_chunks::<{ TB * ROW }>().0 {
        assert_eq!(&group[..B * ROW], &legal.repeat(B));
    }
}
