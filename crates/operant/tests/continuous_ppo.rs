//! Gaussian PPO loss and gradients against a double-precision CPU reference.

#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

use cutile::prelude::*;
use operant::kernels::ppo_seq_gaussian;
use operant::{CudaContext, generics, tensor_from_host, tensor_to_host, zeros};

const B: usize = 4;
const TB: usize = 16;
const REWARD: f32 = 0.4;
const ENTROPY: f32 = 0.03;
const ADVANTAGE: f32 = 0.275;

fn gaussian_terms(dec: &[f64; 16], raw: &[f32], noise: &[f32]) -> (f64, f64) {
    raw.iter()
        .zip(noise)
        .enumerate()
        .fold((0.0, 0.0), |(logp, entropy), (d, (&action, &noise))| {
            let log_std = 2.0 * dec[8 + d].tanh() - 1.0;
            let std = log_std.exp();
            let residual = (f64::from(action) - dec[d]) / std;
            let sampled = dec[d] + std * f64::from(noise);
            let abs = sampled.abs();
            let jacobian = 2.0 * (std::f64::consts::LN_2 - abs - (-2.0 * abs).exp().ln_1p());
            let normalizer = 0.5 * std::f64::consts::TAU.ln();
            (
                logp - 0.5 * residual * residual - log_std - normalizer,
                entropy + jacobian + 0.5 * f64::from(noise).powi(2) + log_std + normalizer,
            )
        })
}

#[test]
fn gaussian_sequence_matches_cpu_at_scalar_and_padded_vector_widths() {
    if !cuda::gpu_available("gaussian_sequence_matches_cpu_at_scalar_and_padded_vector_widths") {
        return;
    }
    const GAMMA: f32 = 0.5;
    const FINAL_VALUE: f32 = 0.75;
    const RETURN: f32 = REWARD + GAMMA * FINAL_VALUE;
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    for dims in [1usize, 3, 7] {
        let stride = dims.next_power_of_two();
        let mut decoder = [0.0; 16];
        let mut sample = vec![0.0; 2 * stride];
        for d in 0..dims {
            // The first action is already saturated after tanh. The remaining dimensions
            // exercise the joint probability, including inactive columns in padded rows.
            decoder[d] = if d == 0 { 12.0 } else { 0.3 * d as f32 };
            decoder[8 + d] = 0.11 * (d as f32 - 1.0);
            sample[d] = decoder[d] + 0.17;
            sample[stride + d] = 0.27 * (d as f32 - 0.5);
        }
        decoder[15] = 0.25;
        let f64_decoder = decoder.map(f64::from);
        let (old_lp, entropy) = gaussian_terms(
            &f64_decoder,
            &sample[..dims],
            &sample[stride..stride + dims],
        );
        let aux = [
            0.0,
            old_lp as f32,
            RETURN - ADVANTAGE,
            REWARD,
            0.0,
            1.0,
            FINAL_VALUE,
            0.0,
        ];
        let dec = tensor_from_host(&stream, &decoder.repeat(TB), &[1, TB, 16]).unwrap();
        let aux = tensor_from_host(&stream, &aux.repeat(TB), &[1, TB, 8]).unwrap();
        let samples = tensor_from_host(&stream, &sample.repeat(TB), &[1, TB, stride * 2]).unwrap();
        let tail = tensor_from_host(&stream, &[12.0, REWARD, 0.0, 1.0].repeat(B), &[B, 4]).unwrap();
        let mut gradient = zeros::<f32>(&stream, &[1, TB, 16]).unwrap();
        let mut stats = zeros::<f32>(&stream, &[B, 16]).unwrap();
        // SAFETY: all tensors have one four-step group of four slots and their exact padded strides.
        unsafe {
            ppo_seq_gaussian(
                (&mut gradient).partition([1, TB, 16]),
                (&mut stats).partition([B, 16]),
                &dec,
                &aux,
                &tail,
                &samples,
                0,
                GAMMA,
                0.0,
                0.2,
                1.0,
                0.5,
                ENTROPY,
                1.0 / TB as f32,
            )
            .generics(generics!["f32", B, TB, 1, dims, stride, stride * 2, true])
            .sync_on(&stream)
        }
        .unwrap();
        let gradient = tensor_to_host(&gradient, &stream).unwrap();
        let stats = tensor_to_host(&stats, &stream).unwrap();
        let gpu_entropy: f32 = stats.as_chunks::<16>().0.iter().map(|s| s[2]).sum();
        assert!((f64::from(gpu_entropy) - entropy).abs() < 1e-4);
        let objective = |dec: &[f64; 16]| {
            let (lp, entropy) =
                gaussian_terms(dec, &sample[..dims], &sample[stride..stride + dims]);
            (-f64::from(ADVANTAGE) * (lp - old_lp).exp() - f64::from(ENTROPY) * entropy
                + 0.25 * (dec[15] - f64::from(RETURN)).powi(2))
                / TB as f64
        };
        for (col, actual) in gradient[..16].iter().enumerate() {
            let mut lo = f64_decoder;
            let mut hi = f64_decoder;
            lo[col] -= 1e-5;
            hi[col] += 1e-5;
            let expected = (objective(&hi) - objective(&lo)) / 2e-5;
            assert!(
                (f64::from(*actual) - expected).abs() < 1e-5,
                "{dims} dimensions, column {col}: GPU {actual}, CPU {expected}"
            );
        }
    }
}

#[test]
fn gaussian_rollout_is_seeded_and_pads_vector_actions() {
    if !cuda::gpu_available("gaussian_rollout_is_seeded_and_pads_vector_actions") {
        return;
    }
    const AGENTS: usize = 16;
    const GROUPS: usize = AGENTS / B;
    const DIMS: usize = 3;
    const STRIDE: usize = 4;
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let obs = zeros::<f32>(&stream, &[AGENTS, 16]).unwrap();
    let decoder = zeros::<f32>(&stream, &[AGENTS, 16]).unwrap();
    let flags = zeros::<f32>(&stream, &[AGENTS, 1]).unwrap();
    let sample = |seed: i32| {
        let mut rollout_obs = zeros::<f32>(&stream, &[GROUPS, TB, 16]).unwrap();
        let mut aux = zeros::<f32>(&stream, &[GROUPS, TB, 8]).unwrap();
        let mut term = zeros::<f32>(&stream, &[GROUPS, TB, 1]).unwrap();
        let mut samples = zeros::<f32>(&stream, &[GROUPS, TB, 2 * STRIDE]).unwrap();
        let mut episode = zeros::<f32>(&stream, &[AGENTS, 8]).unwrap();
        let mut step = zeros::<i32>(&stream, &[AGENTS, 1]).unwrap();
        let actions = zeros::<f32>(&stream, &[AGENTS, STRIDE]).unwrap();
        // SAFETY: a single block owns all 16 slots. Rollout, step, and action buffers have
        // the exact dimensions of the kernel and remain live through sync_on.
        unsafe {
            operant::kernels::sample_gaussian(
                (&mut rollout_obs).partition([GROUPS, TB, 16]),
                (&mut aux).partition([GROUPS, TB, 8]),
                (&mut term).partition([GROUPS, TB, 1]),
                (&mut samples).partition([GROUPS, TB, 2 * STRIDE]),
                (&mut episode).partition([AGENTS, 8]),
                (&mut step).partition([AGENTS, 1]),
                &actions,
                &decoder,
                &obs,
                &flags,
                &flags,
                &flags,
                0,
                0,
                seed,
            )
            .generics(generics![
                "f32",
                AGENTS,
                GROUPS,
                B,
                TB,
                16,
                DIMS,
                STRIDE,
                2 * STRIDE
            ])
            .sync_on(&stream)
        }
        .unwrap();
        tensor_to_host(&actions, &stream).unwrap()
    };
    let first = sample(5);
    assert_eq!(first, sample(5));
    assert_ne!(first, sample(6));
    for action in first.as_chunks::<STRIDE>().0 {
        assert!(action[..DIMS].iter().all(|x| (-1.0..=1.0).contains(x)));
        assert!(action[..DIMS].windows(2).any(|pair| pair[0] != pair[1]));
        assert_eq!(action[DIMS], 0.0);
    }
}
