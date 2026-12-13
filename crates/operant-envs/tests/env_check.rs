#![cfg(feature = "cuda")]

#[path = "support/cuda.rs"]
mod cuda;

#[path = "../examples/support/two_choices.rs"]
mod two_choices;

use operant::env::{Env, EnvHarness};
use operant::{CudaContext, CudaStream, Result};
use operant_envs::{
    cartpole::CartPole, cooperative_switches::CooperativeSwitches, lunar_lander::LunarLander,
    pendulum::Pendulum,
};
use std::{num::NonZeroUsize, sync::Arc};

fn check<E: Env>(stream: &Arc<CudaStream>, build: impl Fn() -> Result<E>) {
    let mut first = EnvHarness::new(stream.clone(), build().unwrap()).unwrap();
    let mut repeat = EnvHarness::new(stream.clone(), build().unwrap()).unwrap();
    assert_eq!(first.obs().unwrap(), repeat.obs().unwrap());
    first
        .check_seeded(
            91,
            NonZeroUsize::new(256).unwrap(),
            |step, actions, snapshot| {
                if snapshot.layout.uses_action_mask {
                    let mask = repeat.mask()?;
                    for (slot, row) in actions
                        .chunks_exact(snapshot.layout.action_components())
                        .enumerate()
                    {
                        let mut offset = 0;
                        for (&action, size) in
                            row.iter().zip(snapshot.layout.action_branches.sizes())
                        {
                            assert_eq!(
                                mask[slot * operant::env::ROW + offset + action as usize],
                                1.0
                            );
                            offset += size;
                        }
                    }
                }
                let expected = repeat.step(actions)?;
                assert_eq!(snapshot.obs, expected.obs, "repeatability at step {step}");
                assert_eq!(snapshot.rewards, expected.rewards);
                assert_eq!(snapshot.terminated, expected.terminated);
                assert_eq!(snapshot.truncated, expected.truncated);
                assert_eq!(snapshot.critic_obs, expected.critic_obs);
                assert_eq!(snapshot.final_obs, expected.final_obs);
                assert_eq!(snapshot.metrics, expected.metrics);
                assert_eq!(snapshot.mask, expected.mask);
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn bundled_environments_pass_seeded_checks_and_repeat_across_resets() {
    if !cuda::gpu_available("bundled_environments_pass_seeded_checks_and_repeat_across_resets") {
        return;
    }
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    check(&stream, || CartPole::new(&stream, 16, 73));
    check(&stream, || LunarLander::new(&stream, 16, 73));
    check(&stream, || Pendulum::new(&stream, 16, 73));
    check(&stream, || CooperativeSwitches::new(&stream, 16, true));
    check(&stream, || two_choices::TwoChoices::new(&stream, 16, false));
    check(&stream, || two_choices::TwoChoices::new(&stream, 16, true));
}

#[test]
fn scalar_harness_actions_are_validated_before_launch() {
    if !cuda::gpu_available("scalar_harness_actions_are_validated_before_launch") {
        return;
    }
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let env = CartPole::new(&stream, 16, 73).unwrap();
    let mut harness = EnvHarness::new(stream, env).unwrap();
    for invalid in [-1.0, 0.5, 2.0, f32::NAN, f32::INFINITY] {
        assert!(harness.step(&[invalid; 16]).is_err());
    }
}
