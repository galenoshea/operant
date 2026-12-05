//! Config and environment contract validation runs before GPU allocations.
use std::sync::Arc;

use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use operant::env::{CartPole, Env, ROW, StepIo};
use operant::ppo::{Ppo, PpoConfig};
use operant::{CudaContext, CudaStream, Error, Result, is_cuda_available, tensor_from_host, zeros};

fn cfg(agents: usize, minibatch_size: usize) -> PpoConfig {
    PpoConfig {
        agents,
        minibatch_size,
        ..PpoConfig::default()
    }
}

struct StubEnv {
    agents: usize,
    obs_dim: usize,
    n_actions: usize,
}

impl Env for StubEnv {
    fn num_envs(&self) -> usize {
        self.agents
    }
    fn obs_dim(&self) -> usize {
        self.obs_dim
    }
    fn n_actions(&self) -> usize {
        self.n_actions
    }
    fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
        Ok(())
    }
    fn record_step(
        &mut self,
        _scope: &Scope,
        _io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        Ok(())
    }
}

#[test]
fn accepts_defaults_and_rejects_bad_tilings() {
    assert!(PpoConfig::default().validate().is_ok());
    assert!(cfg(16384, 16384).validate().is_ok());
    assert!(cfg(4096, 32768).validate().is_ok());
    assert!(
        PpoConfig {
            horizon: 16,
            minibatch_size: 4096,
            update_epochs: 2,
            ..PpoConfig::default()
        }
        .validate()
        .is_ok()
    );
    assert!(
        PpoConfig {
            horizon: 64,
            minibatch_size: 16384,
            ..PpoConfig::default()
        }
        .validate()
        .is_ok()
    );
    for bad_horizon in [0, 8, 24, 128] {
        assert!(
            PpoConfig {
                horizon: bad_horizon,
                ..PpoConfig::default()
            }
            .validate()
            .is_err()
        );
    }
    assert!(
        PpoConfig {
            update_epochs: 0,
            ..PpoConfig::default()
        }
        .validate()
        .is_err()
    );
    for (agents, mb) in [
        (0, 16384),
        (4096, 0),
        (4096, 100),
        (3000, 16384),
        (4096, 8192 + 32),
        (1 << 22, 16384),
    ] {
        assert!(
            cfg(agents, mb).validate().is_err(),
            "({agents}, {mb}) must be rejected"
        );
    }
}

#[test]
fn rejects_invalid_tensor_shapes_before_gpu_launch() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    assert!(matches!(
        tensor_from_host::<f32>(&stream, &[], &[0, i32::MAX as usize, 2]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        CartPole::new(&stream, (usize::MAX / ROW) + 1, 73),
        Err(Error::Config(_))
    ));

    let mut env = CartPole::new(&stream, 16, 73).expect("valid CartPole");
    let mut obs = zeros(&stream, &[32, ROW]).expect("observation buffer");
    let actions = zeros(&stream, &[16, 1]).expect("action buffer");
    let mut rewards = zeros(&stream, &[16, 1]).expect("reward buffer");
    let mut terminated = zeros(&stream, &[16, 1]).expect("termination buffer");
    let mut truncated = zeros(&stream, &[16, 1]).expect("truncation buffer");
    let mut mask = zeros(&stream, &[16, ROW]).expect("mask buffer");
    let mut io = StepIo {
        obs: &mut obs,
        actions: &actions,
        rewards: &mut rewards,
        terminated: &mut terminated,
        truncated: &mut truncated,
        mask: &mut mask,
    };
    assert!(env.reset(&stream, &mut io).is_err());
}

#[test]
fn rejects_unsupported_action_counts_before_allocating() {
    if !is_cuda_available() {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");
    for bad_actions in [0, 1, 16, 32] {
        let env = StubEnv {
            agents: 4096,
            obs_dim: 4,
            n_actions: bad_actions,
        };
        assert!(
            Ppo::new(&stream, PpoConfig::default(), env).is_err(),
            "n_actions = {bad_actions} must be rejected"
        );
    }
    for bad_obs in [0, 129] {
        let env = StubEnv {
            agents: 4096,
            obs_dim: bad_obs,
            n_actions: 2,
        };
        assert!(
            Ppo::new(&stream, PpoConfig::default(), env).is_err(),
            "obs_dim = {bad_obs} must be rejected"
        );
    }
}
