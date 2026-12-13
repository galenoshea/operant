//! Config and environment contract validation runs before GPU allocations.
#[path = "support/cuda.rs"]
mod cuda;

use std::sync::Arc;

use operant::env::{Env, EnvLayout, EnvSpec, ROW, Scope, StepIo};
use operant::ppo::{Ppo, PpoConfig};
use operant::{CudaContext, CudaStream, Error, Result, tensor_from_host, zeros};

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

#[test]
fn role_ranges_form_an_exact_partition_of_the_slots() {
    let spec = EnvSpec::new(32, 4, 2).role_ranges([("left", 16), ("right", 16)]);
    let mut reordered = spec.clone();
    reordered.roles.reverse();
    assert!(EnvLayout::from_spec(&reordered).is_ok());

    let mut invalid = spec;
    for offset in [0, 17, 32, usize::MAX] {
        invalid.roles[1].offset = offset;
        assert!(matches!(
            EnvLayout::from_spec(&invalid),
            Err(Error::Config(_))
        ));
    }
}

impl Env for StubEnv {
    fn spec(&self) -> EnvSpec {
        EnvSpec::new(self.agents, self.obs_dim, self.n_actions)
    }
    fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
        Ok(())
    }
    fn record_step(&mut self, _scope: &Scope, _io: &mut StepIo<'_>) -> Result<()> {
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
    if !cuda::gpu_available("rejects_invalid_tensor_shapes_before_gpu_launch") {
        return;
    }
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.new_stream().expect("stream");

    assert!(matches!(
        tensor_from_host::<f32>(&stream, &[], &[0, i32::MAX as usize, 2]),
        Err(Error::Config(_))
    ));

    let mut obs = zeros(&stream, &[32, ROW]).expect("observation buffer");
    let actions = zeros(&stream, &[16, 1]).expect("action buffer");
    let mut rewards = zeros(&stream, &[16, 1]).expect("reward buffer");
    let mut terminated = zeros(&stream, &[16, 1]).expect("termination buffer");
    let mut truncated = zeros(&stream, &[16, 1]).expect("truncation buffer");
    let mut mask = zeros(&stream, &[16, ROW]).expect("mask buffer");
    let io = StepIo {
        layout: EnvLayout {
            num_envs: 16,
            obs_dim: 4,
            obs_stride: ROW,
            critic_obs_dim: 0,
            n_actions: 2,
            action_branches: Default::default(),
            uses_action_mask: false,
            uses_final_observations: false,
            continuous_dims: 0,
            metric_count: 0,
            metric_stride: 0,
        },
        obs: &mut obs,
        critic_obs: None,
        final_obs: None,
        final_critic_obs: None,
        actions: &actions,
        rewards: &mut rewards,
        terminated: &mut terminated,
        truncated: &mut truncated,
        mask: &mut mask,
        metrics: None,
    };
    assert!(io.validate().is_err());
}

#[test]
fn rejects_unsupported_action_counts_before_allocating() {
    if !cuda::gpu_available("rejects_unsupported_action_counts_before_allocating") {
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

#[test]
fn continuous_layout_is_padded_and_rejects_discrete_masks() {
    use operant::env::EnvLayout;
    use operant::policy::{MinGru, Mlp, Policy};

    let layout = EnvLayout::from_spec(&EnvSpec::continuous(256, 3, 3)).unwrap();
    assert_eq!(layout.action_stride(), 4);
    assert_eq!(layout.continuous_dims, 3);
    assert_eq!(layout.n_actions, 0);
    assert!(Mlp::default().validate_layout(&layout).is_ok());
    assert!(MinGru::default().validate_layout(&layout).is_err());
    assert!(EnvLayout::from_spec(&EnvSpec::continuous(256, 3, 0)).is_err());
    assert!(EnvLayout::from_spec(&EnvSpec::continuous(256, 3, 8)).is_err());
    assert!(EnvLayout::from_spec(&EnvSpec::continuous(256, 3, 1).masked()).is_err());
}

#[test]
fn centralized_critic_layout_has_independent_padding() {
    use operant::env::{EnvLayout, MAX_OBS_DIM};
    use operant::policy::{MinGru, Mlp, Policy};

    let layout = EnvLayout::from_spec(&EnvSpec::new(256, 3, 2).critic_observations(17)).unwrap();
    assert_eq!(layout.obs_stride, 16);
    assert_eq!(layout.critic_obs_stride(), 32);
    assert!(Mlp::default().validate_layout(&layout).is_ok());
    assert!(MinGru::default().validate_layout(&layout).is_err());
    let oversized = EnvSpec::new(256, 3, 2).critic_observations(MAX_OBS_DIM + 1);
    assert!(EnvLayout::from_spec(&oversized).is_err());
}

#[test]
fn custom_layout_validation_cannot_implicitly_enable_ppo_features() {
    use operant::ActionBranches;
    use operant::policy::{Elem, Mlp, MlpState, Policy, PolicyBuildSpec};

    struct LayoutEnv(EnvSpec);
    impl Env for LayoutEnv {
        fn spec(&self) -> EnvSpec {
            self.0.clone()
        }

        fn reset(&mut self, _stream: &Arc<CudaStream>, _io: &mut StepIo<'_>) -> Result<()> {
            Ok(())
        }

        fn record_step(&mut self, _scope: &Scope, _io: &mut StepIo<'_>) -> Result<()> {
            Ok(())
        }
    }

    struct DiscreteActor;
    impl Policy for DiscreteActor {
        type State<A: Elem> = MlpState<A>;

        fn validate_layout(&self, _layout: &EnvLayout) -> Result<()> {
            Ok(())
        }

        fn build<A: Elem>(
            &self,
            _stream: &Arc<CudaStream>,
            _spec: PolicyBuildSpec,
        ) -> Result<Self::State<A>> {
            panic!("incompatible policies must fail preflight")
        }
    }

    let cfg = PpoConfig {
        agents: 256,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    assert!(
        cfg.validate_with(&LayoutEnv(EnvSpec::new(256, 3, 2)), &DiscreteActor)
            .is_ok()
    );
    for spec in [
        EnvSpec::continuous(256, 3, 1),
        EnvSpec::multi_discrete(256, 3, ActionBranches::new(&[2, 3]).unwrap()),
        EnvSpec::new(256, 3, 2).critic_observations(4),
    ] {
        let env = LayoutEnv(spec);
        assert!(cfg.validate_with(&env, &Mlp::default()).is_ok());
        assert!(
            cfg.validate_with(&env, &DiscreteActor).is_err(),
            "{:?}",
            env.0
        );
    }
}

#[test]
fn multi_discrete_layout_validates_and_pads_branches() {
    use operant::ActionBranches;
    use operant::policy::{MinGru, Mlp, Policy};

    assert!(ActionBranches::new(&[4]).is_err());
    assert!(ActionBranches::new(&[3, 1, 4]).is_err());
    assert!(ActionBranches::new(&[8, 8]).is_err());
    let branches = ActionBranches::new(&[3, 2, 4]).unwrap();
    let spec = EnvSpec::multi_discrete(256, 5, branches).masked();
    let layout = EnvLayout::from_spec(&spec).unwrap();
    assert_eq!(layout.n_actions, 9);
    assert_eq!(layout.action_stride(), 4);
    assert_eq!(layout.action_components(), 3);
    assert!(Mlp::default().validate_layout(&layout).is_ok());
    assert!(MinGru::default().validate_layout(&layout).is_err());
}
