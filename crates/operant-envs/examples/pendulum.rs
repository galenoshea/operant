//! Train bounded continuous actions on GPU, then evaluate a saved checkpoint on CPU.

use operant::prelude::*;
use operant_envs::pendulum::{PENDULUM_STEPS, Pendulum, PendulumState};
use operant_monitor::Session;
use std::path::Path;

fn main() -> Result<()> {
    let seed = std::env::args().nth(1).map_or(Ok(73), |arg| {
        arg.parse::<u64>()
            .map_err(|_| Error::Config("expected an optional integer training seed".into()))
    })?;
    let path = Path::new("checkpoints/pendulum.policy");
    let cfg = PpoConfig {
        agents: 1024,
        seed,
        total_timesteps: 8_388_608,
        update_epochs: 4,
        lr: 0.003,
        ent_coef: 0.002,
        vf_coef: 0.5,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);
    Session::new("Operant · Continuous Pendulum")
        .tui(false)
        .checkpoint(path)
        .train(cfg, |ctx| {
            Pendulum::new(&ctx.stream, ctx.num_envs, ctx.seed)
        })?;

    let mut policy = HostPolicy::new(PolicyWeights::load(path)?);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5_119);
    let mut trained_return = 0.0;
    let mut zero_torque_return = 0.0;
    for _ in 0..32 {
        let initial = PendulumState::sample(&mut rng);
        let mut state = initial;
        let mut baseline = initial;
        let mut action = [0.0];
        for _ in 0..PENDULUM_STEPS {
            policy.act_continuous_into(&state.observation(), &mut action)?;
            let (next, reward) = state.step(action[0]);
            let (baseline_next, baseline_reward) = baseline.step(0.0);
            state = next;
            baseline = baseline_next;
            trained_return += reward;
            zero_torque_return += baseline_reward;
        }
    }
    println!(
        "Mean CPU return over 32 held-out starts: trained {:.2}, zero torque {:.2}",
        trained_return / 32.0,
        zero_torque_return / 32.0,
    );
    Ok(())
}
