//! Compare local PPO and MAPPO on the same seeded cooperative game.

use operant::prelude::*;
use operant_envs::cooperative_switches::{CooperativeSwitches, evaluate_switches};

fn main() -> Result<()> {
    let seed = std::env::args().nth(1).map_or(Ok(73), |arg| {
        arg.parse::<u64>()
            .map_err(|_| Error::Config("expected an optional integer training seed".into()))
    })?;
    enable_jit_cache()?;
    let stream = CudaContext::new(0)?.new_stream()?;
    let cfg = PpoConfig {
        agents: 1024,
        horizon: 16,
        lr: 0.02,
        ent_coef: 0.001,
        total_timesteps: 1024 * 16 * 80,
        seed,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(1024);
    for centralized in [false, true] {
        let env = CooperativeSwitches::new(&stream, cfg.agents / 2, centralized)?;
        let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(32))?;
        run_ppo(
            &mut ppo,
            RunnerConfig::from(&cfg),
            || false,
            |_, _| Ok(RunControl::Continue),
        )?;
        let (success_rate, value_mse) = evaluate_switches(ppo.policy_weights(0)?);
        let mode = if centralized { "MAPPO" } else { "Local PPO" };
        println!(
            "{mode} (seed {seed}) solved {:.0}% of worlds, value MSE {value_mse:.4}",
            100.0 * success_rate,
        );
    }
    Ok(())
}
