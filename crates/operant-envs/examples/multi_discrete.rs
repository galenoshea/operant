//! Train two categorical decisions per agent and evaluate the actor on the CPU.

use std::path::Path;

use operant::prelude::*;

#[path = "support/two_choices.rs"]
mod two_choices;

use two_choices::TwoChoices;

const SLOTS: usize = 1024;
fn train(masked: bool, execution: Execution, precision: Precision) -> Result<PolicyWeights> {
    enable_jit_cache()?;
    let stream = CudaContext::new(0)?.new_stream()?;
    let cfg = PpoConfig {
        agents: SLOTS,
        horizon: 16,
        lr: 0.025,
        ent_coef: 0.001,
        total_timesteps: SLOTS as u64 * 16 * 96,
        execution,
        precision,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(SLOTS);
    let env = TwoChoices::new(&stream, SLOTS, masked)?;
    let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(32))?;
    run_ppo(
        &mut ppo,
        RunnerConfig::from(&cfg),
        || false,
        |_, _| Ok(RunControl::Continue),
    )?;
    ppo.policy_weights(0)
}

fn evaluate(weights: PolicyWeights) -> Result<usize> {
    let mut policy = HostPolicy::new(weights);
    let mut correct = 0;
    for first in 0..3 {
        for second in 0..2 {
            let mut obs = [0.0; 5];
            obs[first] = 1.0;
            obs[3 + second] = 1.0;
            let mut action = [0; 2];
            policy.act_multi_discrete_into(&obs, &mut action)?;
            correct += usize::from(action == [first as u32, second as u32]);
        }
    }
    Ok(correct)
}

fn main() -> Result<()> {
    let path = Path::new("checkpoints/multi_discrete.policy");
    train(false, Execution::Sync, Precision::Fp32)?.save(path)?;
    let correct = evaluate(PolicyWeights::load(path)?)?;
    println!("The CPU policy chose both actions correctly in {correct}/6 cases.");
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[path = "../tests/support/cuda.rs"]
mod cuda;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_discrete_policy_learns_in_sync_and_masked_async() {
        if !cuda::gpu_available("multi_discrete_policy_learns_in_sync_and_masked_async") {
            return;
        }
        for (masked, execution, precision) in [
            (false, Execution::Sync, Precision::Fp32),
            (true, Execution::Async, Precision::Bf16),
        ] {
            assert_eq!(
                evaluate(train(masked, execution, precision).unwrap()).unwrap(),
                6
            );
        }
    }
}
