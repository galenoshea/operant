# Operant for Python

Build locally from the repository root with CPython 3.10 or newer and Rust. Training also requires the [CUDA toolchain](../../docs/COMPATIBILITY.md). The package name is `operant-rl` and the import is `operant`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'maturin>=1.16,<2'
maturin develop -m crates/operant-python/Cargo.toml --features cuda
```

Omit `--features cuda` for CPU inference only. For a standalone wheel, run `scripts/build-wheel.sh cpu` or `scripts/build-wheel.sh cuda` from a Git checkout. The script builds the current commit and writes to `dist/cpu` or `dist/cuda`.

## Training

```python
import operant

with operant.PPO("Pendulum", agents=1024, precision="bf16", seed=73,
                 total_timesteps=8_388_608) as trainer:
    for _ in range(4):
        stats = trainer.train(steps=2_097_152)
        print(stats["total_steps"], stats["sps"], stats["ppo/value_loss"])
    trainer.save("pendulum.policy")
    actor = trainer.policy()
```

Each trainer owns a Rust thread and keeps its graphs and optimizer alive until closed. Training releases the GIL. Simulation, sampling, updates and statistics sampling run in Rust. Request large batches of steps to amortize the call and final readback. Use a context manager or call `close()` before process exit. Create trainers after spawning child processes.

- `CartPole` and `LunarLander` use MinGRU. `Pendulum` uses a continuous MLP. `CooperativeSwitches` uses a shared MLP actor with a centralized critic and two slots per world.
- Choose `execution="sync"` or `"async"`, `precision="bf16"` or `"fp32"`, and an integer `device`. Use `lr`, `gamma`, `gae_lambda`, `horizon`, `minibatch_agents` and `update_epochs` to override defaults.
- Each call adds at least `steps` transitions rounded up to complete rollouts. `total_timesteps` controls the cosine schedule. The learning rate stays at its floor beyond that budget.
- An optional positive `target_kl` stops the call after an iteration whose last minibatch exceeds the threshold. It adds one stats readback per iteration. Check `stopped_by_kl`.
- `steps`, `elapsed_secs` and `sps` cover this call. `total_steps` and `iterations` are cumulative. The remaining metrics describe the last statistics sample.

## CPU inference

```python
from operant import Policy

actor = Policy.load("pendulum.policy")
actions = actor.act_batch([[1.0, 0.0, 0.0], [0.0, 1.0, -0.1]])
```

Pass `label="LEFT"` to select a policy from a Rust bundle. Each input row has its own recurrent state. Pass `resets=[True, False]` to reset only the first row before acting. Reset all rows to resize a recurrent batch. Actions are greedy scalar indices, lists of branch indices, or lists of bounded continuous components. The batch API assumes all actions are legal. For legacy v1/v2 checkpoints without action metadata it assumes two actions.

The Python trainer accepts the built-in environments above. Use the Rust SDK for custom CUDA environments, explicit role routing, masked deployment and evaluation workers. Checkpoints preserve weights for inference and warm starts. To continue a training run with optimizer state intact, keep the same trainer open.
