<p align="center">
  <img src="docs/assets/operant-logo.png" width="176" height="161" alt="A cartoon pigeon pilots a rocket by pecking a bullseye">
</p>

<h1 align="center">Operant</h1>

<p align="center"><strong>GPU-resident reinforcement learning in Rust.</strong></p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#using-as-a-dependency">Install</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="crates/operant-python/README.md">Python</a> ·
  <a href="docs/USAGE.md">Usage guide</a>
</p>

Operant runs GPU environment simulation, policy rollouts, and learning in
captured CUDA graphs. The trainer pairs PPO and Muon with pluggable policies
(`MinGru` and `Mlp`) and custom GPU environments. Its kernels are written in
Rust and compiled with the
[NVIDIA CUDA Rust stack](https://github.com/NVIDIA/cuda-rust).

`v0.4.0` adds bounded continuous actions, multi-discrete actions, and an
optional centralized critic for multi-agent PPO with `Mlp`.
[Action spaces and MAPPO](docs/USAGE.md#centralized-critic-mappo)

## Quickstart

CUDA training requires an NVIDIA Ampere GPU or newer (`sm_80+`) and CUDA Toolkit
13.5 or later. The repo pins stable Rust 1.100.1 and defaults
`CUDA_TOOLKIT_PATH` to `/usr/local/cuda-13.5`. Set that variable if your
toolkit is installed elsewhere. [Rust toolchain](rust-toolchain.toml) · [Cargo config](.cargo/config.toml)

Run both commands from the repository root.

```sh
cargo train
cargo run --release -p operant-envs --no-default-features --example watch
```

`cargo train` opens a live terminal dashboard and saves a policy to
`checkpoints/cartpole.policy` when training ends. Training JIT-compiles the GPU
kernels at startup. Press `q` to stop training early and save the current policy.
The `watch` example loads that checkpoint and runs the policy on the CPU in a
50 Hz terminal viewer.

The [usage guide](docs/USAGE.md) covers training options, JSONL metrics, custom
checkpoints, and embedding the trainer in a Rust application.

[Supported configurations and troubleshooting](docs/COMPATIBILITY.md) · [Security](SECURITY.md)

## Python

The optional [Python extension](crates/operant-python/README.md) provides batch CPU inference and a CUDA trainer for four built-in environments. A single Python call can run millions of transitions while Rust owns the training loop and releases the GIL.

```python
import operant

with operant.PPO("Pendulum", agents=1024, total_timesteps=8_388_608) as trainer:
    stats = trainer.train(steps=8_388_608)
    trainer.save("pendulum.policy")
```

## Using as a dependency

Operant is not yet published for `v0.4.0`; depend on it directly from Git (Operant re-exports `cutile`, so one dependency is enough for custom GPU environments):

```toml
[dependencies]
operant = { git = "https://github.com/galenoshea/operant" }
operant-monitor = { git = "https://github.com/galenoshea/operant", features = ["cuda"] }
```

For headless training with `Session`, add `default-features = false` to the
`operant-monitor` dependency and keep `features = ["cuda"]`.

For CPU-only deployment / inference (`HostPolicy`, zero external dependencies):

```toml
[dependencies]
operant = { git = "https://github.com/galenoshea/operant", default-features = false }
```

> **Tip for downstream repos:** In `dev`/`test` profiles (`debug = true`), `cutile-compiler` defaults to `-O0` device debug kernels unless `CUDA_RUST_DEBUG=none` is set. Add `CUDA_RUST_DEBUG = { value = "none", force = false }` under `[env]` in your `.cargo/config.toml` (or run with `--release`) for full GPU speed in tests and debug builds.
The [custom environment example](crates/operant-envs/examples/quickstart.rs)
shows a complete path from validating a cuTile environment to training and
loading the resulting policy on the CPU.

## How it works

- **GPU environment and learner.** CartPole physics, action sampling, generalized
  advantage estimation (GAE), PPO, and Muon all run on the GPU in JIT-compiled
  cuTile kernels. [Environment](crates/operant/src/env/mod.rs) · [Kernels](crates/operant/src/kernels/mod.rs)
- **CUDA Graph execution.** Replay the training pipeline with preallocated
  buffers. Run strict on-policy training in one graph or overlap a
  double-buffered rollout with the learner on a second CUDA stream.
  Tensor Core paths support native `bf16` and `f32` storage with TF32 matrix
  multiplication. [Trainer](crates/operant/src/ppo/mod.rs)
- **Extensible and reproducible.** Implement `Env` for custom environments
  (`1..=128` observations, masked discrete actions, or bounded continuous actions with MLP)
  and pick `MinGru`, `Mlp`, or a custom `Policy` via `Ppo::with_policy`.
  Training takes an explicit seed, and exported weights load into `HostPolicy`
  for CPU inference. [Custom environments](docs/USAGE.md#4-writing--testing-a-custom-environment-env) · [Policies](docs/USAGE.md#5-choosing-or-writing-a-policy-policy)

## Benchmarks

Measure training progress with the [five-seed learning benchmark](docs/BENCHMARKS.md). It reports time to a validation target, missed targets and final CPU evaluation separately.

```sh
cargo bench --locked -p operant-envs --bench learning
```

Run the throughput benchmarks from the workspace root. The harness warms up
before timing CartPole, Lunar Lander, Pendulum, multi-discrete actions,
local and centralized critics, and stats readback. Pass a substring to select cases.

```sh
cargo bench -p operant-envs --bench throughput
cargo bench -p operant-envs --bench throughput -- cartpole
```

The historical comparison below was recorded on an NVIDIA RTX 3090 with
CartPole before exact time-limit bootstrapping was added. It uses PufferLib 5.0's recurrent MinGRU and Muon recipe,
with a rollout horizon of 32 and
16,384 rows per minibatch. Throughput is the median of three seeds in
environment steps per second (SPS). Solve times show the range across seeds
to reach a mean episode length of 195 steps, excluding JIT and graph setup.

| Agents | Precision | Execution | PufferLib 5.0 | Operant (time per iteration) | Speedup | Operant solve time |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 4,096 | `bf16` | On-policy | 24.3M SPS | 138.9M SPS (0.94 ms) | 5.72× | 0.013–0.023 s |
| 4,096 | `bf16` | Async | 37.2M SPS | 143.3M SPS (0.91 ms) | 3.85× | 0.017–0.045 s |
| 16,384 | `bf16` | On-policy | 58.0M SPS | **162.7M SPS** (3.22 ms) | 2.81× | 0.053–0.072 s |
| 16,384 | `bf16` | Async | 79.0M SPS | 159.3M SPS (3.29 ms) | 2.02× | 0.054–0.103 s |
| 4,096 | `fp32` | On-policy | 18.7M SPS | 106.5M SPS (1.23 ms) | 5.70× | 0.020–0.051 s |
| 4,096 | `fp32` | Async | 27.3M SPS | 103.0M SPS (1.27 ms) | 3.77× | 0.023–0.056 s |
| 16,384 | `fp32` | On-policy | 38.4M SPS | 117.6M SPS (4.46 ms) | 3.06× | 0.081–0.100 s |
| 16,384 | `fp32` | Async | 50.1M SPS | 115.2M SPS (4.55 ms) | 2.30× | 0.120–0.314 s |

## Development

The workspace contains three Rust SDK crates and an optional Python extension:
- [`crates/operant/`](crates/operant/) — core RL trainer, cuTile kernels, `Env`/`Policy` traits, `HostPolicy`, and raw `PpoStats`/`MetricSpec`/`SlotTag` contracts
- [`crates/operant-monitor/`](crates/operant-monitor/) — terminal & log observability: live interactive `ratatui` dashboard (optional `tui` feature), `ConsoleReporter`, live `JsonlWriter`, and `Session`
- [`crates/operant-envs/`](crates/operant-envs/) — GPU environments, CPU reference implementations, throughput benchmarks, and examples
- [`crates/operant-python/`](crates/operant-python/) — optional Python package for training and CPU deployment

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and verification on CPU and GPU. Release changes are in [CHANGELOG.md](CHANGELOG.md).

Run the workspace checks from the repository root.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets
cargo doc --workspace --no-deps
```

## License

Operant is dual-licensed under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.
