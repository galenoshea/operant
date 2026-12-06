<p align="center">
  <img src="docs/assets/operant-logo.png" width="176" height="161" alt="A cartoon pigeon pilots a rocket by pecking a bullseye">
</p>

<h1 align="center">Operant</h1>

<p align="center"><strong>GPU-resident reinforcement learning in Rust.</strong></p>

<p align="center">
  <a href="https://crates.io/crates/operant">crates.io</a> ·
  <a href="https://docs.rs/operant">docs.rs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/USAGE.md">Usage guide</a>
</p>

Operant runs GPU environment simulation, policy rollouts, and learning in
captured CUDA graphs. The trainer pairs PPO and Muon with pluggable policies
(`MinGru` and `Mlp`) and custom GPU environments. Its kernels are written in
Rust and compiled with the
[NVIDIA CUDA Rust stack](https://github.com/NVIDIA/cuda-rust).

`v0.4.0-alpha.2` is in active development. The project's longer-term scope
includes agentic training and high-throughput inference.

## Quickstart

Operant requires an NVIDIA Ampere GPU or newer (`sm_80+`) and CUDA Toolkit
13.5 or later. The repo pins stable Rust 1.100.1 and defaults
`CUDA_TOOLKIT_PATH` to `/usr/local/cuda-13.5`. Set that variable if your
toolkit is installed elsewhere. [Rust toolchain](rust-toolchain.toml) · [Cargo config](.cargo/config.toml)

Run both commands from the repository root.

```sh
cargo train
cargo run --release -p operant-envs --example watch
```

Or train the GPU-native **Lunar Lander** on CUDA and watch it in a Bevy 2D window (the Bevy viewer compiles without CUDA on macOS/Windows/Linux):

```sh
# Train on your CUDA machine (saves checkpoints/lunar_lander.policy)
cargo lander --features train -- --train-only

# Watch natively in Bevy (no CUDA needed — copy the .policy file to your laptop if training remotely)
cargo lander
```

`cargo train` opens a live terminal dashboard and saves a policy to
`checkpoints/cartpole.policy` when training ends. Training JIT-compiles the GPU
kernels at startup. Press `q` to stop training early and save the current policy.
The `watch` example loads that checkpoint and runs the policy on the CPU in a
50 Hz terminal viewer.

The [usage guide](docs/USAGE.md) covers training options, JSONL metrics, custom
checkpoints, and embedding the trainer in a Rust application.

## How it works

- **GPU environment and learner.** CartPole physics, action sampling, generalized
  advantage estimation (GAE), PPO, and Muon all run on the GPU in JIT-compiled
  cuTile kernels. [Environment](crates/operant/src/env.rs) · [Kernels](crates/operant/src/kernels.rs)
- **CUDA Graph execution.** Replay the training pipeline with preallocated
  buffers. Run strict on-policy training in one graph or overlap a
  double-buffered rollout with the learner on a second CUDA stream.
  Tensor Core paths support native `bf16` and `f32` storage with TF32 matrix
  multiplication. [Trainer](crates/operant/src/ppo.rs)
- **Extensible and reproducible.** Implement `Env` for custom environments
  (`1..=128` observations, `2..=15` discrete actions, dynamic action masking)
  and pick `MinGru`, `Mlp`, or a custom `Policy` via `Ppo::with_policy`.
  Training takes an explicit seed, and exported weights load into `HostPolicy`
  for CPU inference. [Custom environments](docs/USAGE.md#4-writing-a-custom-environment-env) · [Policies](docs/USAGE.md#5-choosing-or-writing-a-policy-policy)

## Benchmarks

Recorded on an NVIDIA RTX 3090 with CartPole. The comparison uses PufferLib
5.0's recurrent MinGRU and Muon recipe, with a rollout horizon of 32 and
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

The workspace is split into three crates:
- [`crates/operant/`](crates/operant/) — core RL trainer, cuTile kernels, `Env`/`Policy` traits, and `HostPolicy` (zero bundled games)
- [`crates/operant-envs/`](crates/operant-envs/) — reference GPU + CPU environments (`CartPole`, `LunarLander`) and terminal examples
- [`crates/operant-lander/`](crates/operant-lander/) — cross-platform Bevy 2D Lunar Lander viewer (zero CUDA required)

Run the workspace checks from the repository root.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets
cargo doc --workspace --no-deps
```

## License

Operant is available under either the MIT license or the Apache License 2.0,
at your option. [MIT](https://opensource.org/licenses/MIT) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
