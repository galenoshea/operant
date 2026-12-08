# Using Operant

Operant is a GPU-resident reinforcement learning library written in pure Rust on [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (`cuda-core`, `cuda-async`, `cutile`). Rollouts, environment physics, GAE, PPO loss/backward, and Muon updates all run on the GPU inside captured CUDA graphs.

---

## 1. Prerequisites

- **Rust:** Stable `1.100.1` (installed automatically via [rust-toolchain.toml](../rust-toolchain.toml)).
- **GPU:** NVIDIA Ampere (`sm_80+`, e.g. RTX 3090) or newer (Ada, Hopper, Blackwell).
- **CUDA Toolkit:** `13.5+`. [.cargo/config.toml](../.cargo/config.toml) defaults `CUDA_TOOLKIT_PATH` to `/usr/local/cuda-13.5`; override it in your environment if CUDA lives elsewhere:
  ```sh
  export CUDA_TOOLKIT_PATH=/path/to/cuda
  ```

First runs JIT-compile the cuTile kernels (~15–17 s once per config; cached on disk via `operant::enable_jit_cache()`) before entering steady-state CUDA graph replay.

---

## 2. Built-in CLI Commands

Run all commands from the workspace root.

### Live training dashboard (`ratatui`)

```sh
cargo train
```

`cargo train` is an alias in [.cargo/config.toml](../.cargo/config.toml) for `cargo run --release -p operant-envs --example train --`.

- Opens a terminal dashboard showing episode length, return, losses, entropy, KL, and steps/sec.
- Stops automatically once 5 consecutive samples average `>= 195.0` steps (or at the step budget).
- Saves the policy to `checkpoints/cartpole.policy` whenever training ends, including early stops.
- With `--log-dir`, a background worker writes JSONL and HTML snapshots. Training waits if the log queue fills, and the session drains it before returning.
- **Controls:** `q`, `Esc`, or `Ctrl-C` stops training (press again to close once finished).

Optional arguments:

```sh
cargo train [agents] [total_timesteps] [seed] [--log-dir DIR] [--save PATH] [--no-tui]
```

Examples:

```sh
# Custom agent count, step budget, and seed
cargo train 4096 15000000 73

# Write live metrics.jsonl and save to a custom checkpoint path
cargo train --log-dir runs/cartpole --save checkpoints/run1.policy
```

### Watch a trained policy in the terminal (`ratatui`)

```sh
cargo run --release -p operant-envs --no-default-features --example watch
```

- Loads `checkpoints/cartpole.policy` and runs it greedily at 50 Hz in the terminal using the exact CartPole dynamics the GPU trained on (`HostPolicy` + `cartpole_step`).
- Pass a custom checkpoint or RNG seed:
  ```sh
  cargo run --release -p operant-envs --no-default-features --example watch -- checkpoints/run1.policy --seed 42
  ```
- **Controls:** `q`, `Esc`, or `Ctrl-C` quits.

---

## 3. Training & Inference as a Rust Library

### Recommended entry point: `operant_monitor::Session`

Enable `operant-monitor` with `features = ["cuda"]` (the default build stays CUDA-free for CPU/laptop viewing) to bundle JIT caching, CUDA setup, TUI/console/JSONL sinks, adaptive sampling, and `PolicySet` checkpointing into one call.

Start with `Session::train` — it defaults to `Mlp::default()` (works for any `obs_dim` in `1..=128`) and passes an `EnvBuildContext { stream, num_envs, seed }` (see [`examples/quickstart.rs`](../crates/operant-envs/examples/quickstart.rs) and [`examples/train.rs`](../crates/operant-envs/examples/train.rs)):

```rust
use operant::prelude::*;
use operant_envs::CartPole;
use operant_monitor::Session;

fn main() -> Result<()> {
    let cfg = PpoConfig {
        agents: 2048,
        ent_coef: 0.003,
        total_timesteps: 2_883_584,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(256);

    let out = Session::new("Operant · PPO · CartPole")
        .log_dir(Some("runs/cartpole"))
        .checkpoint("checkpoints/cartpole.policy")
        .keep_best(true)
        // Optional: `.policy(MinGru::with_hidden(64))` and `.stop_when(|st| ...)`
        .train(cfg, |ctx| CartPole::new(&ctx.stream, ctx.num_envs, ctx.seed))?;

    println!("{}", out.summary_line);
    Ok(())
}
```

For multi-role, unequal-group, or frozen-opponent training, use `Session::train_ppo` with `Ppo::builder`:

```rust
Session::new("Multi-Role MARL")
    .checkpoint("checkpoints/pack.policy")
    .train_ppo(cfg, |ctx| {
        let env = MyPackEnv::new(&ctx.stream, ctx.num_envs, ctx.seed)?;
        Ppo::builder(&ctx.stream, cfg, env)
            .policy("LEADER", MinGru::with_hidden(64))
            .policy(["WING_A", "WING_B"], MinGru::with_hidden(64)) // shared policy
            .frozen("OLD_BOT", PolicyWeights::load(Path::new("checkpoints/old.policy"))?)
            .build()
    })?;
```

Use `.best_by(|stats| ...)` to score `_best` checkpoints on any custom metric (e.g. speed or evaluation score instead of raw episode return), `.save_every(Some(n))` for exact periodic checkpointing independent of log cadence, `.stop_when(|stats| ...)` for early stopping, and `.train_ppo_with` for live reward-weight schedules (`ppo.set_reward_weights` / `ppo.set_role_reward_weights`) or in-place curriculum updates via `ppo.env_mut()`.

### Custom orchestration: `operant::runner::run_ppo`

When you own your own CUDA stream, logging, or outer loop, drive `Ppo` directly with `run_ppo`:

```rust
use std::path::Path;
use operant::prelude::*;
use operant_envs::CartPole;

fn main() -> Result<()> {
    let _ = enable_jit_cache();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;

    let cfg = PpoConfig {
        agents: 4096,
        horizon: 32,
        total_timesteps: 15_000_000,
        precision: Precision::Bf16,
        execution: Execution::Sync,
        seed: 73,
        ..PpoConfig::default()
    }
    .with_minibatch_agents(512);

    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1)?;
    let mut ppo = Ppo::with_policy(&stream, cfg, env, MinGru::with_hidden(32))?;
    // Or: Mlp::with_hidden(64), MinGru::with_hidden(64), or multi-policy (`cfg.num_policies = 4`).

    run_ppo(
        &mut ppo,
        RunnerConfig::from(&cfg).with_cadence(SampleCadence::FixedIters(5)),
        || false,
        |_ppo, stats| {
            if stats.episodes.is_some_and(|ep| ep.mean_len >= 195.0) {
                return Ok(RunControl::Stop);
            }
            Ok(RunControl::Continue)
        },
    )?;

    // Export policy 0 (or `ppo.all_policy_weights()?` + `PolicySet::save_labeled` for multi-policy):
    let weights = ppo.policy_weights(0)?;
    weights.save(Path::new("checkpoints/cartpole.policy"))?;
    Ok(())
}
```

### Precision & execution modes (`PpoConfig`)

| Option | Behavior |
|---|---|
| `precision: Precision::Bf16` | `bf16` activations, rollout buffers, and rollout shadow weights with native `bf16` Tensor Core `mma`; `f32` master weights, Muon momentum, and loss/GAE math. |
| `precision: Precision::Fp32` | Full `f32` storage and accumulators with Ampere `tf32` Tensor Core `mma` (`ftof(NearestAway)`). |
| `execution: Execution::Sync` | Strict on-policy execution in a single captured CUDA graph (fastest default for single-policy runs). |
| `execution: Execution::Async` | Double-buffered rollout overlapped with the learner on a second CUDA stream via GPU `Event`s. |

### Tiling constraints (`PpoConfig::validate`)

`Ppo::new` / `Ppo::with_policy` (and `PpoConfig::validate_with(&env, &policy)`) checks exact tiling up front before allocating GPU memory:
- `horizon` must be `16`, `32`, or `64` (default `32`).
- `update_epochs` must be `>= 1` (default `1`).
- `num_policies` must divide `agents` evenly, with `agents_per_policy = agents / num_policies`.
- `minibatch_size` must be a non-zero multiple of `horizon`, and `mb_agents = minibatch_size / horizon` must be a multiple of `256` (`4 * 64`).
- `agents_per_policy` must be a non-zero multiple of both `mb_agents` and `32`.
- If `mb_agents > 4096`, `mb_agents` must be a power of two.

### Running a saved policy on CPU (`HostPolicy`, zero CUDA deps)

Depend on `operant` with `default-features = false` in CPU-only game or inference crates:

```rust
use std::path::Path;
use std::sync::Arc;
use operant::policy::{HostPolicy, PolicyWeights};
use operant_envs::cartpole_step;

let weights = Arc::new(PolicyWeights::load(Path::new("checkpoints/cartpole.policy"))?);
let mut policy = HostPolicy::from_shared(Arc::clone(&weights));
let mut obs = [0.01_f32, -0.01, 0.02, -0.02];
let mut reset_hidden = false;

for _ in 0..200 {
    // Allocation-free greedy action (uses `n_actions` stored in v3 checkpoints):
    let action = policy.act_greedy(&obs, reset_hidden);
    // Or inspect logits & value with zero allocations:
    // let mut logits = [0.0_f32; 2];
    // let value = policy.forward_into(&obs, &mut logits, reset_hidden);
    let (next_obs, terminated) = cartpole_step(obs, action);
    obs = next_obs;
    // Recurrent hidden state resets on both true terminals and time-limit truncations.
    reset_hidden = terminated;
}
```

For multi-policy checkpoints, use `PolicySet::save_labeled` and `PolicySet::load_labeled`.

---

## 4. Writing & Testing a Custom Environment (`Env`)

Any environment implementing [`operant::env::Env`](../crates/operant/src/env/mod.rs) plugs directly into `Ppo` and `Session` with zero changes to the learner or CUDA graph pipeline.

### Contract & tensor layout

The trainer owns the per-step I/O buffers (`StepIo`, carrying its validated `EnvLayout`). Observations are padded to `obs_stride = obs_dim.next_power_of_two().max(16)` (`16`, `32`, `64`, or `128`), and action masks use padded row width `ROW = 16`:

| Field | Shape | Notes |
|---|---|---|
| `obs` | `[N, obs_stride]` (`f32`) | Write columns `0..obs_dim`; columns `obs_dim..obs_stride` must stay `0.0`. |
| `actions` | `[N, 1]` (`f32`) | Read-only discrete action index (`0.0 .. (n_actions - 1) as f32`) sampled by the policy. |
| `rewards` | `[N, 1]` (`f32`) | Scalar step reward. Written directly by `record_step`, **or** computed automatically on GPU as `dot(metrics, weights)` when `EnvSpec` declares any `MetricSpec::reward` / `MetricSpec::reward_mean` channels. |
| `terminated` | `[N, 1]` (`f32`) | `1.0` on true terminal (resets recurrent state + cuts GAE + bootstraps `0.0`); `0.0` otherwise. |
| `truncated` | `[N, 1]` (`f32`) | `1.0` on time-limit / external cutoff (resets recurrent state + cuts GAE + bootstraps from pre-action `V(s_t)`); `0.0` otherwise. |
| `mask` | `[N, 16]` (`f32`) | `1.0` = legal action, `0.0` = illegal (at least one legal action per row). Preset to all-ones; call `EnvSpec::masked()` if your env updates `mask` dynamically. |
| `metrics` | `Option<[N, M]>` (`f32`) | Allocated when `EnvSpec::metrics(...)` is non-empty (`M = len.next_power_of_two()`). Accumulated per episode on GPU; channels marked `MetricSpec::reward` / `reward_mean` can be re-weighted per role (`EnvSpec::role_reward_weights`) or live during training (`Ppo::set_reward_weights` / `set_role_reward_weights`) without recompiling or recapturing CUDA graphs. |

### Termination vs. Truncation Semantics

When a slot ends (`terminated == 1.0` or `truncated == 1.0`), `record_step` auto-resets in place and writes the **next** episode's initial observation into `io.obs`. Because `io.obs` no longer holds the pre-reset terminal state:
- **`terminated == 1.0`**: PPO resets recurrent hidden state, cuts the GAE trace, and bootstraps value with `0.0`.
- **`truncated == 1.0` (with `terminated == 0.0`)**: PPO resets recurrent hidden state, cuts the GAE trace, and bootstraps from the pre-action value estimate `V(s_t)` (a zero-overhead one-step approximation to `V(s_{t+1}^{final})` that avoids contaminating targets with the reset state or running a second full-batch forward pass inside the CUDA graph).

### CUDA Graph rules (important)

1. **`record_step` must only record GPU kernels on `scope`:** no host synchronization, no heap or GPU allocations, and no host-side branches on device values.
2. **Auto-reset in place:** when a slot finishes (`terminated == 1.0` or `truncated == 1.0`), reset its internal state and write the new episode's initial observation (and legal-action mask if masked) into `io` inside the same step kernel.
3. **Never drop temporary `GpuTensor`s inside `reset`:** `cuda-core` frees buffers asynchronously on a background thread (`cuMemFreeAsync`), which can race with the subsequent CUDA graph capture. Pre-allocate everything in `MyEnv::new` and copy initial state/observations with `operant::env::copy_tensor_2d`.

### Skeleton & `EnvHarness` parity testing

See [`examples/quickstart.rs`](../crates/operant-envs/examples/quickstart.rs) (complete 1D custom cuTile env from `EnvHarness` → `Session::train_env` → `HostPolicy`), [`CartPole`](../crates/operant-envs/src/cartpole.rs), [`LunarLander`](../crates/operant-envs/src/lunar_lander.rs), and [`general_envs_and_policies.rs`](../crates/operant-envs/tests/general_envs_and_policies.rs) for full working references.

```rust
use std::sync::Arc;
use operant::env::{DeviceError, Env, EnvSpec, Scope, SlotGrid, StepIo, copy_tensor_2d};
use operant::{CudaStream, GpuTensor, Result};

pub struct MyEnv {
    n: usize,
    state: GpuTensor<f32>,
    init_state: GpuTensor<f32>,
    init_obs: GpuTensor<f32>,
}

impl Env for MyEnv {
    fn spec(&self) -> EnvSpec {
        EnvSpec::new(self.n, 20, 5)
            .masked()
            .actions(["A0", "A1", "A2", "A3", "A4"])
        // For multi-agent roles, add `.uniform_roles(SlotGrid::new(worlds, roles), ["R0", "R1"])`
        // or `.role_ranges([("LEADER", 256), ("FOLLOWER", 768)])`.
    }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        copy_tensor_2d(stream, &mut self.state, &self.init_state)?;
        copy_tensor_2d(stream, io.obs, &self.init_obs)
    }

    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        // Record your `#[cutile::entry]` step kernel(s) onto `scope` using `operant::kernels::generics`.
        let _ = (scope, io);
        Ok(())
    }
}
```

Use [`operant::env::EnvHarness`](../crates/operant/src/env/harness.rs) to test reset behavior, observation padding, masks, custom metrics, and GPU↔CPU physics parity without writing manual `StepIo` or `CudaGraph` scaffolding (see [`tests/lunar_lander.rs`](../crates/operant-envs/tests/lunar_lander.rs)):

```rust
use operant::env::EnvHarness;
use operant::CudaContext;
use operant_envs::LunarLander;

let ctx = CudaContext::new(0)?;
let stream = ctx.new_stream()?;
let env = LunarLander::new(&stream, 32, 1234)?;
let mut harness = EnvHarness::new(stream, env)?;

let snap = harness.step(&vec![0.0; 32])?;
assert!(snap.obs_padding(0).iter().all(|&v| v == 0.0));
assert!(snap.rewards[0].is_finite());
```

---

## 5. Choosing or Writing a Policy (`Policy`)

`Ppo` is generic over any policy implementing [`operant::policy::Policy`](../crates/operant/src/policy/mod.rs) (static dispatch, zero dynamic overhead on hot paths):

- **`MinGru`** (default in `Ppo::new`): 2-layer recurrent MinGRU with configurable hidden width `32`, `64`, or `128` (`MinGru::with_hidden(64)`). Supports `with_initial_weights(...)` warm-starting and `v3` export.
- **`Mlp`**: 2-layer feedforward SiLU MLP with configurable hidden width `32`, `64`, or `128` (`Mlp::with_hidden(64)`). Supports any `obs_dim` in `1..=128` independently of hidden width, `with_initial_weights(...)`, and `v3` export.
- **Custom models:** Implement `Policy` and `PolicyState<A>` (recording `record_infer`, `record_forward`, `record_backward_and_step`, and `record_sync_rollout_weights` into `Ppo`'s CUDA graphs), then pass it to `Ppo::with_policy(&stream, cfg, env, MyPolicy)` or `Session::train`.

---

## 6. Testing & Verification

Run the full verification suite from the workspace root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
```

Individual test targets:

| Command | What it verifies |
|---|---|
| `cargo test --test ppo_config` | Tiling, `horizon`, `update_epochs`, `obs_dim`, and `2..=15` action-space validation |
| `cargo test --test multi_policy` | Independent multi-policy training, `Mlp` export/warm-start, and seeded independent per-policy RNG streams |
| `cargo test --test muon_step` | `reduce_all_grads` + `muon_step_all` (`f32` & `bf16` + shadow) vs host `f64` Newton-Schulz |
| `cargo test --test ppo_seq_grad` | Full forward + `ppo_seq` + fused backward, masked `ppo_seq_cat`, and exact GAE boundary math |
| `cargo test --test policy_parity` | Host `HostPolicy` + `cartpole_step` match GPU rollout buffers |
| `cargo test --test ppo_train` | End-to-end CartPole solve, checkpoint export, async overlap, and `CH = 64` tiling (`bf16` & `fp32`) |
| `cargo test --test general_envs_and_policies` | 5-action dynamically masked 20-obs env, `Mlp(32/64)`, `MinGru(64)`, `horizon = 16 / 64`, `update_epochs = 2` |
| `cargo test --test lunar_lander` | `EnvHarness` GPU↔CPU `LunarLander` physics parity, GPU PPO training, and 50-drop CPU `HostPolicy` landing eval |
