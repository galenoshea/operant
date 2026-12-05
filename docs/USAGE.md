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

First runs JIT-compile the cuTile kernels (~15–17 s once per process/config) before entering steady-state CUDA graph replay.

---

## 2. Built-in CLI Commands

Run all commands from the workspace root.

### Live training dashboard (`ratatui`)

```sh
cargo train
```

`cargo train` is an alias in [.cargo/config.toml](../.cargo/config.toml) for `cargo run --release -p operant-envs --example train --`.

- Opens a terminal dashboard showing episode length, losses, entropy, KL, and steps/sec.
- Stops automatically once 5 consecutive samples average `>= 195.0` steps (or at the step budget).
- Saves the policy to `checkpoints/cartpole.policy` whenever training ends, including early stops.
- **Controls:** `q`, `Esc`, or `Ctrl-C` stops training (press again to close once finished).

Optional arguments:

```sh
cargo train [agents] [total_timesteps] [seed] [--log PATH] [--save PATH]
```

Examples:

```sh
# Custom agent count, step budget, and seed
cargo train 4096 15000000 73

# Stream JSON Lines metrics to disk and save to a custom checkpoint path
cargo train --log runs/cartpole/metrics.jsonl --save checkpoints/run1.policy
```

The JSONL log starts with a run-metadata header line followed by one JSON record per UI sample (`iter`, `steps`, `sps`, `mean_ep_len`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`).

### Watch a trained policy in the terminal (`ratatui`)

```sh
cargo run --release -p operant-envs --example watch
```

- Loads `checkpoints/cartpole.policy` and runs it greedily at 50 Hz in the terminal using the exact CartPole dynamics the GPU trained on (`HostPolicy` + `cartpole_step`).
- Pass a custom checkpoint or RNG seed:
  ```sh
  cargo run --release -p operant-envs --example watch -- checkpoints/run1.policy --seed 42
  ```
- **Controls:** `q`, `Esc`, or `Ctrl-C` quits.

### Lunar Lander Bevy 2D viewer & trainer (`operant-lander`)

```sh
# Train on a CUDA GPU machine (saves checkpoints/lunar_lander.policy in ~0.4s after JIT):
cargo lander --features train -- --train-only

# Watch natively in a Bevy 2D window (zero CUDA required — runs on macOS, Windows, or Linux):
cargo lander
```

`cargo lander` is an alias in [.cargo/config.toml](../.cargo/config.toml) for `cargo run --profile viewer -p operant-lander`.

- By default `operant-lander` builds with `operant` (`default-features = false`, pure CPU `HostPolicy` + `lunar_lander_step`), so you can train on a headless Linux GPU server, copy `checkpoints/lunar_lander.policy` to your Mac/PC, and run `cargo lander` natively at 60–120 FPS with no CUDA installed locally.
- Pass `--features train -- --train` on a desktop CUDA machine to train and immediately open the window, `-- --checkpoint PATH` for a custom file, or `-- --manual` to fly manually.
- **Controls:** `Space` pause, `R` new drop, `M` toggle Autopilot/Manual (`WASD`/Arrow keys), `1`/`2`/`3` speed (`0.5×`/`1×`/`2×`), `Q`/`Esc` quit.

---

## 3. Using `operant` as a Rust Library

Add `operant` as a path (or workspace) dependency, then drive `Ppo` directly:

```rust
use std::path::Path;
use operant::policy::{MinGru, Mlp};
use operant::ppo::{Execution, Ppo, PpoConfig, Precision};
use operant::{CudaContext, Result, map_cuda_err};
use operant_envs::CartPole;

fn main() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(map_cuda_err)?;
    let stream = ctx.new_stream().map_err(map_cuda_err)?;

    let cfg = PpoConfig {
        agents: 4096,
        minibatch_size: 16384, // 512 agents * 32-step horizon
        horizon: 32,           // 16, 32, or 64
        update_epochs: 1,      // >= 1
        total_timesteps: 15_000_000,
        precision: Precision::Bf16, // or Precision::Fp32 (f32 storage + Ampere tf32 Tensor Core mma)
        execution: Execution::Sync, // or Execution::Async (double-buffered 2-stream overlap)
        seed: 73,
        ..PpoConfig::default()
    };

    let env = CartPole::new(&stream, cfg.agents, cfg.seed + 1)?;
    // Default 2-layer MinGRU(32):
    let mut ppo = Ppo::new(&stream, cfg, env)?;
    // Or supply a custom model / width:
    // let mut ppo = Ppo::with_policy(&stream, cfg, env, Mlp::with_hidden(64))?;
    // let mut ppo = Ppo::with_policy(&stream, cfg, env, MinGru::with_hidden(64))?;

    for _ in 0..80 {
        // Blocking single iteration (or use `enqueue_iterate()` in a batch + `synchronize()`):
        ppo.iterate()?;
        let stats = ppo.read_stats()?;
        if stats.episodes.is_some_and(|ep| ep.mean_len >= 195.0) {
            break;
        }
    }

    // Export weights from GPU to host and save checkpoint (supported for MinGru(32, obs_dim <= 16))
    let weights = ppo.policy_weights()?;
    weights.save(Path::new("checkpoints/cartpole.policy")).unwrap();
    Ok(())
}
```

### Precision & execution modes (`PpoConfig`)

| Option | Behavior |
|---|---|
| `precision: Precision::Bf16` | `bf16` activations, rollout buffers, and rollout shadow weights with native `bf16` Tensor Core `mma`; `f32` master weights, Muon momentum, and loss/GAE math. |
| `precision: Precision::Fp32` | Full `f32` storage and accumulators with Ampere `tf32` Tensor Core `mma` (`ftof(NearestAway)`). |
| `execution: Execution::Sync` | Strict on-policy execution in a single captured CUDA graph (fastest default on RTX 3090). |
| `execution: Execution::Async` | Double-buffered rollout overlapped with the learner on a second CUDA stream via GPU `Event`s. |

### Tiling constraints (`PpoConfig::validate`)

`Ppo::new` / `Ppo::with_policy` checks exact kernel tiling up front before allocating GPU memory:
- `horizon` must be `16`, `32`, or `64` (default `32`).
- `update_epochs` must be `>= 1` (default `1`).
- `minibatch_size` must be a non-zero multiple of `horizon`, and `mb_agents = minibatch_size / horizon` must be a multiple of `256` (`4 * 64`).
- `agents` must be a non-zero multiple of both `mb_agents` and `32`.
- If `mb_agents > 4096`, `mb_agents` must be a power of two.

### Running a saved policy on CPU (`HostPolicy`)

```rust
use std::path::Path;
use operant::policy::{HostPolicy, PolicyWeights};
use operant_envs::cartpole_step;

let weights = PolicyWeights::load(Path::new("checkpoints/cartpole.policy"))?;
let mut policy = HostPolicy::new(weights);
let mut obs = [0.01_f32, -0.01, 0.02, -0.02];
let mut reset_hidden = false;

for _ in 0..200 {
    let out = policy.forward(obs, reset_hidden);
    let action = u32::from(out.logits[1] > out.logits[0]);
    let (next_obs, terminated) = cartpole_step(obs, action);
    obs = next_obs;
    reset_hidden = terminated; // recurrent state resets on true terminals, not time-limit truncations
}
```

---

## 4. Writing a Custom Environment (`Env`)

Any environment that implements [`operant::env::Env`](../crates/operant/src/env.rs) plugs directly into `Ppo` with zero changes to the learner or CUDA graph pipeline.

### Contract & tensor layout

The trainer owns the per-step I/O buffers (`StepIo`). Observations are padded to `obs_stride = obs_dim.next_power_of_two().max(16)` (`16`, `32`, `64`, or `128`), and action masks use padded row width `ROW = 16`:

| Field | Shape | Notes |
|---|---|---|
| `obs` | `[N, obs_stride]` (`f32`) | Write columns `0..obs_dim`; columns `obs_dim..obs_stride` must stay `0.0`. |
| `actions` | `[N, 1]` (`f32`) | Read-only discrete action index (`0.0 .. (n_actions - 1) as f32`) sampled by the policy. |
| `rewards` | `[N, 1]` (`f32`) | Reward for the step just taken. |
| `terminated` | `[N, 1]` (`f32`) | `1.0` on true terminal (resets recurrent state + episode); `0.0` otherwise. |
| `truncated` | `[N, 1]` (`f32`) | `1.0` on time-limit cutoff (resets episode; preserves bootstrap); `0.0` otherwise. |
| `mask` | `[N, 16]` (`f32`) | `1.0` = legal action, `0.0` = illegal (at least one legal action per row). Preset to all-ones; override `uses_action_mask() -> true` if your env updates `mask` dynamically so the learner also honors masks. |

Validated environment limits in `Ppo::with_policy`:
- `obs_dim`: `1..=128` (`MinGru` additionally requires `obs_stride <= hidden`; `Mlp` supports any `obs_dim` independently of `hidden`)
- `n_actions`: `2..=15` (unmasked binary envs with `MinGru(32)` and `obs_dim <= 16` automatically take the fused single-kernel rollout fast path)
- `num_envs`: must equal `cfg.agents`

### CUDA Graph rules (important)

1. **`record_step` must only record GPU kernels on `scope`:** no host synchronization, no heap or GPU allocations, and no host-side branches on device values.
2. **Auto-reset in place:** when a slot finishes (`terminated == 1.0` or `truncated == 1.0`), reset its internal state and write the new episode's initial observation (and legal-action mask if masked) into `io` inside the same step kernel.
3. **Never drop temporary `GpuTensor`s inside `reset`:** `cuda-core` frees buffers asynchronously on a background thread (`cuMemFreeAsync`), which can race with the subsequent CUDA graph capture. Pre-allocate everything in `MyEnv::new` and write into `io` in `reset`.

### Skeleton

See [`CartPole`](../crates/operant-envs/src/cartpole.rs), [`LunarLander`](../crates/operant-envs/src/lunar_lander.rs), and [`general_envs_and_policies.rs`](../crates/operant-envs/tests/general_envs_and_policies.rs) (5-action, 20-obs dynamically masked environment) for full working references. At a high level:

```rust
use std::sync::Arc;
use cuda_async::cuda_graph::Scope;
use cuda_async::error::DeviceError;
use operant::env::{Env, StepIo};
use operant::{CudaStream, GpuTensor, Result};

pub struct MyEnv {
    n: usize,
    state: GpuTensor<f32>,
    init_obs: GpuTensor<f32>,
}

impl Env for MyEnv {
    fn obs_dim(&self) -> usize { 20 }
    fn n_actions(&self) -> usize { 5 }
    fn num_envs(&self) -> usize { self.n }
    fn uses_action_mask(&self) -> bool { true }

    fn reset(&mut self, stream: &Arc<CudaStream>, io: &mut StepIo<'_>) -> Result<()> {
        // Initialize `io.obs` (and `io.mask` if masked) on `stream` without allocating or dropping tensors.
        let _ = (stream, io);
        Ok(())
    }

    fn record_step(
        &mut self,
        scope: &Scope,
        io: &mut StepIo<'_>,
    ) -> core::result::Result<(), DeviceError> {
        // Record your `#[cutile::entry]` step kernel(s) onto `scope`.
        let _ = (scope, io);
        Ok(())
    }
}
```

---

## 5. Choosing or Writing a Policy (`Policy`)

`Ppo` is generic over any policy implementing [`operant::policy::Policy`](../crates/operant/src/policy.rs) (static dispatch, zero dynamic overhead on hot paths):

- **`MinGru`** (default in `Ppo::new`): 2-layer recurrent MinGRU with configurable hidden width `32`, `64`, or `128` (`MinGru::with_hidden(64)`). Trains with fused Muon updates.
- **`Mlp`**: 2-layer feedforward SiLU MLP with configurable hidden width `32`, `64`, or `128` (`Mlp::with_hidden(64)`). Supports any `obs_dim` in `1..=128` independently of hidden width, trained with Muon (handles both wide and tall weight matrices).
- **Custom models:** Implement `Policy` and `PolicyState<A>` (recording `record_infer`, `record_forward`, `record_backward_and_step`, and `record_sync_rollout_weights` into `Ppo`'s CUDA graphs), then pass it to `Ppo::with_policy(&stream, cfg, env, MyPolicy)`.

---

## 6. Testing & Verification

Run the full verification suite from the workspace root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets
cargo doc --workspace --no-deps --open
```

Individual test targets:

| Command | What it verifies |
|---|---|
| `cargo test --test ppo_config` | Tiling, `horizon`, `update_epochs`, `obs_dim`, and `2..=15` action-space validation |
| `cargo test --test muon_step` | `reduce_all_grads` + `muon_step_all` (`f32` & `bf16` + shadow) vs host `f64` Newton-Schulz |
| `cargo test --test ppo_seq_grad` | Full forward + `ppo_seq` + fused backward and masked `ppo_seq_cat` (`f32` & `bf16`) vs host `f64` finite differences |
| `cargo test --test policy_parity` | Host `HostPolicy` + `cartpole_step` match GPU rollout buffers |
| `cargo test --test ppo_train` | End-to-end CartPole solve, checkpoint export, async overlap, and `CH = 64` tiling (`bf16` & `fp32`) |
| `cargo test --test general_envs_and_policies` | 5-action dynamically masked 20-obs env, `Mlp(32/64)`, `MinGru(64)`, `horizon = 16 / 64`, `update_epochs = 2` |
| `cargo test --test lunar_lander` | GPU↔CPU `LunarLander` physics parity, GPU PPO training, and 50-drop CPU `HostPolicy` landing eval |
