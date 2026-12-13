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
cargo train [agents] [total_timesteps] [seed] [--log-root PARENT | --log-dir DIR] [--save PATH] [--no-tui]
```

Examples:

```sh
# Custom agent count, step budget, and seed
cargo train 4096 15000000 73

# Keep this run alongside earlier runs and save to a custom checkpoint path
cargo train --log-root runs/cartpole --save checkpoints/run1.policy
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

How slots, roles, policies, and rewards fit together:

- **Slots are agents.** `EnvSpec::uniform_roles(SlotGrid::new(worlds, seats), names)` lays out `worlds * seats` slots role-major (role `r` owns `[r * worlds .. (r + 1) * worlds)`); `role_ranges` allows unequal counts. Without roles, `Ppo::with_policy` trains every slot with one shared policy (parameter sharing).
- **Roles bind to policies.** `.policy(role, spec)` trains an independent policy, `.policy([a, b], spec)` shares one across contiguous roles, `.policy_per_role(spec)` gives each role its own, and `.frozen(role, weights)` runs inference only (no learner/optimizer work). Every role must be bound exactly once.
- **Rewards are one scalar per slot.** Either `record_step` writes `io.rewards` directly (any per-agent reward), or the env declares `MetricSpec::reward` channels and the GPU **overwrites** `io.rewards` with the per-slot weighted sum after each step. Per-role weights come from `EnvSpec::role_reward_weights` and can be changed live with `ppo.set_role_reward_weights` (reuses the captured graph; synchronizes streams before uploading).
- **Limits:** all roles share an observation and action layout. Pad observations or use masks for role-specific discrete actions. The default critic uses each slot’s local observation. MLP can opt into centralized inputs as shown below. There is no per-slot validity mask: an inactive agent can be held on a no-op action, but its transitions still enter PPO updates.

Use `.best_by(|stats| ...)` to score `_best` checkpoints on any custom metric (e.g. speed or evaluation score instead of raw episode return), `.save_every(Some(n))` for exact periodic checkpointing independent of log cadence, `.stop_when(|stats| ...)` for early stopping, and `.train_ppo_with` for live reward-weight schedules (`ppo.set_reward_weights` / `ppo.set_role_reward_weights`) or in-place curriculum updates via `ppo.env_mut()`.

### Reproducible runs

Enable `Session::log_runs_under("runs/cartpole")` or pass `--log-root runs/cartpole`
to `cargo train` to create a fresh directory for each invocation. Use
`Session::log_dir(Some(path))` or `--log-dir path` to choose the exact directory.
A session fails if its named artifacts already exist there.

- `run.json` contains the schema version, run ID, resolved PPO configuration,
  environment ID and seed, role ranges, policy assignments, and initial reward weights.
- `metrics.jsonl` and `events.jsonl` share `run_id`, `iter`, and `total_steps`.
  Events include curriculum updates, saves, raw evaluation episodes, and completion.
- Each completed evaluation retains its exact policy or bundle under `snapshots/`.
  The evaluation event records the relative checkpoint path, policy labels, action mode,
  episode budget, and episode seeds. Use a fresh evaluator process with those settings to verify the result.

Supply a stable environment identifier and reconstruction parameters through
`RunMetadata`. Include the source revision and CUDA Toolkit version when known.
Only supply non-secret metadata. Changes to declared reward weights made by a
training sample hook are recorded automatically. Call `RunContext::record_curriculum`
inside that hook for simulator parameters the trainer cannot see. Snapshots support
inference, evaluation, and warm starts. They do not contain optimizer or simulator state.

### Independent evaluation and replay

Evaluate a CartPole checkpoint on fixed simulator seeds with CPU inference. Add
`--sample 17` to sample from the policy with a separate action seed, or omit it
for greedy actions. Record and watch a replay without starting CUDA.

```sh
cargo run --release -p operant-envs --no-default-features --example evaluate -- checkpoints/cartpole.policy 101 201 301 --replay /tmp/cartpole.tsv
cargo run --release -p operant-envs --no-default-features --example watch -- --replay /tmp/cartpole.tsv
```

Use `--switches LEFT RIGHT` with a two-policy Cooperative Switches bundle. The
labels assign policies to the left and right seats. The evaluator reports the
team return and win rate. Replay files include episode seeds, steps, observations,
actions, and rewards.

Use [`operant_monitor::evaluation`](../crates/operant-monitor/src/evaluation.rs)
for custom CPU or GPU evaluation backends. Implement an episode callback that
resets simulator and policy state on each seed, respects the step budget, and
optionally sends frames to the supplied recorder. Use separate seeds for training,
validation during checkpoint selection, and final reporting.

During training, `Session::evaluate_every` submits immutable policy snapshots on
the configured iteration cadence. With periodic checkpointing enabled, submission
happens at the first stats sample at or after the evaluation interval. The worker
keeps the newest pending snapshot if it falls behind and completes the final
evaluation before the session returns. Read the raw scores and the number skipped
in `SessionOutcome::evaluations` and `SessionOutcome::skipped_evaluations`.

Set `.keep_best(true)` with an evaluation worker to choose by mean evaluation
return. Use `.best_by_evaluation(EvaluationReport::win_rate)` to select by wins.
Earlier snapshots win ties, and scores must be finite to be eligible. Periodic and
final checkpoint files still contain the weights from their own save iterations.

### Centralized critic (MAPPO)

Use `EnvSpec::critic_observations(dims)` with `Mlp` to train a separate value network on information unavailable to the actor. During `reset` and `record_step`, write local actor input to `StepIo::obs` as usual and the centralized input to `StepIo::critic_obs`. The buffers use the same slot order. Supply 1–128 active critic features per slot and leave the padding zero, using `io.layout.critic_obs_stride()` for the row stride. A critic row can include shared world features, that slot’s local input, or a role indicator when rewards differ across agents.

The rollout and learner use the centralized value estimates. `HostPolicy` still chooses actions from local observations. Centralized MLP checkpoints use format `v6` and preserve the critic for warm starts. When you need only the deployed actor, you can clear `PolicyWeights::critic` before saving.

Run `cargo run --release -p operant-envs --example mappo` to compare local PPO and MAPPO on a two-agent cooperative task with the same training seed. Both actors see their own switch cue. The centralized critic also sees the teammate’s cue and the world’s payoff, which lets the example compare value prediction error against realized team rewards.

### Continuous actions

Run `cargo run --release -p operant-envs --example pendulum` for a complete GPU training and CPU evaluation example. A continuous environment declares `EnvSpec::continuous(slots, obs_dim, dims)` with 1–7 action dimensions. In `record_step`, read the first `dims` columns of each `StepIo::actions` row, with a power-of-two row stride from `io.layout.action_stride()`. Components are in `[-1, 1]`. Scale them to physical units in the environment.

`Session::train` uses the continuous MLP automatically based on the environment spec. PPO learns a diagonal Gaussian with bounded actions and stores its latent samples on the GPU. Continuous checkpoints use format `v6` and preserve the action dimensions. On CPU, `HostPolicy::act_continuous_into(obs, actions)` writes the deterministic action to your buffer. Existing discrete checkpoints continue to use `act_greedy`. Use `try_act_greedy` when loading a checkpoint whose action space is unknown. Custom GPU policies must explicitly opt into the Gaussian decoder layout with `Policy::supports_continuous_actions`.

### Multi-discrete actions

Run `cargo run --release -p operant-envs --example multi_discrete` to train an MLP that makes two independent categorical choices per slot. Define the branch sizes once with `ActionBranches::new(&[3, 2])?` and pass them to `EnvSpec::multi_discrete(slots, obs_dim, branches)`. The current decoder supports two to seven branches, with at least two choices per branch and a combined total of at most 15 logits. This action space uses categorical branches throughout.

`StepIo::actions` contains one zero-based index per branch, followed by zero padding to `io.layout.action_stride()`. If you enable `.masked()`, concatenate the masks for each branch in one `StepIo::mask` row and keep a legal choice in every branch. PPO uses the joint action probability for its clipping ratio. Multi-discrete checkpoints use format `v6`, including any centralized critic, and `HostPolicy::act_multi_discrete_into` fills a caller-provided buffer with one greedy choice per branch. For masked CPU inference, use `forward_into` to retrieve the packed logits and apply each branch's mask. The action histogram is available for scalar discrete actions. Custom actors must opt in with `Policy::supports_multi_discrete_actions`.

Custom `Session::train_ppo` factories may return a trainer with adjusted settings.
The returned trainer's resolved configuration controls its iteration budget,
evaluation step identifiers and run manifest.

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
    // Or: Mlp::with_hidden(64), MinGru::with_hidden(64), or `Ppo::builder` for multi-policy.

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
- `agents` must be a non-zero multiple of `16` and match the env's slot count.
- `minibatch_size` must be a non-zero multiple of `horizon`, and `mb_agents = minibatch_size / horizon` must be a multiple of `256` (`4 * 64`).
- Single policy: `agents` must be a multiple of both `mb_agents` and `32`. With `Ppo::builder`, each policy's slot slice must start and end on multiples of `16`, and each trainable policy's slot count must be a multiple of both `mb_agents` and `32` (frozen policies are exempt).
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

Multi-policy sessions save all named weights together in one checkpoint at the requested
path. Each periodic, best and final save replaces its destination atomically. Single-policy
checkpoints keep their existing format.

Load a member by name and export it for CPU deployment:

```rust
use std::path::Path;
use operant::policy::{HostPolicy, PolicySet};

let (mut members, _) =
    PolicySet::load_labeled(Path::new("checkpoints/pack.policy"), &["DRIVER"], &[])?;
let driver = members.remove(0);
driver.save(Path::new("checkpoints/driver.policy"))?;
let policy = HostPolicy::new(driver);
```

To migrate a legacy checkpoint, load all requested sibling policies with
`PolicySet::load_labeled`, then save the returned weights with the same labels to a
new path using `PolicySet::save_labeled`. The optional alias list maps requested names
to legacy names. A missing member in a set is an error. To reuse one policy for
multiple roles, load it explicitly with `PolicyWeights::load`.

---

## 4. Writing & Testing a Custom Environment (`Env`)

Any environment implementing [`operant::env::Env`](../crates/operant/src/env/mod.rs) plugs directly into `Ppo` and `Session` with zero changes to the learner or CUDA graph pipeline.

### Seeded environment checks

Use `EnvHarness::check_seeded(action_seed, steps, verify)` before training.
It checks initial actor and critic observations, then samples legal actions and
checks every slot's finite observations, zero padding, rewards, metrics, binary
termination flags and masks. Declared reward coefficients are compared with the
composed reward. On a timeout it checks the final successor observation. Errors
include the action seed, step, slot, role, field, column and offending value.
A fully masked branch uses action zero, matching GPU sampling.

Construct the simulator with an explicit seed before constructing the harness.
The action seed controls only the checker's actions. Choose a step count that
crosses episode boundaries. The `verify(step, actions, snapshot)` callback can
advance a CPU simulator with the same actions and compare outputs with explicit
absolute and relative tolerances, including the final successor and reset state.
For deterministic simulators, replay those actions through a second harness
constructed with the same simulator seed and compare its snapshots. The callback
returns an Operant `Result`; reference errors gain seed and step context.

Run the custom Glider example's CPU comparison across two episode boundaries
without training.

```sh
cargo run --release -p operant-envs --example quickstart -- --check-env
```

Diagnostic copies and synchronization run only through the harness.

### Contract & tensor layout

The trainer owns the per-step I/O buffers (`StepIo`, carrying its validated `EnvLayout`). Observations are padded to `obs_stride = obs_dim.next_power_of_two().max(16)` (`16`, `32`, `64`, or `128`), and action masks use padded row width `ROW = 16`:

| Field | Shape | Notes |
|---|---|---|
| `critic_obs` | Optional `[N, critic_obs_stride]` (`f32`) | Centralized critic inputs in the same slot order as `obs`, present when enabled in `EnvSpec`. |
| `obs` | `[N, obs_stride]` (`f32`) | Write columns `0..obs_dim`; columns `obs_dim..obs_stride` must stay `0.0`. |
| `actions` | `[N, action_stride]` (`f32`) | Read-only action sampled by the policy. For discrete actions, the first column is the index and the stride is 1. Multi-discrete rows contain one index per branch. Continuous components are in `[-1, 1]`. Unused columns are zero padding. |
| `rewards` | `[N, 1]` (`f32`) | Scalar step reward. Written directly by `record_step`, **or** computed automatically on GPU as `dot(metrics, weights)` when `EnvSpec` declares any `MetricSpec::reward` / `MetricSpec::reward_mean` channels. |
| `terminated` | `[N, 1]` (`f32`) | `1.0` on true terminal (resets recurrent state + cuts GAE + bootstraps `0.0`); `0.0` otherwise. |
| `truncated` | `[N, 1]` (`f32`) | `1.0` on time-limit / external cutoff (resets recurrent state and cuts GAE); `0.0` otherwise. |
| `mask` | `[N, 16]` (`f32`) | `1.0` = legal action, `0.0` = illegal (at least one legal action per row). Preset to all-ones; call `EnvSpec::masked()` if your env updates `mask` dynamically. |
| `metrics` | `Option<[N, M]>` (`f32`) | Allocated when `EnvSpec::metrics(...)` is non-empty (`M = len.next_power_of_two()`). Accumulated per episode on GPU; channels marked `MetricSpec::reward` / `reward_mean` can be re-weighted per role (`EnvSpec::role_reward_weights`) or live during training (`Ppo::set_reward_weights` / `set_role_reward_weights`) without recompiling or recapturing CUDA graphs. |

### Termination vs. Truncation Semantics

When a slot ends (`terminated == 1.0` or `truncated == 1.0`), `record_step` auto-resets in place and writes the **next** episode's initial observation into `io.obs`. Because `io.obs` no longer holds the pre-reset terminal state:
- **`terminated == 1.0`**: PPO resets recurrent hidden state, cuts the GAE trace, and bootstraps value with `0.0`.
- **`truncated == 1.0` (with `terminated == 0.0`)** cuts the GAE trace and resets recurrent state at the next action. Declare `EnvSpec::final_observations()` and write the actual successor before reset into `StepIo::final_obs`. If the environment declares a centralized critic, populate `StepIo::final_critic_obs` in the critic's layout instead. Keep padding zero. Continue writing the next episode's initial observation to `StepIo::obs` and `StepIo::critic_obs`. PPO values the final successor with the rollout weights and pre-reset recurrent history. Environments without the opt-in retain the pre-action approximation `V(s_t)`.

### CUDA Graph rules (important)

1. **`record_step` must only record GPU kernels on `scope`:** no host synchronization, no heap or GPU allocations, and no host-side branches on device values.
2. **Auto-reset in place:** when a slot finishes (`terminated == 1.0` or `truncated == 1.0`), reset its internal state and write the new episode's initial observation (and legal-action mask if masked) into `io` inside the same step kernel.
3. **Never drop temporary `GpuTensor`s inside `reset`:** `cuda-core` frees buffers asynchronously on a background thread (`cuMemFreeAsync`), which can race with the subsequent CUDA graph capture. Pre-allocate everything in `MyEnv::new` and copy initial state/observations with `operant::env::copy_tensor_2d`.

### Skeleton & `EnvHarness` parity testing

The [quickstart example](../crates/operant-envs/examples/quickstart.rs) validates a custom cuTile environment with `EnvHarness`, trains it with `Session::train`, and loads the resulting policy with `HostPolicy`. See [CartPole](../crates/operant-envs/src/cartpole.rs), [LunarLander](../crates/operant-envs/src/lunar_lander.rs), and the [environment tests](../crates/operant-envs/tests/general_envs_and_policies.rs) for additional implementations.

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
- **`Mlp`**: 2-layer feedforward SiLU MLP with configurable hidden width `32`, `64`, or `128` (`Mlp::with_hidden(64)`). Supports any `obs_dim` in `1..=128` independently of hidden width and `with_initial_weights(...)`. Writes scalar discrete checkpoints with a local critic as `v3`. Continuous, multi-discrete, and centralized-critic checkpoints use `v6`. Existing `v4` and `v5` checkpoints are still readable.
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
| `cargo test --test ppo_config` | Tiling, rollout, observation, and action-space validation |
| `cargo test --test continuous_ppo` | Seeded Gaussian sampling and CPU-reference loss gradients for scalar and padded vector actions |
| `cargo test --test multi_policy` | Independent multi-policy training, `Mlp` export/warm-start, and seeded independent per-policy RNG streams |
| `cargo test --test muon_step` | `reduce_all_grads` + `muon_step_all` (`f32` & `bf16` + shadow) vs host `f64` Newton-Schulz |
| `cargo test --test ppo_seq_grad` | Full forward + `ppo_seq` + fused backward, masked `ppo_seq_cat`, and exact GAE boundary math |
| `cargo test --test policy_parity` | Host `HostPolicy` + `cartpole_step` match GPU rollout buffers |
| `cargo test --test ppo_train` | End-to-end CartPole solve, checkpoint export, async overlap, and `CH = 64` tiling (`bf16` & `fp32`) |
| `cargo test --test general_envs_and_policies` | 5-action dynamically masked 20-obs env, `Mlp(32/64)`, `MinGru(64)`, `horizon = 16 / 64`, `update_epochs = 2` |
| `cargo test --test lunar_lander` | `EnvHarness` GPU↔CPU `LunarLander` physics parity, GPU PPO training, and 50-drop CPU `HostPolicy` landing eval |

GPU tests print a skip reason when a CUDA device is unavailable. Use
`cargo test --workspace --all-targets -- --nocapture` to see skip messages.
Set `OPERANT_REQUIRE_GPU=1` to turn missing CUDA hardware into a test failure.
CPU-only and GPU verification use separate GitHub Actions workflows. The GPU
workflow runs manually from the default branch on a trusted self-hosted runner
labeled `operant-cuda`.
