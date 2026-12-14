# Changelog

## 0.4.0

- Added optional Python bindings for native CUDA PPO and batched CPU inference.
- Added checked observation inputs, non-finite training diagnostics and a learning-rate floor after the schedule ends.
- Added fixed-budget, five-seed learning benchmarks for CartPole, Pendulum and Cooperative Switches.

- Added bounded continuous actions, multi-discrete actions, and optional centralized critics for MLP PPO.
- Added input validation for PPO learning settings. Zero learning rate remains supported.
- Multi-policy sessions save named weights together in one atomically replaced checkpoint. Single-policy files retain their existing format, and complete legacy sibling sets can still be loaded. See the [checkpoint migration example](docs/USAGE.md#running-a-saved-policy-on-cpu-hostpolicy-zero-cuda-deps).
- Added exact time-limit bootstrapping for environments that provide pre-reset successor observations. CartPole, Lunar Lander, and Pendulum provide them. Custom environments can opt in through [the step contract](docs/USAGE.md#contract--tensor-layout).
- Built-in MLP and MinGRU policies now compute timeout values during rollout inference, including at the rollout boundary. Custom policies keep the separate inference path.
- Added CPU verification and an on-demand GPU workflow. Set `OPERANT_REQUIRE_GPU=1` to fail GPU tests when CUDA hardware is unavailable.
- Added independent snapshot evaluation, asynchronous best-checkpoint selection, and CPU CartPole replay.
- Added seeded environment checks with per-slot diagnostics and CPU reference callbacks.
- Fixed session budgets and evaluation step records for factories that adjust PPO settings.
- Added reproducible run directories with versioned manifests, curriculum events, raw evaluation results, and retained evaluation snapshots.
