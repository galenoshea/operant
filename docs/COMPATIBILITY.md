# Supported configurations

| Capability | Supported path | Limits |
| --- | --- | --- |
| GPU training | Rust 1.100.1, Linux, CUDA Toolkit 13.5+, Ampere or newer | Local validation on RTX 3090. Other architectures need independent measurements. |
| CPU deployment | Rust with default features disabled | No CUDA toolkit or external core dependencies. CPU CI covers Linux and Windows. |
| Python | Optional CPython 3.10+ extension built with Maturin | CPU inference or Linux CUDA training. Local wheel tests use CPython 3.14 on Linux x86-64. |
| MinGRU | Recurrent scalar discrete actions, optional masks | 2–15 actions. Observation width fits hidden width. |
| MLP | Scalar discrete, multi-discrete or bounded continuous actions, optional centralized critic | 1–128 observations, at most 15 logits or 7 continuous components. |
| Multi-agent | Concurrent, shared and frozen policies, per-role rewards | Fixed active slots, common observation and action layout. A forced no-op still trains. |
| Training budgets | PPO with Muon, sync or async | Horizons of 16, 32 or 64. Minibatch agent count is a multiple of 256. |
| Checkpoints | Portable inference, evaluation and warm starts | No optimizer, simulator or RNG state for exact training resumption. |

## Compatibility policy

Pin a reviewed Git revision or release tag for reproducible builds. During 0.x, minor versions can change the API. Patch releases aim to preserve documented public APIs. Announce planned removals in the changelog and document replacements before removing an API where practical. Hidden kernels and debug hooks are internal.

Checkpoint format versions are independent of the crate version. Keep existing readers and regression fixtures when changing formats. See the [checkpoint migration guide](USAGE.md#running-a-saved-policy-on-cpu-hostpolicy-zero-cuda-deps) for single actors and policy bundles.

## Troubleshooting

- If compilation cannot locate CUDA, set `CUDA_TOOLKIT_PATH` to the toolkit root and check `bin/nvcc --version`. For CPU deployment disable default features on every Operant dependency.
- If training starts slowly, measure first-time kernel compilation separately. Enable the JIT cache and use a release build for performance tests.
- If a layout fails validation, check observation widths and role counts. Start with 256 agents per minibatch and a horizon of 32. Use `PpoConfig::validate` before device allocation.
- If a diagnostic becomes non-finite, note the reported training iteration, trainable policy index and metric. Check environment outputs with `EnvHarness`, reward magnitudes and learning rate. Detection occurs on statistics readback.
