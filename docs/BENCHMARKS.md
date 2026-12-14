# Measuring Operant

Run from a clean checkout on an otherwise idle GPU. Record the commit, CPU, GPU, driver, CUDA Toolkit, Rust toolchain and cache state with the results. Use the same settings for every comparison.

## Learning across independent seeds

```sh
cargo bench --locked -p operant-envs --bench learning > learning.jsonl
```

Add `-- cartpole`, `-- pendulum`, `-- switches-local` or `-- switches-central` to select one task. Every task uses synchronous BF16 training for five seeds (73, 173, 273, 373 and 473). Time to target is the first passing measurement at eight-iteration intervals. Training continues to the full budget, including after a success.

| Task | Target | Budget in agent transitions | Final evaluation |
| --- | --- | ---: | --- |
| CartPole | Mean length ≥ 195 | 14,680,064 | 16 new starts, 200-step limit |
| Pendulum | Mean return ≥ −25 | 8,388,608 | 16 new starts using Operant's reward scale |
| Cooperative Switches, each critic | Both agents correct in every world | 1,310,720 | All eight fixed cue and payoff combinations |

CartPole and Pendulum validate greedy CPU snapshots on seeds 10000–10015. Final scores use 20000–20015, with no selection on these results. Switches exhaustively tests the same finite game each time. Two agent transitions correspond to one world step for that game.

Each JSON line contains one run. The array `curve` records agent transitions, validation score, accumulated training seconds and elapsed wall seconds. `first` is null for a missed target. Include misses in the success denominator and report the median time among successful runs alongside the success rate. Report the distribution of all five final scores, even for missed targets.

- `setup_secs` includes environment construction, kernel compilation or cache loading and CUDA graph capture after device initialization. It excludes the Cargo build, process startup and CUDA context creation. Later seeds can reuse cached kernels.
- `train_secs` includes training submissions and synchronization at sampling boundaries.
- `validation_secs` includes snapshot readback and CPU scoring. Wall time at the first success includes setup and validation. The separate final evaluation follows training.

## Throughput

```sh
cargo bench --locked -p operant-envs --bench throughput
```

The throughput harness warms up for 16 iterations, then times 500 iterations. Its steady-state results exclude compilation and graph capture. Compare matched hardware, precision, execution mode, statistics cadence and environment rules. Alternate which revision runs first. Multiple repetitions at one seed characterize timing variation. Use the learning benchmark to measure variation from training seeds.

The older PufferLib comparison in the [README](../README.md#benchmarks) predates exact timeout handling. A new cross-library comparison requires matched task dynamics, truncation, scoring, seeds, budgets and tuning. The commands here measure Operant alone.
