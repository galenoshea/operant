# Contributing to Operant

The workspace uses the stable Rust version in [rust-toolchain.toml](rust-toolchain.toml). Keep CPU inference free of runtime dependencies. Add a focused regression test for changes to CUDA execution, environment semantics, or checkpoint compatibility.

| Path | Requirements |
|---|---|
| CPU inference and checkpoint tooling | Rust only. Build Operant with `default-features = false`. |
| GPU training | Linux with an NVIDIA Ampere or newer GPU, a compatible driver, and CUDA Toolkit 13.5 or newer. The local GPU release checks run on an RTX 3090. |
| Monitoring | The terminal UI is optional. Build `operant-monitor` with `default-features = false` for headless use and enable `cuda` to train. |

Run the CPU checks from the workspace root.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
cargo test --locked --workspace --all-targets --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-default-features --no-deps
```

On a CUDA host, run the full verification suite.

```sh
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
OPERANT_REQUIRE_GPU=1 cargo test --locked --workspace --all-targets
cargo doc --locked --workspace --no-deps
cargo test --locked --workspace --doc
```

If CUDA is installed somewhere other than `/usr/local/cuda-13.5`, set
`CUDA_TOOLKIT_PATH` to the toolkit root. Check that `nvidia-smi` lists the
device and run GPU tests with `-- --nocapture` to see skipped tests and
compiler diagnostics. If downstream debug builds are slow, see the
[`CUDA_RUST_DEBUG` setting](README.md#using-as-a-dependency).

Keep GPU CI on an isolated, disposable runner without access to developer credentials
or other private systems. Review the exact default-branch revision before dispatching
the GPU workflow. The CPU workflow uses read-only repository access for forked pull requests.

For a hot-path change, report hardware, precision, execution mode, and
baseline and candidate runs. The [throughput benchmark](README.md#benchmarks)
reports warmed steps per second. Use a separate evaluation protocol to report
how quickly policies reach a target score.

## Release checks

1. Review the outgoing commit range, dependency lockfile, file list and [security policy](SECURITY.md). Run `cargo audit`, `gitleaks git --redact` and `git diff --check`.
2. Run the CPU and GPU gates above on the candidate commit. Verify Linux and Windows CI on the same revision. Record the GPU, driver, toolchain and hardware scope.
3. Build and install the CPU and CUDA [Python wheels](crates/operant-python/README.md) separately in a clean virtual environment. Run `python -I crates/operant-python/tests/test_bindings.py` for CPU and repeat with `OPERANT_REQUIRE_GPU=1` for CUDA.
4. From a separate project pinned to the candidate commit, build the Glider example, validate its environment, train and save. Load the checkpoint in a second CPU-only project with no CUDA configuration.
5. Review [compatibility](docs/COMPATIBILITY.md), the changelog, [benchmark protocol](docs/BENCHMARKS.md) and known limitations. Verify a release tag resolves to the tested commit and repeat the external consumer check against that tag. Publishing to package registries is a separate step.
