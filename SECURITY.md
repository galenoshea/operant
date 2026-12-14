# Security

Report suspected vulnerabilities privately to the maintainer listed in [Cargo.toml](Cargo.toml). Include the affected revision, platform, impact, and a minimal reproduction using synthetic data. Omit credentials, private model weights and proprietary environments. Wait for a coordinated fix before disclosing details in public issues.

The current development branch receives security fixes. Older prereleases have no separate maintenance branch.

## Trust boundaries

- Custom Rust environments and CUDA kernels run native code. Build and run trusted sources only. Keep the JIT cache private to the user running training.
- Treat model weights, run manifests, logs, and replays as potentially sensitive. Keep metadata free of secrets. Inspect artifacts before sharing them.
- Only run GPU workflows on isolated hardware with reviewed code. Never register a personal development machine as a public repository runner.
- Build wheels from a reviewed revision. Scan the staged diff and outgoing commits with Gitleaks, run `cargo audit` against the locked dependencies, and inspect wheel contents before distribution.
