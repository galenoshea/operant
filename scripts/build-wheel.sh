#!/usr/bin/env bash
# Build only committed source. Keep local files and developer paths out of release wheels.
set -euo pipefail
case "${1:-cpu}" in
    cpu) options=() ;;
    cuda) options=(--features cuda --compatibility linux) ;;
    *) echo "Usage: $0 [cpu|cuda]" >&2; exit 2 ;;
esac
cd "$(git rev-parse --show-toplevel)"
out="$PWD/dist/${1:-cpu}"
root=$(mktemp -d /tmp/operant-wheel.XXXXXXXX)
trap 'rm -rf -- "$root"' EXIT
git archive HEAD Cargo.toml Cargo.lock rust-toolchain.toml .cargo/config.toml LICENSE-APACHE LICENSE-MIT README.md crates | tar -xf - -C "$root"
mkdir -p "$out"
cd "$root"
export RUSTFLAGS="--remap-path-prefix=$HOME=/builder --remap-path-prefix=$root=/source"
maturin build -m crates/operant-python/Cargo.toml -i python3 --out wheels "${options[@]}"
python3 - wheels/*.whl <<'PY'
import os
import sys
from pathlib import Path
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as wheel:
    for name in wheel.namelist():
        package = name.startswith("operant/") and Path(name).suffix in {".so", ".py", ".pyd", ".pyi"}
        metadata = ".dist-info/" in name and name.startswith("operant_rl-")
        if not (package or metadata) or ".." in Path(name).parts:
            raise SystemExit(f"unexpected wheel entry {name}")
        if os.fsencode(Path.home()) in wheel.read(name):
            raise SystemExit(f"local home directory in {name}")
PY
mv wheels/*.whl "$out/"
