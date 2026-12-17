#!/usr/bin/env bash
# Builds the engine in this repository. Rust, Python packages and fetched sources stay inside it. 17 minutes on our box the first
# time. Safe to run again.
set -euo pipefail; source "$(dirname "$0")/settings.env"; mkdir -p "$LOGS" "$ROOT/tmp"
export RUSTUP_HOME=$ROOT/rust/rustup CARGO_HOME=$ROOT/rust/cargo TMPDIR=$ROOT/tmp CARGO_BUILD_JOBS=${JOBS:-4} BUILD_JOBS=2 MAX_JOBS=2 CUDA_HOME
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "CUDA 13.0 not found in $CUDA_HOME (set CUDA_HOME)"; exit 1; }
cd "$ENGINE"
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  U=https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init; curl -sSfL "$U" -o "$ROOT/tmp/rustup-init"
  [ "$(sha256sum "$ROOT/tmp/rustup-init" | cut -d' ' -f1)" = "$(curl -sSfL "$U.sha256" | cut -d' ' -f1)" ] || { echo "rustup checksum mismatch"; exit 1; }
  chmod +x "$ROOT/tmp/rustup-init"; "$ROOT/tmp/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain "${RUST:-1.100.1}"
fi
export PATH=$CARGO_HOME/bin:$CUDA_HOME/bin:$PATH
[ -x "$VENV/bin/python" ] || python3.12 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip setuptools wheel ninja
"$VENV/bin/pip" install -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
"$VENV/bin/pip" install -q tokenizers==0.23.3 huggingface_hub==2.7.0 numpy==2.5.5 pillow==13.0.0 Jinja2==3.1.6 sympy   # tokenizers 1.0 does not work
scripts/fetch-deps.sh
[ -f third_party/exllamav3/lib/libexllamav3_ext.so ] || PYTHON=$VENV/bin/python scripts/build-exllamav3.sh
export LIBTORCH=$("$VENV/bin/python" -c 'import os, torch; print(os.path.dirname(torch.__file__))')
cd engine-rs; cargo build --release --locked 2>&1 | tee "$LOGS/build.log" | grep -E "^error|Finished|Compiling spark" || true
[ -x target/release/spark-engine ] && grep -q Finished "$LOGS/build.log" && echo "BUILD OK" || { echo "BUILD FAILED, see $LOGS/build.log"; exit 1; }
