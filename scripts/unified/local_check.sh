#!/bin/bash
# Exercise joint learning with disposable test inputs and an independent actor.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../..")
out=$root/outputs/servo-unified-architecture-20261226
stage=${1:-warmup}
[[ $stage == warmup || $stage == player || $stage == player-final ]]
binary=$out/$stage/belief-search
test -x "$binary"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-unified-joint.XXXXXXXX")
cleanup() {
    cd "$out"
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified cleanup $scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch CARGO_TARGET_DIR=$scratch/target PYTHONDONTWRITEBYTECODE=1
export CONTROL=$root/replays/numpy/base-models/belief-search-unified-2026-12-25
export LIBPOLICY=$out/policy/libpolicy.so LD_LIBRARY_PATH=$CONTROL/bin
export PYTHONPATH="$root/servo/.local/attack-all-local/torch_cpu:$here"
export RUST_MIN_STACK=12582912 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s 65536
cd "$scratch"
ln -s "$binary" rl
python3 -B "$root/../rustmage/scripts/resource_guard.py" --report "$out/joint-$stage-guard-${scratch##*.}.json" -- \
    env TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" PYTHONPATH="$PYTHONPATH" \
    CONTROL="$CONTROL" LIBPOLICY="$LIBPOLICY" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
    RUST_MIN_STACK=12582912 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$root/servo/.venv/bin/python" -Bu \
    "$here/local_check.py" "$stage" "$out/joint-$stage.json"
