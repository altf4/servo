#!/usr/bin/env bash
# Guard and clean disposable C integration. Receipts contain no reusable checkpoint or training data.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
base=$root/outputs/servo-unified-architecture-20261226
study=$root/outputs/servo-unified-rl-100k-20261227
out=$(realpath -m "$1")
mkdir "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-rl-shards.XXXXXXXX")
cleanup() {
    cd "$out"
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified cleanup $scratch" | tee cleanup.log
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch CARGO_TARGET_DIR=$scratch/target PYTHONDONTWRITEBYTECODE=1
export CONTROL=$root/replays/numpy/base-models/belief-search-unified-2026-12-25
export LIBPOLICY=$base/policy/libpolicy.so LD_LIBRARY_PATH=$CONTROL/bin
export PYTHONPATH="$root/servo/.local/attack-all-local/torch_cpu:$here/.."
export RUST_MIN_STACK=12582912 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s 65536
cd "$scratch"
attempt=1
while true; do
    if python3 -B "$root/../rustmage/scripts/resource_guard.py" --report "$out/guard-$attempt.json" -- \
        env TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" PYTHONPATH="$PYTHONPATH" \
        CONTROL="$CONTROL" LIBPOLICY="$LIBPOLICY" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
        RUST_MIN_STACK=12582912 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$root/servo/.venv/bin/python" -Bu "$here/shards_test.py" "$base/player-final/belief-search" \
        "$study/seed" "$out" 2>&1 | tee -a "$out/test.log"; then
        test -s "$out/checks.json"
        break
    fi
    if [[ ! -t 0 ]]; then exit 1; fi
    echo "Test interrupted. Type retry within 180 s to reuse the sealed disposable inputs."
    read -r -t 180 action || exit 1
    [[ $action == retry ]] || exit 1
    attempt=$((attempt+1))
done
