#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ( $# == 3 && ( $1 == warmup || $1 == player ) ) || ( $# == 4 && $1 == profile ) ]] || {
    echo "usage: $0 warmup|player BUILD_DIR NEW_REPORT_DIR, or profile BUILD_DIR NEW_REPORT_DIR PLAYER_SMOKE_DIR" >&2
    exit 2
}
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
control=$root/replays/numpy/base-models/belief-search-unified-2026-12-25
bin=$(realpath -e "$2/belief-search")
out=$(realpath -m "$3")
args=("$1" "$bin" "$control" "$out")
if [[ $1 == profile ]]; then
    args+=("$(realpath -e "$4/proof.json")")
fi
mkdir "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-unified-smoke.XXXXXXXX")
cleanup() {
    cd "$out"
    rm -rf -- "$scratch"
    test ! -e "$scratch" || { echo "Scratch remains at $scratch" >&2; exit 1; }
    echo "Verified cleanup $scratch" | tee cleanup.log
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch CARGO_TARGET_DIR=$scratch/target PYTHONDONTWRITEBYTECODE=1
cd "$scratch"
ulimit -s 65536
export LD_LIBRARY_PATH="$control/bin"
python3 -B "$root/../rustmage/scripts/resource_guard.py" --report "$out/guard.json" -- \
    env TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 -Bu "$here/smoke.py" "${args[@]}" | tee "$out/checks.log"
