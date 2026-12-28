#!/usr/bin/env bash
# Package and verify outside the worktree. Active selection is always explicit.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
out=$root/outputs/servo-control-unified-c-20261228
model=$here/../../../models/belief-search-unified-c-100k-20261228
if [[ ! -f "$model/base-model.json" ]]; then
    model=$here/../../../docs/benchmarks/unified-c-2026-12-28
fi
reg=$root/replays/numpy/base-models
guard=$root/../rustmage/scripts/resource_guard.py
mkdir -p "$out"
scratch=$(mktemp -d /tmp/servo-unified-c.XXXXXXXX)
cleanup() {
    cd "$here"
    rm -rf -- "$scratch"
    test ! -e "$scratch" || exit 1
    echo "Verified cleanup $scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" PYTHONDONTWRITEBYTECODE=1
export RUST_MIN_STACK=12582912 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -s 65536
cd "$scratch"
case "$1" in
    bundle) python3 -Bu "$here/package.py" bundle ;;
    install)
        build=${2:-build-01}
        [[ "$build" =~ ^build-[0-9]+$ ]]
        python3 -B "$guard" --report "$out/package-$build.json" -- \
            env TMPDIR="$scratch" RUST_MIN_STACK="$RUST_MIN_STACK" python3 -Bu "$here/package.py" install "$build"
        ;;
    select|rollback|verify|active)
        digest=$(sha256sum "$model/base-model.json")
        python3 -Bu "$here/registry.py" "$reg" "${digest%% *}" "$1"
        ;;
    remote-install|remote-select|remote-rollback|remote-verify|remote-active)
        python3 -Bu "$here/remote.py" "${1#remote-}"
        ;;
    *) exit 2 ;;
esac
