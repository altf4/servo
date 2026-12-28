#!/usr/bin/env bash
# Build only from the pinned parent, staging all changes under a private TMPDIR.
set -euo pipefail
umask 077
[[ $# == 2 && ( $2 == warmup || $2 == player || $2 == profile ) ]] || {
    echo "usage: $0 NEW_OUTPUT_DIR warmup|player|profile" >&2
    exit 2
}
here=$(cd "$(dirname "$0")" && pwd)
servo=$(realpath "$here/../../..")
pins=$servo/scripts/unified/pins
root=$(realpath "$servo/..")
runtime=$servo/.local/search-20261216/runtime
control=$root/replays/numpy/base-models/belief-search-unified-2026-12-25
rustmage=$root/../rustmage
out=$(realpath -m "$1")
part=$2
mkdir -p "$(dirname "$out")"
mkdir "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-unified-$part.XXXXXXXX")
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
export RUST_MIN_STACK=12582912 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_ENCODED_RUSTFLAGS="-C"$'\x1f'"target-cpu=x86-64-v3"$'\x1f'"-L"$'\x1f'"native=$runtime"
ulimit -s 65536
cd "$scratch"
guard() {
    local report=$1
    shift
    python3 -B "$rustmage/scripts/resource_guard.py" --report "$out/$report.json" -- \
        env TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" cargo "$@"
}
bash "$pins/stage.sh" training
src=native/belief-search/src
(cd native/belief-search
 grep -Ev '  (rustmage-source\.patch|libpatchwork_replay_converter.so)$' "$control/bin/sources.sha256" | sha256sum -c --quiet -)
patch -s --batch --fuzz=0 -p1 < "$pins/trace.patch"
python3 -B "$servo/scripts/sequencing/overlay.py" "$src"
unset UNIFIED_GRAPH_BUILD
if [[ $part != warmup ]]; then
    export UNIFIED_GRAPH_BUILD=1
    test -s "$here/../graph_overlay.py"
fi
python3 -B "$here/../value_overlay.py" "$src"
python3 -B "$here/overlay.py" "$src" "${part/profile/player}"
if [[ $part == profile ]]; then
    python3 -B "$here/profile_overlay.py" "$src"
fi
native/belief-search/build.sh "$scratch/engine" "$runtime" "$rustmage" --prepare
cp engine/.belief-search-hashes "$out/sources.sha256"
export LD_LIBRARY_PATH="$runtime"
manifest=$scratch/engine/belief-search/Cargo.toml
args=(--manifest-path "$manifest" --locked --offline --release)
guard build build "${args[@]}" --bin belief-search
install -m755 "$CARGO_TARGET_DIR/release/belief-search" "$out/"
"$out/belief-search" verify-engine
"$out/belief-search" verify-control "$control"
guard test test "${args[@]}" --lib -- --test-threads=1 | tee "$out/tests.log"
(cd "$out"; sha256sum belief-search sources.sha256 build.json test.json tests.log > SHA256SUMS; sha256sum -c SHA256SUMS)
