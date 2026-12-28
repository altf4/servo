#!/usr/bin/env bash
set -euo pipefail
umask 077
study=$(cd "$(dirname "$0")" && pwd)
servo=$(realpath "$study/../../..")
out=$(realpath -m "${1:?supply a fresh output directory}")
part=s271
root=$(realpath "$servo/..")
runtime=$(realpath -e "${RUNTIME:-$servo/.local/search-20261216/runtime}")
export RUNTIME="$runtime"
rustmage=$(realpath -e "${RUSTMAGE_GIT:-$root/../rustmage}")
pin=633fba0b17e201a2cb7b6017e798de0bb4dbea29
mkdir -p "$(dirname "$out")"
mkdir "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-control-$part.XXXXXXXX")
cleanup() {
    cd "$out"
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified cleanup $scratch" | tee cleanup.log
}
trap cleanup EXIT
echo "$scratch" > "$out/scratch"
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
bash "$study/stage.sh"
test "$(git -C "$rustmage" show "$pin:data/observation-schema.txt")" = 271
echo "$pin" > "$out/rules.txt"
native/belief-search/build.sh "$scratch/engine" "$runtime" "$rustmage" --prepare
cp engine/.belief-search-hashes "$out/sources.sha256"
export LD_LIBRARY_PATH="$runtime"
manifest=$scratch/engine/belief-search/Cargo.toml
args=(--manifest-path "$manifest" --locked --offline --release)
guard build build "${args[@]}" --bin belief-search
install -m755 "$CARGO_TARGET_DIR/release/belief-search" "$out/"
"$out/belief-search" verify-engine
guard test test "${args[@]}" --lib -- --test-threads=1 | tee "$out/tests.log"
(cd "$out"; sha256sum belief-search *.sha256 *.json rules.txt *tests.log > SHA256SUMS; sha256sum -c --quiet SHA256SUMS)
