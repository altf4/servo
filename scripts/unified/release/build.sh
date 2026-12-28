#!/usr/bin/env bash
set -euo pipefail
umask 077
study=$(cd "$(dirname "$0")" && pwd)
servo=$(realpath "$study/../../..")
here=$servo/scripts/unified/native
out=$(realpath -m "${1:?supply a fresh output directory}")
part=release
pins=$servo/scripts/unified/pins
root=$(realpath "$servo/..")
runtime=$servo/.local/search-20261216/runtime
rustmage=$root/../rustmage
pin=9058514d7f3d653a675d763444c8582f1efe73d6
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
bash "$pins/stage.sh" release
src=native/belief-search/src
echo "$pin" > "$out/adapter.txt"
PYTHONPATH="$here/.." python3 -B -c 'import sys,graph_overlay;from pathlib import Path;graph_overlay.apply(Path(sys.argv[1]))' "$src"
export RUNTIME="$runtime"
python3 -B "$study/install_overlay.py"
rustfmt --edition 2024 "$src/control.rs" "$src/assets.rs" "$src/cli.rs"
native/belief-search/build.sh "$scratch/engine" "$runtime" "$rustmage" --prepare
cp engine/.belief-search-hashes "$out/sources.sha256"
export LD_LIBRARY_PATH="$runtime"
manifest=$scratch/engine/belief-search/Cargo.toml
args=(--manifest-path "$manifest" --locked --offline --release)
guard build build "${args[@]}" --bin belief-search
install -m755 "$CARGO_TARGET_DIR/release/belief-search" "$out/"
"$out/belief-search" verify-engine
for version in belief-search-150k-2026-12-17 belief-search-rl-100k-2026-12-18 belief-search-shared-2026-12-25 belief-search-unified-2026-12-25; do
    "$out/belief-search" verify-control "$root/replays/numpy/base-models/$version"
done
guard test test "${args[@]}" --lib -- --test-threads=1 | tee "$out/tests.log"
(cd "$out"; sha256sum belief-search *.sha256 *.json adapter.txt *tests.log > SHA256SUMS; sha256sum -c --quiet SHA256SUMS)
