#!/usr/bin/env bash
# Offline unit tests, simulated provider checks and a release build. No rentals.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
servo=$(realpath "$here/../../../..")
fleet=$servo/native/search-fleet
guard=$servo/../../rustmage/scripts/resource_guard.py
out=$(realpath "$servo/../outputs/servo-unified-rl-100k-20261227")/lease-fast
mkdir -p "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-rl-lease-fast.XXXXXXXX")
cleanup() {
    cd "$out"
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified cleanup $scratch" | tee -a cleanup.log
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch CARGO_TARGET_DIR=$scratch/target PYTHONDONTWRITEBYTECODE=1
cd "$scratch"
mkdir src
cp "$fleet"/Cargo.{toml,lock} .
cp "$fleet"/src/{verda,trash}.rs src/
cp "$here"/{main.rs,smoke.py} src/
sha256sum Cargo.toml Cargo.lock src/* > sources.sha256
# Production and simulation builds have distinct, compiled-in ledger paths.
python3 -B "$guard" --report "$scratch/guard.json" -- env TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" \
    SERVO_LEDGER="$scratch/ledger" DEST_LEDGER="$(dirname "$out")/ledger" \
    bash -eu -c '
        cargo test --release --offline --locked -j2 -- --test-threads=1
        cargo build --release --offline --locked -j2
        python3 -B src/smoke.py target/release/search-fleet
        SERVO_LEDGER="$DEST_LEDGER" cargo build --release --offline --locked -j2
    ' | tee tests.log
cp sources.sha256 guard.json tests.log "$out/"
install -m700 target/release/search-fleet "$out/lease.new"
mv "$out/lease.new" "$out/lease"
cd "$out"
sha256sum lease sources.sha256 guard.json tests.log > SHA256SUMS
sha256sum -c SHA256SUMS
