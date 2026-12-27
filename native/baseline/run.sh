#!/usr/bin/env bash
# Run from any directory. Keep the report outside this job's private target.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guard="$here/../../../../rustmage/scripts/resource_guard.py"
job=$(mktemp -d "${TMPDIR:-/tmp}/servo-baseline.XXXXXXXX")
cleanup_baseline() {
    rm -rf -- "$job"
    if [[ -e "$job" ]]; then
        printf 'Failed to clean %s\n' "$job" >&2
        exit 1
    fi
}
trap cleanup_baseline EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR="$job" CARGO_TARGET_DIR="$job/target"
python3 -B "$guard" -- cargo test --manifest-path "$here/Cargo.toml" --release --locked
if (( $# )); then
    python3 -B "$guard" -- cargo build --manifest-path "$here/Cargo.toml" --release --locked
    "$CARGO_TARGET_DIR/release/servo-baseline" "$@"
fi
