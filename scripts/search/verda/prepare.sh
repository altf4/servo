#!/usr/bin/env bash
# Package on Linux. Only explicit inference dependencies go into the tarball.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out="${OUT:-$PWD/../outputs/verda-control-unified-c-100k-20261228-s271}"
release=$(realpath -e "${CONTROL:-../replays/numpy/base-models/control}")
mkdir -p "$out"
out=$(realpath "$out")
work=$(mktemp -d "${TMPDIR:-/tmp}/servo-verda-control.XXXXXXXX")
cleanup() {
    rm -rf -- "$work"
    test ! -e "$work" || exit 1
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR="$work" CARGO_TARGET_DIR="$work/target" XDG_CACHE_HOME="$work/cache"
(cd "$release" && sha256sum --check --quiet SHA256SUMS)
profile=$(cd "$here" && python3 -B -c 'import report, sys
from pathlib import Path
name = report.packaged_release(Path(sys.argv[1]))
print(name, "graph" if name in report.UNIFIED_C_ENGINES else "legacy")' "$release")
read -r name model <<< "$profile"
if [[ $model == graph ||
      $name == belief-search-unified-2026-12-25 ||
      $name == belief-search-shared-2026-12-25 ]]; then
    # These releases need their own installed reader and frozen rules.
    runtime="$release/bin"
    bin="$runtime/belief-search"
    sources="$runtime/sources.sha256"
    build="installed $name"
else
    runtime=$(realpath -e "${RUNTIME:-.local/search-20261216/runtime}")
    bin="$CARGO_TARGET_DIR/release/belief-search"
    # Retain the locked, portable build for previous releases.
    native/belief-search/build.sh "$work/engine" "$runtime" "${RUSTMAGE_GIT:-../../rustmage}" --prepare
    export CARGO_ENCODED_RUSTFLAGS="-C"$'\x1f'"target-cpu=x86-64-v3"$'\x1f'"-L"$'\x1f'"native=$runtime"
    (
        cd "$work/engine"
        python3 scripts/resource_guard.py -- cargo build --manifest-path belief-search/Cargo.toml \
            --release --locked --offline --bin belief-search
    )
    sources="$work/engine/.belief-search-hashes"
    build=$(cd "$work/engine" && rustc --version)
fi

# A fresh directory prevents an old package or a local credential being included.
stage=$(mktemp -d "$work/stage.XXXXXXXX")
bundle="$stage/control-2500"
mkdir -p "$bundle"/{bin,control/assets,control/outcome-v1}
install -m 755 "$bin" "$bundle/bin"
install -m 644 "$runtime/libpatchwork_replay_converter.so" "$bundle/bin"
install -m 644 "$sources" "$bundle/bin/sources.sha256"
install -m 644 "$here"/{run,report}.py "$bundle"
(
    cd "$release"
    install -m 644 control.json evaluation-protocol.json family-decks.json "$bundle/control"
    install -m 644 assets/{bank,encoder,manifest,semantics,tables}.json assets/weights.f32 "$bundle/control/assets"
    if [[ $model == graph ]]; then
        install -m 644 assets/graph.json "$bundle/control/assets"
    elif [[ -f assets/leaf-identity.f32 ]]; then
        install -m 644 assets/leaf-identity.f32 "$bundle/control/assets"
    fi
    install -m 644 outcome-v1/{board,protocol,sampled,visible}.json "$bundle/control/outcome-v1"
)
(
    cd "$bundle"
    printf '%s\n' "$build" 'target-cpu=x86-64-v3' > build.txt
    python3 -B run.py --plan configs
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    python3 -B run.py --check
)
archive=control-2500.tar.gz
tar -C "$stage" --owner=0 --group=0 --numeric-owner --sort=name --mtime=@0 -czf "$stage/$archive" control-2500
install -m 600 "$stage/$archive" "$out/$archive"
(cd "$out" && sha256sum "$archive" | tee "$archive.sha256")
printf 'Archive: %s\n' "$out/$archive"
