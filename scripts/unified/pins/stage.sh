#!/usr/bin/env bash
# Reconstruct only the pinned source in an empty, private build directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
servo=$(realpath "$here/../../..")
[[ $(pwd -P) == "$(realpath "${TMPDIR:?}")" && ! -e native ]] || exit 2
revision=dd669a9fa8fdcc140dcc26944aeb1490f8be5668
paths=(native/belief-search)
case "${1:?training, release or bridge}" in
    training) revision=f7c3ae1c08905212c80eb1361ac5169b0e91bccc ;;
    release) ;;
    bridge)
        paths=(native/belief-search/src/{actor,net,rng}.rs
               native/search-learner/{Cargo.toml,Cargo.lock,src/ppo_data.rs,src/ppo_replay.rs,src/encoder.rs})
        ;;
    *) exit 2 ;;
esac
git -C "$servo" archive "$revision" "${paths[@]}" | tar xf -
patch -s --batch --fuzz=0 -p1 < "$here/$1.patch"
