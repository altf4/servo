#!/bin/bash
set -euo pipefail
umask 077
export here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
export out=$root/outputs/servo-unified-rl-100k-20261227 RL_OUT=$root/outputs/servo-unified-rl-100k-20261227
export parent=$root/outputs/servo-unified-architecture-20261226
export CONTROL=$root/replays/numpy/base-models/belief-search-unified-2026-12-25
export VERDA=$root/servo/.local/verda-cli/verda
export PYTHONPATH="$here:$here/.." OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOB="$out/$3"
[[ "$3" =~ ^(check|wave)-[0-9]+$ ]]
[[ $1 == check || $1 == run ]]
cd "$root"
if [[ $1 == run ]]; then
    [[ $LEASE_OWNER == lease-fast || $LEASE_OWNER == lease ]]
    (cd "$out/$LEASE_OWNER"; sha256sum --check --quiet SHA256SUMS)
    cd "$JOB"
    sha256sum --check --quiet sources.sha256
else
    mkdir "$JOB"
fi
export TMPDIR=$(mktemp -d /tmp/servo-rl-coordinator.XXXXXXXX)
export RL_RAY_SOCKET="$TMPDIR/ray.sock"
echo "$TMPDIR" > "$JOB/scratch"
cleanup() {
    cd "$JOB"
    [[ $TMPDIR == /tmp/servo-rl-coordinator.???????? ]]
    if [[ -S $RL_RAY_SOCKET ]]; then
        ssh -S "$RL_RAY_SOCKET" -O exit raytracer || true
    fi
    rm -rf -- "$TMPDIR"
    test ! -e "$TMPDIR"
    echo "Verified relay cleanup $TMPDIR"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
python3 -Bu "$here/coordinator.py" "$1" "$2"
