#!/bin/bash
# Stage an immutable bundle. systemd owns the remote job after SSH returns.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$here/../../../../outputs/servo-unified-architecture-20261226")
phase=$1
shift
[[ $phase =~ ^gpu-[0-9]+$ ]]
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-unified-submit.XXXXXXXX")
cleanup() {
    cd "$here"
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified local cleanup $scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch PYTHONDONTWRITEBYTECODE=1
cd "$scratch"
mkdir source
cp "$here"/{job.sh,cleanup.sh} .
cp "$here"/{receiver,series,merge,shards,learner,ppo,ppo_v2,ppo_model,repack}.py source/
cp "$here"/../{trunk,belief,policy,value,train,calibrate,verify,assets,pack,telemetry}.py source/
cp "$here/../../shared_cards/reader.py" source/belief_reference.py
cp "$out/policy/libpolicy.so" .
(cd "$out/player-final" && sha256sum --check --quiet SHA256SUMS)
cp "$out/player-final/belief-search" .
sha256sum source/*.py *.sh libpolicy.so belief-search > inputs.sha256
cmd=$(python3 -B -c 'import shlex,sys;print(shlex.join(["bash","-c",open(sys.argv[1]).read(),"submit",sys.argv[2]]))' "$here/submit.sh" "$phase")
echo "Submitting $phase $(sha256sum inputs.sha256)"
tar -cf - * | ssh -o BatchMode=yes -o ConnectTimeout=12 -T raytracer "$cmd"
