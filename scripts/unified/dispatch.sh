#!/bin/bash
# Stage an immutable bundle. systemd owns the remote job after SSH returns.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$here/../../../outputs/servo-unified-architecture-20261226")
phase=$1
shift
[[ $phase =~ ^(probe|train|resume)[a-z0-9-]*$ ]]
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
cp "$here"/{job.sh,cleanup.sh,assets.py,pack.py,human_belief.py,human_eval.py} .
python3 -B -c 'import json,sys
p=json.load(open(sys.argv[1]))
print(json.dumps({k:p[k] for k in ("dataset","dataset_sha256","fingerprint","captures","partitions")}))' \
    "$here/../relationship_supervised/protocol.json" > corpus.json
cp "$out/README.md" plan.md
build=player-final
cp "$here/../shared_cards/reader.py" belief_reference.py
cp "$here"/{trunk,belief,policy,value,train,calibrate,verify,parallel,telemetry,device_probe,main}.py .
cp "$out/policy/libpolicy.so" .
(cd "$out/$build" && sha256sum --check --quiet SHA256SUMS)
cp "$out/$build/belief-search" .
cp "$out/$build/sources.sha256" native.sha256
printf '%s\n' "$@" > options
sha256sum * > inputs.sha256
cmd=$(python3 -B -c 'import shlex,sys;print(shlex.join(["bash","-c",open(sys.argv[1]).read(),"submit",sys.argv[2]]))' "$here/submit.sh" "$phase")
echo "Submitting $phase $(sha256sum inputs.sha256)"
tar -cf - * | ssh -o BatchMode=yes -o ConnectTimeout=12 -T raytracer "$cmd"
