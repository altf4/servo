#!/usr/bin/env bash
# Only small receipts return from the host. Never copy game data or labels.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: $0 NEW_RECEIPT_DIR" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath -m "$1")
[[ ! -e $dest ]]
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-human-fetch.XXXXXXXX")
cleanup() {
    rm -rf -- "$scratch"
    test ! -e "$scratch"
    echo "Verified cleanup $scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch CARGO_TARGET_DIR=$scratch/target PYTHONDONTWRITEBYTECODE=1
remote=$(cat <<'BASH'
set -euo pipefail
umask 077
[[ $(hostname) == raytracer ]]
results=$HOME/benchmarks/servo-unified-architecture-20261226/human-values
cd "$results"
while systemctl --user is-active --quiet servo-unified-human-values.service; do
    tail -1 log >&2
    sleep 90
done
test -s index.json
grep -q 'success 0$' cleanup.log
while read -r _ _ path _; do
    [[ "$path" == /tmp/servo-human-values.???????? && ! -e "$path" ]]
done < cleanup.log
tmp=$(mktemp -d /tmp/servo-human-audit.XXXXXXXX)
cleanup() {
    rm -rf -- "$tmp"
    test ! -e "$tmp"
    echo "Verified cleanup $tmp" >&2
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$tmp CARGO_TARGET_DIR=$tmp/target OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HOME/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python" -B - "$results" > "$tmp/audit.json"
tar -cf - log cleanup.log pilot.json index.json batch-*/packed.json -C "$tmp" audit.json
BASH
)
cmd=$(python3 -B -c 'import shlex,sys;print(shlex.join(["bash","-c",sys.argv[1]]))' "$remote")
ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=60 raytracer "$cmd" \
    < "$here/human_audit.py" | tar -C "$scratch" -xf -
python3 -B - "$scratch" <<'PY'
from pathlib import Path
import json,hashlib,sys
p = Path(sys.argv[1])
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
a = json.loads((p/"audit.json").read_bytes())
index = json.loads((p/"index.json").read_bytes())
assert a["verified"] and a["index_sha256"] == sha(p/"index.json")
assert all(sha(p/k/"packed.json") == v for k,v in index["digests"].items())
print(a["rows"],"verified value rows,",a["games"],"games")
PY
mkdir "$dest"
cp -r "$scratch"/{log,cleanup.log,pilot.json,index.json,audit.json,batch-*} "$dest/"
