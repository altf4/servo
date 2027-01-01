#!/bin/bash
# Locally launch a single idempotent extraction on the host holding the human corpus.
set -euo pipefail
[[ $# == 1 && ( $1 == pilot || $1 == all ) ]] || { echo "usage: $0 pilot|all"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
code="$here/human.py"
digest=$(sha256sum "$code" | cut -d' ' -f1)
remote=$(cat <<'BASH'
set -euo pipefail
umask 077
[[ $(hostname) == raytracer ]]
unit=servo-unified-human-values
out=$HOME/benchmarks/servo-unified-architecture-20261226/human-values
mkdir -p "$out"
exec 9>"$out/submit.lock"
flock -n 9
if systemctl --user is-active --quiet "$unit"; then echo "already running"; exit 1; fi
tmp=$(mktemp -d /tmp/servo-human-values.XXXXXXXX)
cleanup() {
    if ! systemctl --user is-active --quiet "$unit"; then
        rm -rf -- "$tmp"
        test ! -e "$tmp"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$tmp CARGO_TARGET_DIR=$tmp/target
cd "$tmp"
cat > human.py
echo "$1  human.py" | sha256sum -c -
if [[ $2 == all ]]; then
    [[ -s "$out/pilot.json" ]]
fi
if [[ -e "$out/human-$1.py" ]]; then
    cmp human.py "$out/human-$1.py"
else
    cp human.py "$out/human-$1.py"
fi
cat > cleanup.sh <<'CLEAN'
set -euo pipefail
[[ $TMPDIR == /tmp/servo-human-values.???????? && $RESULTS == "$HOME/benchmarks/servo-unified-architecture-20261226/human-values" ]]
cd "$RESULTS"
rm -rf -- "$TMPDIR"
test ! -e "$TMPDIR"
echo "Verified cleanup $TMPDIR at $(date -Is) $SERVICE_RESULT ${EXIT_STATUS:-unknown}" >> cleanup.log
CLEAN
cd "$out"
python=$HOME/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python
systemd-run --user --collect --unit="$unit" --working-directory="$tmp" \
  -p Type=exec -p MemoryHigh=4500M -p MemoryMax=5500M -p MemorySwapMax=256M \
  -p KillMode=control-group -p OOMPolicy=stop -p TasksMax=128 -p LimitCORE=0 \
  -p "StandardOutput=append:$out/log" -p StandardError=inherit -p Nice=8 \
  --setenv=RESULTS="$out" --setenv=TMPDIR="$tmp" --setenv=CARGO_TARGET_DIR="$tmp/target" \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  -p "ExecStopPost=/bin/bash $tmp/cleanup.sh" "$python" -Bu "$tmp/human.py" "$2"
trap - EXIT HUP INT TERM
echo "$unit $tmp $out"
BASH
)
args=$(python3 -B -c 'import shlex,sys;print(shlex.join(["bash","-c",sys.argv[1],"values",*sys.argv[2:]]))' "$remote" "$digest" "$1")
ssh -T -o BatchMode=yes -o ConnectTimeout=12 raytracer "$args" < "$code"
