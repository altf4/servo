#!/bin/bash
# Start a bounded sequence from the last verified round. Does not deploy or promote models.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../../../..")
out=$root/outputs/servo-unified-rl-100k-20261227
unit=servo-unified-rl-verda-20261227
[[ $1 =~ ^wave-[0-9]+$ && $2 =~ ^[0-9]+$ && $2 -le 125 ]]
job="$out/$1"
cd "$out"
test ! -e ledger/PAUSE
if systemctl --user is-active --quiet "$unit"; then exit 1; fi
mkdir "$job"
owner=lease-fast
if [[ $(python3 -B -c 'import json;print(json.load(open("ledger/ledger.json"))["version"])') == 1 ]]; then
    # Transition rounds can scale before the new release owner is installed.
    [[ $2 -ge 6 ]]
    owner=lease
fi
sha256sum "$here"/*.py "$here"/*.sh "$here/../assets.py" "$out/$owner/lease" > "$job/sources.sha256"
printf '%s\n' "$2" > "$job/last"
systemd-run --user --collect --unit="$unit" --working-directory="$job" \
    -p Type=exec -p KillMode=mixed -p TimeoutStopSec=18min -p OOMPolicy=stop \
    -p LimitCORE=0 -p "StandardOutput=append:$job/log" -p StandardError=inherit \
    --setenv=VERDA="$root/servo/.local/verda-cli/verda" \
    --setenv=LEASE_OWNER="$owner" \
    -p "ExecStopPost=$out/$owner/lease recover $out/ledger" \
    -p "ExecStopPost=/bin/bash $here/finish.sh $job" \
    /bin/bash "$here/run.sh" run "$2" "$1"
