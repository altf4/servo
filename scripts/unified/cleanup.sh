# systemd launches ExecStopPost after the last worker is reaped.
set -euo pipefail
[[ $PHASE =~ ^[a-z][a-z0-9-]+$ && $TMPDIR == /tmp/servo-unified-"$PHASE".???????? ]]
[[ $RESULTS == "$HOME/benchmarks/servo-unified-architecture-20261226/$PHASE" ]]
[[ $(cat "$RESULTS/scratch") == "$TMPDIR" ]]
cd "$RESULTS"
rm -rf -- "$TMPDIR"
test ! -e "$TMPDIR" || { echo "Scratch remains $TMPDIR" >&2; exit 1; }
echo "Verified cleanup $TMPDIR at $(date -Is)"
echo "$SERVICE_RESULT ${EXIT_CODE:-unknown} ${EXIT_STATUS:-unknown}" > service-result
if [[ $SERVICE_RESULT == success && -s finished.json ]]; then
    echo 0 > exit
else
    echo 1 > exit
fi
