set -euo pipefail
umask 077
cd "$1"
[[ $PWD == */outputs/servo-unified-rl-100k-20261227/wave-* ]]
if [[ -f scratch ]]; then
    s=$(cat scratch)
    [[ $s == /tmp/servo-rl-coordinator.???????? ]]
    if [[ -d $s ]]; then rm -rf -- "$s"; fi
    test ! -e "$s"
    echo "Verified final cleanup $s"
fi
echo "$SERVICE_RESULT ${EXIT_CODE:-unknown} ${EXIT_STATUS:-unknown}" > service-result
