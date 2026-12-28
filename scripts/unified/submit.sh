set -euo pipefail
umask 077
[[ $(hostname) == raytracer && $1 =~ ^[a-z][a-z0-9-]+$ ]]
base=servo-unified-architecture-20261226
unit="$base-$1"
study="$HOME/benchmarks/$base"
out="$study/$1"
mkdir "$out"
scratch=$(mktemp -d "/tmp/servo-unified-$1.XXXXXXXX")
cleanup() {
    if ! systemctl --user is-active --quiet "$unit"; then
        cd "$out"
        rm -rf -- "$scratch"
        test ! -e "$scratch"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
cd "$scratch"
tar -xf -
sha256sum -c --quiet inputs.sha256
cp inputs.sha256 corpus.json options plan.md "$out/"
echo "$scratch" > "$out/scratch"
echo "$unit $out $scratch"
systemd-run --user --collect --unit="$unit" --working-directory="$out" \
    -p Type=exec -p MemoryHigh=12900M -p MemoryMax=13G -p MemorySwapMax=1024M \
    -p KillMode=control-group -p OOMPolicy=stop -p TasksMax=768 -p LimitCORE=0 \
    -p LimitSTACK=67108864 -p "StandardOutput=append:$out/log" -p StandardError=inherit \
    --setenv=RESULTS="$out" --setenv=TMPDIR="$scratch" --setenv=PHASE="$1" \
    -p "ExecStopPost=/bin/bash $scratch/cleanup.sh" /bin/bash "$scratch/job.sh"
trap - EXIT HUP INT TERM
