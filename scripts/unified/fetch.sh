#!/bin/bash
# Copy sealed receipts, the disposable actor, panels and final metrics.
# The optimizer, game tapes and raw replay examples stay on Raytracer.
set -euo pipefail
umask 077
base=servo-unified-architecture-20261226
here=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath -m "$here/../../../outputs/$base")
src=benchmarks/$base
phase=$1
[[ $phase =~ ^(generator|collect|train|probe|resume|measure)[a-z0-9-]*$ ]]
ssh -T -o BatchMode=yes -o ConnectTimeout=12 raytracer "cd $src/$phase && test \"\$(cat exit)\" = 0 && test ! -e \"\$(cat scratch)\" && grep 'Verified .*cleanup' log"
sync_reports() {
    local folder=$1
    mkdir -p "$dest/$folder"
    rsync --archive --checksum --ignore-existing --no-owner --no-group --stats \
        --exclude='*incomplete*' --exclude='*partial*' --exclude='/belief-search' \
        --exclude='*.pt' --exclude='*.keras' --exclude='optimizer.npz' \
        --exclude='prefixes/' --exclude='assets/' --exclude='outcome-v1/' --exclude='*.bin' \
        --exclude='games/' --exclude='packed/' --exclude='fit-cache/' --exclude='original/' \
        --exclude='batch.json' -e 'ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=25' \
        "raytracer:$src/$folder/" "$dest/$folder/"
}
sync_reports "$phase"
case "$phase" in
    generator)
        cd "$dest/generator"
        python3 -B -c 'import json,hashlib,pathlib
r=json.load(open("finished.json"))
for file,field in [("actor.f32","actor_sha256"),("tables.json","tables_sha256")]:
 assert hashlib.sha256(pathlib.Path(file).read_bytes()).hexdigest()==r[field]'
        ;;
    train*|resume*) sync_reports imitation ;;
esac
