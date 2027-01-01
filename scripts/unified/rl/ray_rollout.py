"""One CPU shard at a time, beside the Raytracer learner, with no GPU access."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from assets import check, sha
from series import NAME, rnd_name
import ray

# Launch at most once per assignment, including after a lost SSH acknowledgement.
# Data published here is not accepted for training until the normal .json receipt arrives.
LAUNCH = r"""
set -euo pipefail
study=$PWD
[[ $(hostname) == raytracer && "$study" == "$HOME/benchmarks/$name" ]]
[[ $gpu =~ ^gpu-[0-9]+$ && $k =~ ^[0-9]+$ && $unit =~ ^servo-rl-cpu-wave-[0-9a-f-]+$ ]]
batch=$PWD/batches/$round
job=$batch/$unit
if [[ -f $job/scratch ]]; then exit 0; fi
test ! -e PAUSE
test ! -e "$batch/$k.json"
test -s "$study/training/$parent/complete.json"
systemctl --user is-active --quiet "$name"
test "$(nproc)" -ge 20
test "$(df -B1 --output=avail /mnt/c | tail -1)" -gt 25769803776
source_dir=$(cat "$gpu/scratch")
[[ $source_dir == /tmp/servo-unified-"$gpu".???????? ]]
mkdir "$job"
scratch=$(mktemp -d /tmp/servo-rl-cpu.XXXXXXXX)
cleanup() {
    cd "$job"
    if ! systemctl --user is-active --quiet "$unit"; then
        rm -rf -- "$scratch"
        test ! -e "$scratch"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
echo "$scratch" > "$job/scratch"
cd "$scratch"
mkdir bin "private-$k"
ln -s "$source_dir/belief-search" bin/belief-search
ln -s "$source_dir/source/shards.py" shards.py
ln -s "$source_dir/source/repack.py" repack.py
ln -s "$HOME/benchmarks/base-models/belief-search-unified-2026-12-25" control
ln -s ../control/bin/libpatchwork_replay_converter.so bin/libpatchwork_replay_converter.so
ln -s "$study/training/$parent/model" model
printf '%s\n' "$hashes" > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cat > cleanup.sh <<'ENDSTOP'
set -euo pipefail
[[ $TMPDIR == /tmp/servo-rl-cpu.???????? && $(cat "$RESULTS/scratch") == "$TMPDIR" ]]
cd "$RESULTS"
rm -rf -- "$TMPDIR"
test ! -e "$TMPDIR"
echo "Verified cleanup $TMPDIR at $(date -Is)"
echo "$SERVICE_RESULT" > finished.tmp
mv finished.tmp finished
ENDSTOP
printf '%s\n' "$script" > worker.sh
systemd-run --user --quiet --collect --unit="$unit" --working-directory="$scratch" \
    -p Type=exec -p KillMode=control-group -p OOMPolicy=stop -p TasksMax=128 \
    -p "BindsTo=$name.service" -p "After=$name.service" -p RuntimeMaxSec="$seconds" \
    -p MemoryHigh=7G -p MemoryMax=8G -p MemorySwapMax=256M -p Nice=5 -p LimitCORE=0 \
    -p LimitSTACK=67108864 -p "StandardOutput=append:$job/log" -p StandardError=inherit \
    --setenv=CUDA_VISIBLE_DEVICES= --setenv=RESULTS="$job" --setenv=TMPDIR="$scratch" \
    --setenv=CARGO_TARGET_DIR="$scratch/target" --setenv=PYTHONDONTWRITEBYTECODE=1 \
    -p "ExecStopPost=/bin/bash $scratch/cleanup.sh" \
    /bin/bash -euo pipefail "$scratch/worker.sh"
trap - EXIT HUP INT TERM
"""


def stop(unit):
    check(re.fullmatch(r'servo-rl-cpu-wave-[0-9a-f-]+',unit),'wrong rollout unit')
    ray.request(f'if systemctl --user is-active --quiet {unit}; then systemctl --user stop {unit}; fi')


def interrupt(work):
    # Also run from outside the lease owner's process group if PAUSE kills the driver.
    marker = work/'ray-unit'
    if marker.is_file():
        stop(marker.read_text().strip())


def generate(i,k,request,command,tmp,log,journal,deadline):
    status=ray.get_status()
    check(status['next']==i and status['phase']=='collecting','unexpected rollout checkpoint')
    unit=f'servo-rl-cpu-{journal.name}-{k}'
    check(re.fullmatch(r'servo-rl-cpu-wave-[0-9a-f-]+',unit),'invalid journal')
    job=f'batches/{rnd_name(i)}/{unit}'
    work=Path(os.environ['TMPDIR'])
    hashes=(work/'payload/SHA256SUMS').read_text()
    m=request['model']
    for name,digest in m['model']['files'].items():
        check(Path(name).name==name,'bad model file')
        hashes+=f'{digest}  ./model/assets/{name}\n'
    hashes+=f'{m["manifest_sha256"]}  ./model/assets/manifest.json\n'
    hashes+=f'{m["values"]["sampled.json"]}  ./model/outcome-v1/sampled.json\n'
    script=command+f"""
test ! -e "$RESULTS/../{k}.json"
mv data.tgz "$RESULTS/../{k}.tgz"
mv sealed "$RESULTS/sealed"
"""
    remaining=int(deadline-time.time())-15
    check(remaining>30,'worker deadline')
    params=dict(name=NAME,gpu=status['job'],round=rnd_name(i),parent=rnd_name(i-1),k=k,
                hashes=hashes,seconds=remaining,unit=unit,script=script)
    launch=''.join(f'{key}={shlex.quote(str(value))}\n' for key,value in params.items())+LAUNCH
    marker=work/'ray-unit'
    marker.write_text(unit)
    try:
        ray.request(launch)
        while True:
            check(time.time()<deadline-10,'Raytracer rollout deadline')
            state=ray.request(f"""cd {job}
if [[ -f finished ]]; then cat finished; else echo running; fi
grep '^collection ' log | tail -2 || true""").decode().splitlines()
            if state[0]!='running':
                break
            log.write_text('\n'.join(state[1:])+'\n')
            time.sleep(5)
        log.write_bytes(ray.request(f'cd {job}; tail -c 4000000 log'))
        check(state[0]=='success','Raytracer rollout failed, see '+str(log))
        digest,size=ray.request(f'cd {job}; test ! -e "$(cat scratch)"; cat sealed').decode().split()
        check(0<int(size)<2**31,'unexpected Raytracer archive size')
        with tmp.open('wb') as fp:
            ray.run(f'cat batches/{rnd_name(i)}/{k}.tgz',timeout=300,stdout=fp)
        check(tmp.stat().st_size==int(size) and sha(tmp)==digest,'Raytracer archive integrity')
    except BaseException:
        stop(unit)
        raise
    marker.unlink()
