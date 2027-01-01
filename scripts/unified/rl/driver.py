"""A single paid wave runs the missing logical shards for one immutable update."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import shlex
import re
import subprocess
import threading
import time

from assets import check, load, sha, write
from series import DOMAIN, TOTAL, SHARDS, WORKERS, rnd_name, step
from fleet import CPUS, RAY_CPUS, assignments, host_count, take_job
from shards import BATCH_FILES, plan
import ray
import ray_rollout

JOURNAL=Path(os.environ['LEASE_JOURNAL'])
DEADLINE=float(os.environ['LEASE_DEADLINE'])
HEARTBEAT=Path(os.environ['LEASE_HEARTBEAT'])
SCRATCH=Path(os.environ['TMPDIR'])
HOSTS=json.loads(os.environ['WORKERS'])
OUT=Path(os.environ['RL_OUT'])
ROUND=int(os.environ['ROLLOUT_ROUND'])
DEST=OUT/'deliveries'/rnd_name(ROUND)
UPLOAD=SCRATCH/'upload.gz'
ADDRESS='/root/unified'
MODE=step(ROUND)


def ssh(w,script,*,new=False,wait=360,**kwargs):
    remaining=DEADLINE-time.time()
    check(remaining>10,'lease deadline')
    opts=['ForwardAgent=no','ClearAllForwardings=yes','IdentitiesOnly=yes','BatchMode=yes',
          'ConnectionAttempts=1','ConnectTimeout=6','ServerAliveInterval=10','ServerAliveCountMax=3',
          'StrictHostKeyChecking='+('accept-new' if new else 'yes'),
          'UserKnownHostsFile='+str(SCRATCH/(w['host']+'.known'))]
    args=['ssh','-T','-F','/dev/null',*[s for x in opts for s in ['-o',x]],'root@'+w['ip'],
          shlex.join(['bash','--norc','-euo','pipefail','-c',script])]
    return subprocess.run(args,timeout=min(remaining-5,wait),**kwargs)


def setup(w):
    end=time.time()+120
    while True:
        r=ssh(w,'hostname -s; nproc; uname -m; getconf GNU_LIBC_VERSION; grep MemAvailable /proc/meminfo',
              new=True,wait=15,capture_output=True,text=True)
        if not r.returncode:
            break
        check(time.time()<end,'worker SSH unavailable')
        time.sleep(2)
    data=r.stdout.strip().splitlines()
    check(data[:3]==[w['host'],'96','x86_64'] and w['cpus']==96 and
          int(data[4].split()[1])>150*2**20,'wrong cloud identity')
    write(JOURNAL/(w['host']+'-ready.json'),dict(host=data,at=time.time()))
    install=f"""umask 077
mkdir -p {ADDRESS}
cd {ADDRESS}
cat > inputs.gz
echo '{sha(UPLOAD)}  inputs.gz' | sha256sum --check --quiet
tar -xzf inputs.gz
sha256sum -c --quiet SHA256SUMS
python3 -B -c 'import repack; repack.library()'
ulimit -s 65536
export LD_LIBRARY_PATH=$PWD/bin
bin/belief-search verify-engine
bin/belief-search verify-control "$PWD/control"
"""
    def upload():
        with UPLOAD.open('rb') as fp:
            ssh(w,install,stdin=fp,check=True,wait=200)
    retry(upload)
    print(time.ctime(),w['host'],'verified package and engine')


def authorize(w):
    # Provisioning may overlap the previous learner pass. There is no
    # model in the static bundle and no fallback to stale weights.
    end=min(DEADLINE-30,time.time()+240)
    while not (SCRATCH/'authorized.json').exists():
        check(time.time()<end and not (SCRATCH/'failed').exists(),'checkpoint unavailable')
        time.sleep(.4)
    request=load(SCRATCH/'authorized.json')
    model=SCRATCH/'model.tgz'
    check(request['round']==ROUND and request['archive']==sha(model),'rollout identity')
    if w['host']=='raytracer':
        write(JOURNAL/'raytracer-checkpoint.json',dict(**request,host=w['host'],time=time.time()))
        return request
    script=f"""umask 077
cd {ADDRESS}
cat > model.tgz
echo '{request["archive"]}  model.tgz' | sha256sum --check --quiet
tar -C model -xzf model.tgz
echo '{request["model"]["manifest_sha256"]}  model/assets/manifest.json' | sha256sum -c --quiet
"""
    def transfer():
        with model.open('rb') as fp:
            ssh(w,script,stdin=fp,check=True,wait=150)
    retry(transfer)
    write(JOURNAL/(w['host']+'-checkpoint.json'),dict(**request,host=w['host'],time=time.time()))
    return request


def retry(action):
    """Reconnect to our pinned host only. Never repeat an order or a game."""
    until=min(DEADLINE-12,time.time()+225)
    while True:
        try:
            return action()
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            if time.time()>until or getattr(exc,'returncode',255)!=255:
                raise
            print(time.ctime(),'reconnecting to existing worker',flush=True)
            time.sleep(6)


def remote_job(w,k,command,tmp,log):
    """The collector survives loss of the SSH stream. Only read a sealed result."""
    root=f'{ADDRESS}/private-{k}'
    launch=f"""umask 077
cd {ADDRESS}
if mkdir {root} 2>/dev/null; then
    nohup setsid bash --norc -euo pipefail -c {shlex.quote(command)} </dev/null >{root}/log 2>&1 &
fi
"""
    retry(lambda:ssh(w,launch,check=True,wait=30))
    status=f"""cd {root}
if test -f sealed; then cat sealed
elif test -f failed; then echo failed
else echo running; fi
grep '^collection ' log | tail -2 || true
"""
    while True:
        raw=retry(lambda:ssh(w,status,check=True,wait=45,stdout=subprocess.PIPE)).stdout
        check(0<len(raw)<4096,'invalid worker status')
        state,*progress=raw.decode().splitlines()
        log.write_text('\n'.join(progress)+'\n')
        if state!='running':
            break
        time.sleep(5)
    transcript=retry(lambda:ssh(w,f'cd {root}; tail -c 4000000 log',check=True,wait=90,
                                stdout=subprocess.PIPE)).stdout
    log.write_bytes(transcript)
    match=re.fullmatch(r'([a-f0-9]{64}) ([0-9]+)',state)
    check(match is not None,'shard failed, see '+str(log))
    digest,size=match[1],int(match[2])
    check(0<size<2**31,'unexpected archive size')
    def transfer():
        offset=tmp.stat().st_size if tmp.exists() else 0
        check(offset<=size,'oversize partial archive')
        if offset<size:
            with tmp.open('ab') as output:
                ssh(w,f'cd {root}; tail -c +{offset+1} data.tgz',stdout=output,check=True,wait=320)
    retry(transfer)
    check(tmp.stat().st_size==size and sha(tmp)==digest,'archive integrity')


def generate(w,k,request):
    start=time.time()
    dest=DEST/f'{k}.tgz'
    check(not dest.exists() and not dest.with_suffix('.json').exists(),'shard already sealed')
    log=JOURNAL/f'shard-{k}.log'
    cpu = w['host']=='raytracer'
    command=f"""umask 077
cd {'.' if cpu else ADDRESS}
ulimit -s 65536
export LD_LIBRARY_PATH=$PWD/bin RUST_MIN_STACK=12582912 MALLOC_ARENA_MAX=2
export TMPDIR=$PWD/private-{k}
trap 'touch "$TMPDIR/failed"' ERR
python3 -Bu shards.py {MODE} bin/belief-search control model "$TMPDIR/out" {ROUND} {DOMAIN} {SHARDS} {k} {WORKERS[k]} {TOTAL} >&2
if [[ {MODE} == ppo ]]; then python3 -Bu repack.py pack "$TMPDIR/out" --workers 12; fi
cd "$TMPDIR/out"
tar -cf - {' '.join(BATCH_FILES)} games | gzip -1n > ../data.tgz
cd ..
echo "$(sha256sum data.tgz | cut -d' ' -f1) $(stat -c %s data.tgz)" > seal
mv seal sealed
"""
    print(time.ctime(),w['host'],MODE,ROUND,k,'launched',plan(MODE,ROUND,DOMAIN,SHARDS,k,TOTAL))
    tmp=dest.with_suffix('.partial')
    try:
        tmp.unlink(missing_ok=True)
        if cpu:
            ray_rollout.generate(ROUND,k,request,command,tmp,log,JOURNAL,DEADLINE)
        else:
            remote_job(w,k,command,tmp,log)
        size=tmp.stat().st_size
        check(0<size<2**31,'unexpected archive length')
        record=dict(host=w['host'],round=ROUND,mode=MODE,shard=k,workers=WORKERS[k],domain=DOMAIN,
                    wave=JOURNAL.name,sha256=sha(tmp),bytes=size,model=request['model'],
                    started=start,received=time.time())
        tmp.replace(dest)
        write(dest.with_suffix('.json'),record)
    finally:
        tmp.unlink(missing_ok=True)
    print(time.ctime(),w['host'],ROUND,k,'received',size//2**20,'MiB after',round(time.time()-start,1),'s')
    return dest,record


def forward(dest,record):
    # Independent of further worker activity. The receiver only starts an
    # update after the last of the authenticated, complete archives is in.
    try:
        ray.send(dest,record)
        dest.with_suffix('.sent').write_text(record['sha256'])
        return time.time()
    except (OSError,subprocess.SubprocessError) as exc:
        print('Transfer deferred until after cleanup:',dest.name,type(exc).__name__)
        return None


def main():
    check(1<=len(HOSTS)<=SHARDS and Path.cwd()==SCRATCH,'unexpected host count or directory')
    check(SCRATCH.name.startswith('servo-unified-relay.'),'wrong scratch')
    missing=[k for k in range(SHARDS) if not (DEST/f'{k}.json').exists()]
    check(missing,'no work')
    check(len(HOSTS)==host_count(missing) and all(w['cpus']==CPUS for w in HOSTS),
          'unexpected physical capacity')
    first,queue=assignments(missing)
    workers=HOSTS.copy()
    if first is not None:
        workers.append(dict(host='raytracer',cpus=RAY_CPUS))
    write(JOURNAL/'request.json',dict(round=ROUND,shards=missing,payload=sha(UPLOAD),
          hosts=[w['host'] for w in HOSTS],cpus_per_host=CPUS,dispatch='shared queue',
          raytracer_first=first,raytracer_slots=RAY_CPUS if first is not None else 0))
    lock=threading.Lock()
    stop=threading.Event()
    def pulse():
        while not stop.wait(30):
            HEARTBEAT.touch()
    t=threading.Thread(target=pulse,daemon=True)
    t.start()
    def run_host(w):
        cpu=w['host']=='raytracer'
        if not cpu:
            setup(w)
        request=authorize(w)
        def collect(k):
            dest,record=generate(w,k,request)
            return uploads.submit(forward,dest,record)
        jobs, pending, running = [], [], {}
        with ThreadPoolExecutor(max_workers=w['cpus']//min(WORKERS)) as host_pool:
            if cpu:
                jobs.append(first)
                running[host_pool.submit(collect,first)]=first
            while True:
                free=w['cpus']-sum(WORKERS[k] for k in running.values())
                check(free>=0,'oversubscribed host')
                with lock:
                    while (k:=take_job(queue,free)) is not None:
                        jobs.append(k)
                        running[host_pool.submit(collect,k)]=k
                        free-=WORKERS[k]
                if not running:
                    break
                done,_=wait(running,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.append(future.result())
                    del running[future]
        for k in jobs:
            archive=DEST/f'{k}.tgz'
            meta=load(archive.with_suffix('.json'))
            check(meta['host']==w['host'] and meta['sha256']==sha(archive),'incomplete local delivery')
        if cpu:
            print(time.ctime(),'raytracer returned all assignments',jobs,flush=True)
            return pending
        target=JOURNAL/('retire-'+w['host'])
        tmp=target.with_suffix('.new')
        tmp.write_text(w['host']+'\n')
        tmp.replace(target)
        print(time.ctime(),w['host'],'returned all assignments',jobs,flush=True)
        return pending
    try:
        with ThreadPoolExecutor(max_workers=3) as uploads, ThreadPoolExecutor(max_workers=len(workers)) as pool:
            pending=[f for jobs in pool.map(run_host,workers) for f in jobs]
            check(not queue and len(pending)==len(missing),'incomplete host dispatch')
            transfers=[f.result() for f in pending]
            if all(transfers):
                write(JOURNAL/'delivered.json',dict(round=ROUND,at=max(transfers)))
    finally:
        stop.set()
        t.join()
    write(JOURNAL/'collected.json',dict(round=ROUND,shards=missing,at=time.time()))


if __name__=='__main__':
    main()
