"""Resume only from Raytracer's committed head. One bounded Spot lease per batch."""
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from assets import check, load, sha, write
from series import SCALE_FROM, N, SHARDS, shard_count, rnd_name
from fleet import host_count
import ray
import ray_rollout

ROOT=Path(os.environ['RL_OUT']).resolve()
OWNER=os.environ.get('LEASE_OWNER','lease-fast')
LEASE=ROOT/OWNER/'lease'
LEDGER=ROOT/'ledger'
HERE=Path(__file__).resolve().parent
JOB=Path(os.environ['JOB'])
SPOOL=ROOT/'deliveries'


def lease(*args):
    return subprocess.run([LEASE,args[0],LEDGER,*map(str,args[1:])],check=True,
                          stdout=subprocess.PIPE if args[0]=='status' else None)


def budget():
    state=json.loads(lease('status').stdout)
    check(state['active'] is None and ((OWNER=='lease-fast' and state['version']==2 and
          state['cap_usd'] is None) or (OWNER=='lease' and state['version']==1 and
          state['cap_usd']==20)), 'unreconciled or wrong lease ledger')
    return state


def flush(i):
    folder=SPOOL/rnd_name(i)
    def send_shard(shard):
        path=folder/f'{shard}.tgz'
        record=path.with_suffix('.json')
        sent=path.with_suffix('.sent')
        if not record.exists():
            check(not path.exists(),'unrecorded local tape')
            return
        meta=load(record)
        if not sent.exists():
            ray.send(path,meta)
            sent.write_text(meta['sha256'])
        check(sent.read_text()==meta['sha256'],'inconsistent sent marker')
        if path.exists():
            check(sha(path)==meta['sha256'],'changed local archive')
            path.unlink() # only after remote SHA verification and atomic publication
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(send_shard,range(shard_count(i))))


def stage(i, work):
    subprocess.run(['bash','-euc','cd "$TMPDIR"; source "$here/payload.sh"'],cwd=work,
                   env=dict(os.environ,TMPDIR=str(work)),check=True)
    pinned=JOB/f'inputs-{i:03}.sha256'
    shutil.copyfile(work/'payload/SHA256SUMS',pinned)


def commit(pending):
    if pending is None:
        return
    i=pending['round']
    check(ray.wait_for_round(ROOT,i)==i+1,'unexpected commit')
    pending.update(committed=time.time())
    write(SPOOL/rnd_name(i)/'timing.json',pending)
    print('Completed',pending)


def wait_for_preparation(i):
    """A fast lease teardown can finish before the receiver validates the last upload."""
    deadline=time.monotonic()+240
    while True:
        state=ray.get_status()
        if (state['next']==i-1 and state['phase']=='training') or (
                state['next']==i and state['phase']=='collecting'):
            return
        check(state['next']==i-1 and state['phase'] in ('collecting','validating'),
              'unexpected receiver while preparing next batch: '+str(state))
        check(time.monotonic()<deadline,'previous batch did not enter training')
        time.sleep(2)


def authorize(i,work,pending):
    try:
        commit(pending)
        ray.fetch_model(ROOT,work,i)
        subprocess.run(['tar','-C',work/'payload/model','-xzf',work/'model.tgz'],check=True)
        from shards import check_model, model_identity
        p=load(work/'input.json')
        check(model_identity(work/'payload/model')==p['model'],'inference mismatch')
        check_model(p['model'],max(0,i-1))
        write(work/'authorized.json',p)
    except Exception:
        (work/'failed').touch()
        raise


def main(action,last):
    check(action in ('check','run') and 0<=last<=N,'invalid stopping point')
    if action=='check':
        with tempfile.TemporaryDirectory(prefix='servo-unified-relay.') as tmp:
            stage(0,Path(tmp))
            authorize(0,Path(tmp),None)
        check(not Path(tmp).exists(),'scratch cleanup')
        print('Verified disposable payload and cleanup',tmp)
        return
    lease('recover')
    check(OWNER=='lease-fast' or (OWNER=='lease' and last>=SCALE_FROM),'wrong owner for run')
    i=ray.wait_for_round(ROOT)
    check(i>=SCALE_FROM,'missing previous checkpoint')
    if i:
        flush(i-1)
    pending=None
    while i <= last:
        if (LEDGER/'PAUSE').exists():
            commit(pending)
            write(JOB/'stop.json',dict(reason='paused',next=i,ledger=budget()))
            return
        folder=SPOOL/rnd_name(i)
        folder.mkdir(parents=True,exist_ok=True)
        flush(i)
        before=time.time()
        if not all((folder/f'{k}.sent').exists() for k in range(SHARDS)):
            b=budget()
            # Preflight quotes additionally gate every individual order.
            hosts=host_count(k for k in range(SHARDS) if not (folder/f'{k}.sent').exists())
            seconds=min(2400,int(b['remaining_usd']*3600/(hosts*.48))-610)
            if seconds<950:
                commit(pending)
                print('Stopped before provisioning for insufficient balance',b['remaining_usd'])
                write(JOB/'stop.json',dict(reason='balance',next=i,ledger=b))
                return
            # Concurrent local builds can briefly fill the filesystem. No
            # instance is rented while waiting for a safe transfer margin.
            if shutil.disk_usage(ROOT).free<=2**30:
                commit(pending)
                pending=None
                limit=time.monotonic()+900
                print(time.ctime(),'waiting for local transfer space before ordering',i)
                while shutil.disk_usage(ROOT).free<=2**30:
                    check(time.monotonic()<limit,'local disk floor')
                    if (LEDGER/'PAUSE').exists():
                        break
                    time.sleep(15)
                continue
            with tempfile.TemporaryDirectory(prefix='servo-unified-relay.') as tmp:
                work=Path(tmp)
                stage(i,work)
                with ThreadPoolExecutor(max_workers=1) as pipeline:
                    if pending:
                        wait_for_preparation(i)
                        if (LEDGER/'PAUSE').exists():
                            continue
                    ready=pipeline.submit(authorize,i,work,pending)
                    if pending is None:
                        ready.result()
                    print(time.ctime(),'requesting',hosts,'Spot machines for round',i,'available',b['remaining_usd'])
                    funding='balance' if OWNER=='lease-fast' else '20'
                    try:
                        subprocess.run([LEASE,'run',LEDGER,str(hosts),str(seconds),funding,'python3','-Bu',HERE/'driver.py'],
                                       cwd=work,check=True,env=dict(os.environ,TMPDIR=tmp,ROLLOUT_ROUND=str(i)))
                    finally:
                        ray_rollout.interrupt(work)
                    ready.result()
            check(not work.exists(),'wave cleanup')
            print('Verified wave cleanup',tmp)
            flush(i)
        else:
            commit(pending)
        end=max((folder/f'{k}.sent').stat().st_mtime for k in range(SHARDS))
        print(time.ctime(),'waiting for Raytracer round',i)
        b=budget()
        pending=dict(round=i,started=before,delivered=end,used_usd=b['used_usd'],remaining_usd=b['remaining_usd'])
        i+=1
    commit(pending)
    write(JOB/'stop.json',dict(reason='target',next=i,ledger=budget()))


if __name__=='__main__':
    with (ROOT/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],int(sys.argv[2]))
