"""Raytracer service. Only consume committed shard files, never run worker code."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

from assets import load, sha, write, check
from shards import unpack, model_identity, check_model
from series import DOMAIN, NAME, N, SHARDS, WORKERS, TOTAL, PLAN, INITIAL, SCALE_FROM, rnd_name, step, snapshot

HERE = Path(__file__).resolve().parent
JOB = Path(os.environ['RESULTS'])
ROOT = JOB.parent
RUN = ROOT/'training'
BATCHES = ROOT/'batches'
SCRATCH = Path(os.environ['TMPDIR'])
PLAYER = SCRATCH/'belief-search'
CONTROL = Path(os.environ['CONTROL'])
IMITATION = Path(os.environ['IMITATION'])


def status(phase, i, **extra):
    d = dict(phase=phase, next=i, job=JOB.name, time=time.time(), **extra)
    print(time.ctime(), d, flush=True)
    write(ROOT/'status.json', d)


def child(script, *args):
    subprocess.run([sys.executable, '-Bu', HERE/script, *map(str,args)],check=True)


def inputs(i):
    batch = BATCHES/rnd_name(i)
    meta = []
    for shard in range(SHARDS):
        archive = batch/f'{shard}.tgz'
        receipt = load(archive.with_suffix('.json'))
        check(receipt['round']==i and receipt['shard']==shard and receipt['mode']==step(i)
              and receipt['workers']==WORKERS[shard] and receipt['domain']==DOMAIN
              and receipt['bytes']==archive.stat().st_size and receipt['sha256']==sha(archive),
              'delivery mismatch')
        meta.append(receipt)
    return meta


def fit(i):
    check(min(shutil.disk_usage(p).free for p in ('/mnt/c',SCRATCH)) > 24*2**30,'disk floor')
    batch = BATCHES/rnd_name(i)
    before = time.time()
    status('validating',i)
    meta = inputs(i)
    parent = snapshot(RUN,IMITATION,i)
    ident = model_identity(parent)
    check_model(ident,max(0,i-1))
    check(all(m['model']==ident for m in meta),'unexpected rollout model')
    with tempfile.TemporaryDirectory(prefix='round-',dir=SCRATCH) as tmp:
        inbox, merged = Path(tmp)/'input', Path(tmp)/'merged'
        inbox.mkdir()
        for shard in range(SHARDS):
            unpack(batch/f'{shard}.tgz',inbox/str(shard),step(i))
            if i:
                child('repack.py','unpack',inbox/str(shard),'--workers',8)
        child('merge.py',step(i),PLAYER,CONTROL,parent,merged,i,DOMAIN,SHARDS,inbox,TOTAL)
        accepted = load(merged/'summary.json')
        check(i==0 or accepted['accepted']==TOTAL,'short PPO batch')
        check(accepted['starts']-accepted['finished']<=TOTAL//10,'over 10% failed starts')
        # Retain the exact merged receipts alongside the compressed, replayable originals.
        record = batch/('audit-'+JOB.name)
        record.mkdir()
        for path in merged.iterdir():
            if path.is_file() and path.suffix in ('.json','.jsonl'):
                shutil.copyfile(path,record/path.name)
        status('training',i,accepted=accepted['accepted'],starts=accepted['starts'],
               validation_seconds=round(time.time()-before,1))
        child('learner.py','--imitation',IMITATION,'--run',RUN,'--batch',merged,'--round',i,
              '--domain',DOMAIN,'--player',PLAYER,'--packed-sha',sha(merged/'packed.json'))
        folder = RUN/rnd_name(i)
        check((folder/'complete.json').is_file(),'missing learner receipt')
        check_model(model_identity(folder/'model'),i)
        write(record/'commit.json',dict(start=before,end=time.time(),receipt=sha(folder/'complete.json')))
    check(not Path(tmp).exists(),'staging cleanup failed')


def serve():
    check(ROOT.name==NAME and sha(PLAYER)==PLAN['player'],'unexpected deployment')
    RUN.mkdir(exist_ok=True)
    BATCHES.mkdir(exist_ok=True)
    with (ROOT/'receiver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(load(ROOT/'plan.json')==INITIAL,'missing or changed initial plan')
        data = ROOT/'plan-v2.json'
        if data.exists():
            check(load(data)==PLAN,'changed series')
        else:
            write(data,PLAN)
        import torch, learner, merge
        check(torch.cuda.is_available() and '4090' in torch.cuda.get_device_name(),'expected RTX 4090')
        learner.imitation(IMITATION,PLAYER)
        print('Ready on',torch.cuda.get_device_name(),torch.__version__)
        i = 0
        while i<=N and (RUN/rnd_name(i)/'complete.json').is_file():
            i+=1
        check(i>=SCALE_FROM,'expected committed round five before scaling')
        if i:
            check_model(model_identity(snapshot(RUN,IMITATION,i)),i-1)
        while i<=N:
            batch = BATCHES/rnd_name(i)
            batch.mkdir(exist_ok=True)
            status('collecting',i)
            start = time.time()
            while not all((batch/f'{k}.json').is_file() for k in range(SHARDS)):
                if (ROOT/'PAUSE').exists() or time.time()-start>5400:
                    status('idle',i)
                    return
                time.sleep(1)
            if (ROOT/'PAUSE').exists():
                status('idle',i)
                return
            fit(i)
            i+=1
        status('completed',i,training_games=800*N)


if __name__=='__main__':
    try:
        serve()
    except Exception:
        traceback.print_exc()
        last = load(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
        status('failed',last.get('next',0))
        raise
