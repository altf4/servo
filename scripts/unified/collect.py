"""Collect and verify an identical common supervision set. A sealed batch is restartable."""
import os
import shutil
import subprocess
import time
from pathlib import Path

from assets import Assets, check, load, sha, write
import pack


def space():
    free = min(shutil.disk_usage(x).free for x in ('/mnt/c','/tmp'))
    check(free > 30*2**30,'insufficient disk')
    return round(free/2**30,2)


def collect(player, control, model, dest, mode, n, rnd, domain, workers=48):
    check(mode in ('warmup','ppo'), 'unsupported collection')
    space()
    args = [player,'rl','unified-batch',control,model,dest,mode,workers,n,rnd,domain]
    subprocess.run(list(map(str,args)),check=True)
    stats=load(dest/'summary.json')
    protocol=load(dest/'protocol.json')
    check(protocol['binary']==sha(player) and protocol['manifest_sha256']==sha(model/'assets/manifest.json')
          and protocol['round']==rnd and protocol['domain']==domain and protocol['mode']==mode
          and protocol['temperature']==.5 and protocol['selection']=='sampled' and protocol['workers']==workers,
          'unexpected collection')
    check(min(stats['belief_rows']) and stats['leaf_rows'] and stats['visible_rows'], 'training labels missing')
    if mode == 'warmup':
        check(stats['starts']==n and stats['attempts']==0,'warmup')
    else:
        check(stats['accepted']==n and stats['completed'] and stats['split_counts']==[n//10]*10, 'ppo game count')
    return pack.pack(dest)


def run(study,out,allow_generation=True):
    begin=time.time()
    control=Path(os.environ['CONTROL'])
    player=out/'belief-search'
    common=study/'common'
    common.mkdir(exist_ok=True)
    m=Assets(control)
    if not (common/'generator/receipt.json').exists():
        m.generator(study/'generator',common/'generator')
    gen=load(common/'generator/receipt.json')
    check(sha(common/'generator/assets/weights.f32') == gen['files']['weights.f32'],'generator changed')
    reports=[]
    logs=[]
    seeds=set()
    for n in range(1,61):
        dest=common/f'batch-{n:02}'
        if not allow_generation:
            check((dest/'packed.json').exists(),'missing verified input')
        if not (dest/'packed.json').exists():
            if dest.exists():
                if (dest/'batch.json').exists():
                    pack.pack(dest)
                else:
                    dest.rename(dest.with_name(f'incomplete-{n}-{int(time.time())}'))
        if (dest/'packed.json').exists():
            r=pack.validate(dest)
        else:
            r=collect(player,control,common/'generator',dest,'warmup',1000,n,262612)
        proto=load(dest/'protocol.json')
        check(proto['manifest_sha256']==gen['manifest'] and proto['binary']==sha(player)
              and proto['domain']==262612 and proto['round']==n and proto['mode']=='warmup',
              'changed warmup protocol')
        schedule=load(dest/'schedule.json')
        batch_seeds={g['seed'] for g in schedule}
        check(len(batch_seeds)==500 and not seeds.intersection(batch_seeds), 'duplicate deal')
        seeds.update(batch_seeds)
        reports.append(r)
        s=load(dest/'summary.json')
        logs.append({k:s[k] for k in ('starts','accepted','belief_rows','visible_rows','leaf_rows')})
        totals={k:sum(row[k] for row in logs) for k in ('starts','accepted','visible_rows','leaf_rows')}
        totals.update(batches=n,belief_rows=[sum(row['belief_rows'][k] for row in logs) for k in range(2)],
                      data_gib=sum(sum(row['tapes'].values()) for row in reports)/2**30,
                      available_gib=space(),seconds=time.time()-begin)
        print('Verified',totals,flush=True)
        write(out/'progress.json',totals)
        if n==6:
            check(totals['accepted']>=4800 and min(totals['belief_rows'])>5000 and
                  totals['visible_rows']>60000 and totals['leaf_rows']>30000,'low completion or missing observations')
            check(totals['available_gib']>totals['data_gib']*19+40, 'disk projection fails')
            write(out/'coverage.json',totals)
            if os.environ.get('CHECKPOINT_ONLY')=='1':
                write(out/'finished.json',dict(**totals,checkpoint_only=True))
                return
    write(common/'index.json',dict(totals=totals,scale=pack.common_scale(reports).tolist(),
          generator=gen, batches=[{'batch':i+1,'digest':sha(common/f'batch-{i+1:02}'/'packed.json')}
                                  for i in range(len(reports))]))
    write(out/'finished.json',dict(**totals,index=sha(common/'index.json')))


if __name__ == '__main__':
    run(Path(os.environ['STUDY']),Path(os.environ['RESULTS']))
