"""Reconcile each counted PPO round with the receiving learner and rental receipts."""
import csv
import json
from pathlib import Path
import sys

from series import DOMAIN, N, shard_count, rnd_name, step
from shards import check, load, sha


def audit(root):
    parent=root/'imitation/complete.json'
    previous=load(parent)
    check(sha(parent)=='7e03c9dfc088dfdb917c2ba4b3d9a004ffbe5e13a1fcc5acb37f3fc22b484cbe',
          'imitation export')
    ledger=load(root/'ledger/ledger.json')
    check((ledger['version']==1 and ledger['cap_usd']==20 and ledger['used_usd']<=20) or
          (ledger['version']==2 and ledger['cap_usd'] is None),'ledger version')
    waves={}
    for f in (root/'ledger').glob('wave-*/result.json'):
        result=load(f)
        after=load(f.parent/'after.json')
        check(result['id']==f.parent.name and 0<=result['disks_checked']<=5,'rental identity')
        check(after['instances']['total']==after['volumes']['total']==0
              and float(after['financials']['burn_rate_hourly'])==0,'rental release')
        if result['disks_checked']:
            check(load(f.parent/'disks.json')['checked']==result['disks_checked'],'disk cleanup')
        waves[result['id']]=result
    check(len(waves)==ledger['waves'],'missing lease receipts')
    paths=sorted((root/'receipts').glob('round-*/complete.json'))
    check(1<=len(paths)<=N+1,'no updates or too many rounds')
    config=load(paths[0])['config']
    check(not config['smoke'] and config['seed']==42 and config['branch']=='C'
          and config['domain']==DOMAIN and config['rounds']==N,'unexpected learner configuration')
    seen=set()
    rows=[]
    for i,path in enumerate(paths):
        x=load(path)
        d=x['input']
        check(path.parent.name==rnd_name(i) and x['arm']=='C' and x['round']==i
              and x['config']==config and x['parent']==sha(parent)
              and x['parent_digest']==previous['digest']
              and x['parent_manifest']==previous['player']['manifest'],'disconnected update')
        check(x['parity']['leaf_states']>0 and not x['parity']['fixture_only'],'real position parity')
        check(len(set(d['seeds']))==len(d['seeds']) and not seen.intersection(d['seeds']),'duplicate deals')
        seen.update(d['seeds'])
        epochs=x['update']['epochs']
        if i:
            check(x['initial_optimizer']==previous['optimizer'] and len(epochs)==2 and
                  d['signed_baseline']=='BSPPO002, 2*p-1' and min(d['search']['per_seat'])>0 and
                  (d['accepted'],d['fitting'],d['development'],d['holdout'])==(1000,800,100,100),
                  'wrong PPO data')
            check(x['update']['replay']['cpu_bit_exact_options']==x['update']['tapes']['options']
                  and all(e['policy']['samples']==d['decisions'] and e['kl']['accepted']
                          and e['kl']['max_kl']<=.5 and e['kl']['mean_kl']<=.02 for e in epochs),'policy audit')
        else:
            check(d['starts']==1000 and d['search']['attempts']==0 and x['skill'] and
                  len(epochs)==4 and x['optimizer']['steps']==0,'invalid warmup')
        folder=root/'deliveries'/rnd_name(i)
        deliveries=[]
        for j in range(shard_count(i)):
            receipt=load(folder/f'{j}.json')
            check(receipt['round']==i and receipt['mode']==step(i) and receipt['shard']==j
                  and receipt['domain']==DOMAIN and receipt['model']['manifest_sha256']==x['parent_manifest']
                  and receipt['wave'] in waves and waves[receipt['wave']]['disks_checked']>0
                  and (folder/f'{j}.sent').read_text()==receipt['sha256'],'incomplete delivery')
            deliveries.append(receipt)
        v=x['values']['holdout']
        row=dict(round=i,ppo_games=800*i,starts=d['starts'],accepted=d['accepted'],
                 fit=d['fitting'],dev=d['development'],holdout=d['holdout'],
                 decisions=d['decisions'],searches=d['search']['completed'],overrides=d['search']['overrides'],
                 visible_brier=v['visible']['brier'],complete_brier=v['complete']['brier'],
                 visible_ce=v['visible']['cross_entropy'],complete_ce=v['complete']['cross_entropy'],
                 value_temperature=x['temperature'],mean_kl=epochs[-1]['kl']['mean_kl'] if i else None,
                 max_kl=epochs[-1]['kl']['max_kl'] if i else None,
                 retries=sum(len(e.get('rejected',[])) for e in epochs),
                 learner_s=x['seconds'],gpu_peak_bytes=x['peak_cuda_bytes'],
                 transferred_bytes=sum(z['bytes'] for z in deliveries),
                 collection_s=max(r['received'] for r in deliveries)-min(r['started'] for r in deliveries),
                 checkpoint=x['checkpoint'],manifest=x['player']['manifest'])
        rows.append(row)
        previous=x
        parent=path
    return rows,ledger


def main(root):
    rows,ledger=audit(root)
    temp=root/'metrics.tmp'
    with temp.open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(root/'metrics.csv')
    ppo=rows[1:]
    print(json.dumps(dict(rounds=len(ppo),games=sum(r['fit'] for r in ppo),
        warmup_accepted=rows[0]['accepted'],ppo_starts=sum(r['starts'] for r in ppo),
        excluded=sum(r['dev']+r['holdout'] for r in ppo),decisions=sum(r['decisions'] for r in ppo),
        retries=sum(r['retries'] for r in ppo),rental_estimate=ledger['estimated_usd'],
        observed=ledger['observed_usd'],available=ledger['remaining_usd'],
        active=ledger['active'] is not None,manifest=rows[-1]['manifest'])))


if __name__=='__main__':
    main(Path(sys.argv[1]))
