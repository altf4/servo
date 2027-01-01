"""Raytracer experiment coordinator. Inputs are immutable, checkpoints are atomic."""
import argparse
import gc
import tempfile
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

from assets import Assets, check, load, sha, write
import belief
import calibrate
import human_belief
import human_eval
import pack
import policy
import train
import value
import verify
import parallel


CONTROL=Path(os.environ['CONTROL'])
STUDY=Path(os.environ['STUDY'])
OUT=Path(os.environ['RESULTS'])
PLAYER=OUT/'belief-search'
WORK=Path(os.environ['TMPDIR'])
VALUES=STUDY/'human-values'
VALUE_INDEX_SHA='37ad1bac8f71efcf287b08753e244da351dafc6135446c1eb10658a3122191a4'
PILOT_SHARDS=24
CFG=train.SETTINGS


def status(event,**info):
    receipt=dict(event=event,time=time.time(),**info)
    print(json.dumps(receipt,allow_nan=False)[:1300],flush=True)
    suffix='-'+os.environ['BC_ARM'] if 'BC_ARM' in os.environ else ''
    write(OUT/f'progress{suffix}.json',receipt)
    with (OUT/f'history{suffix}.jsonl').open('a') as f:
        print(json.dumps(receipt,allow_nan=False),file=f)


def reset_partial(folder):
    if folder.exists():
        folder.rename(folder.with_name(folder.name+'-incomplete-'+str(time.time_ns())))
    folder.mkdir(parents=True)



def values_index(probe,corpus):
    if probe:
        names=['batch-01']
        sealed={}
    else:
        check(sha(VALUES/'index.json')==VALUE_INDEX_SHA,'human value ledger changed')
        doc=load(VALUES/'index.json')
        names=doc['batches']
        sealed=doc['digests']
        check(names==[f'batch-{i:02}' for i in range(1,148)],'missing human projection batches')
    roots=[VALUES/name for name in names]
    records=[]
    n=0
    total=0.
    coverage=[0,0,0]
    for root in roots:
        meta=root/'packed.json'
        if not probe:
            check(sha(meta)==sealed[root.name],'changed human projections')
        item=load(meta)
        for k in ('x','ids','counts','info'):
            check(sha(root/'packed'/(k+'.npy'))==item['digests'][k],'value input changed')
        info=np.load(root/'packed/info.npy',allow_pickle=False)
        c=info[:,0].astype(int)
        check(len(info)==item['rows'] and np.isin(info[:,5],[-1,0,1]).all()
              and np.all((c>=0)&(c<len(corpus.capture_split)))
              and not info[:,3].any() and
              np.array_equal(info[:,4],np.choose(corpus.capture_split[c],[0,8,9])),
              'mismatched human outcome split')
        fit=info[info[:,4]==0,5]
        total+=float(((fit+1)/2).sum())
        n+=len(fit)
        check(item['n']==2*len(fit),'scale split')
        for i,j in enumerate([0,8,9]):
            coverage[i]+=int(np.count_nonzero(info[:,4]==j))
        records.append(item)
    check(n>0 and min(coverage)>0,'incomplete outcome data')
    return roots,dict(base=total/n,rows=coverage,index=None if probe else VALUE_INDEX_SHA,
                      scale=pack.common_scale(records).tolist(),
                      digests={p.name:sha(p/'packed.json') for p in roots})


def initialize(probe,root,human,base,reader,corpus):
    roots,values=values_index(probe,corpus)
    ds=corpus.split('train')
    models={a:train.Model(a,base,reader,values['scale']) for a in 'ABC'}
    proof=verify.starting(models,human,roots,ds)
    locked=dict(version=2,mode='human imitation only',settings=CFG,values=values,
                dataset=policy.DATASET_SHA,reader=corpus.audit,histories=ds.raw_sha256,
                player=sha(PLAYER),libpolicy=sha(os.environ['LIBPOLICY']),
                training={s:sha(s) for s in ['trunk.py','belief.py','train.py','policy.py','value.py',
                          'belief_reference.py','assets.py','human_belief.py','calibrate.py',
                          'verify.py','human_eval.py','pack.py']},
                starting=proof)
    if (root/'lock.json').exists():
        check(locked==load(root/'lock.json'),'changed resume protocol')
    else:
        write(root/'lock.json',locked)
    status('initialized',identical=proof['identical_BC'],lock=sha(root/'lock.json'),
           value_rows=values['rows'],reader_rows=len(ds),human=human.samples('training'))
    return roots,ds,models


def progress(info):
    status('training',**info,cuda_allocated=torch.cuda.memory_allocated(),
           cuda_reserved=torch.cuda.memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
           peak_reserved=torch.cuda.max_memory_reserved(),
           allocation_retries=torch.cuda.memory_stats()['num_alloc_retries'])


def bc(m,root,roots,ds,human,probe):
    arm=m.arm
    folder=root/arm
    folder.mkdir(exist_ok=True)
    total=1 if probe else CFG['epochs']
    if 'BC_ARM' in os.environ:
        through=int(os.environ['BC_THROUGH'])
        check(1<=through<=total,'invalid worker epoch')
        total=through
    limit=PILOT_SHARDS if probe else None
    lock=sha(root/'lock.json')
    expected=load(root/'lock.json')['values']['rows'][0]
    for epoch in range(1,total+1):
        epoch_dir=folder/f'epoch-{epoch:02}'
        receipt=epoch_dir/'complete.json'
        if receipt.is_file():
            r=load(receipt)
            check(r['epoch']==epoch and r['arm']==arm and r['lock']==lock,'bad resume')
            m.load(epoch_dir/'state.pt',r['checkpoint'])
            status('restored supervised epoch',arm=arm,epoch=epoch)
            continue
        reset_partial(epoch_dir)
        torch.cuda.reset_peak_memory_stats()
        free=min(shutil.disk_usage(k).free for k in (root,'/mnt/c'))/2**30
        check(free>20,'insufficient disk')
        status('supervised start',arm=arm,epoch=epoch,free_gib=free)
        info=m.epoch(human,roots,ds,epoch,max_shards=limit,progress=progress,
                     prefetch=os.environ.get('PREFETCH')=='1' and 'BC_ARM' in os.environ)
        check(info['value_per_view']==expected,'incomplete supervised value sweep')
        info.update(lock=lock,checkpoint=m.save(epoch_dir/'state.pt'),
                    peak_device_memory=torch.cuda.max_memory_allocated(),digest=train.digest(m.p))
        if epoch==1 and arm!='A':
            q=info['gradients'][0]
            check(all(q[x]['trunk']>0 for x in ('actor','reader','value')),'blocked trunk')
        info['development']=human_eval.learning_curve(m,human,ds.corpus,roots)
        write(receipt,info)
        status('supervised complete',**{k:v for k,v in info.items() if k!='gradients'})


def recover(m,folder,probe):
    last=folder/('epoch-01' if probe else f"epoch-{CFG['epochs']:02}")
    receipt=load(last/'complete.json')
    m.load(last/'state.pt',receipt['checkpoint'])
    check(train.digest(m.p)==receipt['digest'],'saved and reloaded weights differ')
    return receipt


def calibrate_model(m,folder,roots,ds,panel,probe):
    final=folder/'round-00'
    if (final/'complete.json').is_file():
        info=load(final/'complete.json')
        check(info['digest']==train.digest(m.p),'exported checkpoint changed')
        check(info['player']==load(final/'model/receipt.json') and
              info['player']['manifest']==sha(final/'model/assets/manifest.json'),
              'export manifest changed')
        for name,h in info['player']['files'].items():
            check(sha(final/'model/assets'/name)==h,'model file changed')
        check(sha(final/'model/outcome-v1/sampled.json')==info['player']['value'],'wrong value')
        return info
    reset_partial(final)
    v=value.predict(m.p,m.arm,roots,m.scale,8)
    temp=value.temperature(v)
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        raw=Path(td)/'raw'
        m.export(raw,0,temp)
        corrections=calibrate.fit(raw,panel,final/'calibration')
    dest=final/'model'
    player=m.export(dest,0,temp,corrections)
    parity=verify.parity(PLAYER,m,dest,roots,ds,temp)
    info=dict(arm=m.arm,round=0,digest=train.digest(m.p),temperature=temp,values=value.metrics(v,temp),
              corrections=corrections,player=player,parity=parity)
    write(final/'complete.json',info)
    status('imitation export',arm=m.arm,values=info['values'],parity=parity)
    return info


def run(probe,root,concurrent):
    torch.set_num_threads(1)
    # The caching allocator retains blocks for many different graph and GRU
    # shapes. Bound each worker's pool before WSL starts evicting GPU pages.
    if 'BC_ARM' in os.environ:
        torch.cuda.set_per_process_memory_fraction(0.17)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    status('device',torch=torch.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(),
           cuda=torch.version.cuda,probe=probe,root=str(root),inputs=sha(OUT/'inputs.sha256'))
    start=time.time()
    base=Assets(CONTROL)
    bench=Path(os.environ['BENCH'])
    human=policy.Human(bench/load('corpus.json')['dataset'])
    corpus=human_belief.Corpus(bench)
    reader=belief.Reader(CONTROL)
    if 'BC_ARM' in os.environ:
        root=Path(os.environ['BC_ROOT'])
        arm=os.environ['BC_ARM']
        check(arm in ('A','B','C'),'bad arm')
        locked=load(root/'lock.json')
        roots=[VALUES/k for k in locked['values']['digests']]
        m=train.Model(arm,base,reader,locked['values']['scale'])
        check(m.initial['digest']==locked['starting']['arms'][arm]['digest'],'child initialization')
        ds=corpus.split('train')
        check(ds.raw_sha256==locked['histories'],'different training data')
        bc(m,root,roots,ds,human,probe)
        if probe:
            # Exercise the largest recurrent history batch outside the timer.
            ix=np.argsort(ds.lengths,kind='stable')[-CFG['human_histories']:]
            m.opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            loss,_=m.reader.loss(m.p,arm,ds.batch(ix),seed=42)
            loss.backward()
            check(torch.isfinite(loss).item(),'long history loss')
            status('long history check',arm=arm,batch=len(ix),events=int(ds.lengths[ix[-1]]),
                   peak_bytes=torch.cuda.max_memory_allocated())
            m.opt.zero_grad(set_to_none=True)
        ds.close()
        return
    roots,ds,models=initialize(probe,root,human,base,reader,corpus)
    if probe or not concurrent:
        for m in models.values():
            bc(m,root,roots,ds,human,probe)
    if probe or concurrent:
        gc.collect()
        torch.cuda.empty_cache()
        dest=root
        if probe:
            dest=WORK/'concurrent'
            dest.mkdir()
            shutil.copyfile(root/'lock.json',dest/'lock.json')
        # Release the workers' host-side caches at each epoch boundary.
        # The next workers restore the saved optimizer and per-epoch seeds.
        for epoch in range(1,(1 if probe else CFG['epochs'])+1):
            receipts=[dest/a/f'epoch-{epoch:02}'/'complete.json' for a in 'ABC']
            if all(p.is_file() for p in receipts):
                continue
            status('starting concurrent training',epoch=epoch)
            parallel.launch(dest,probe,status,epoch)
            check(all(p.is_file() for p in receipts),'missing worker checkpoint')
        if probe:
            perf=parallel.compare(root,dest,OUT)
            status('parallel benchmark',speedup=perf['speedup'],exact=perf['equal_weights'])
            check(perf['equal_weights'],'different weights between serial and concurrent pilots')
    for arm,m in models.items():
        recover(m,root/arm,probe)
        batch=next(human.batches('training',1,m.device,max_shards=1))
        status('final policy parity',arm=arm,**policy.verify_human(m.p,batch))
        del batch
    dev=corpus.split('dev')
    dev_panel=dev.panel(WORK/'calibration-panel',48 if probe else 2000)
    val_panel=dev.panel(WORK/'dev-panel',32 if probe else 1000,offset=len(dev_panel))
    for arm,m in models.items():
        folder=root/arm
        result=calibrate_model(m,folder,roots,ds,dev_panel,probe)
        sample=folder/'round-00/development'
        marker=sample/'complete.json'
        if marker.exists():
            expected=load(marker)
            check(expected['digest']==result['digest'] and
                  expected['inputs']==sha(sample/'paths.json') and
                  expected['scores']==sha(sample/'report.json') and
                  [Path(p).name for p in load(sample/'paths.json')]==[p.name for p in val_panel],
                  'development panel changed')
        else:
            if sample.exists():
                sample.rename(folder/('partial-dev-'+str(time.time_ns())))
            scores=calibrate.evaluate(folder/'round-00/model',val_panel,sample)
            write(marker,dict(digest=result['digest'],inputs=sha(sample/'paths.json'),
                              scores=sha(sample/'report.json')))
            status('native development',arm=arm,reader=scores['reader'],uniform=scores['uniform'])
    ds.close()
    if not probe:
        test=corpus.split('test')
        panel=test.panel(WORK/'test-panel',2500)
        lock=load(root/'lock.json')
        for arm,m in models.items():
            folder=root/arm
            release=folder/'round-00'
            human_eval.final(m,human,corpus,roots,release/'model',folder/'evaluation',
                             load(release/'complete.json')['temperature'],lock['values']['base'],
                             panel,test.panel_groups,status)
    if probe:
        for path in root.rglob('*.json'):
            if path.name in ('complete.json','lock.json','receipt.json','report.json'):
                dest=OUT/'pilot'/path.relative_to(root)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,dest)
    # This intentionally terminates at imitation. No game generation or PPO launcher.
    status('imitation complete',seconds=time.time()-start,probe=probe)
    write(OUT/'finished.json',dict(seconds=time.time()-start,root=str(root),rounds=0,
          epochs=1 if probe else CFG['epochs'],lock=sha(root/'lock.json'),probe=probe))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['probe','train'])
    parser.add_argument('--concurrent',action='store_true')
    parser.add_argument('--prefetch',action='store_true',help='prefetch reader batches in concurrent workers')
    opt=parser.parse_args()
    probe=opt.mode=='probe'
    if opt.prefetch:
        check(opt.concurrent or probe,'prefetch needs concurrent workers')
        os.environ['PREFETCH']='1'
    working=WORK/'disposable' if probe else STUDY/'imitation'
    working.mkdir(exist_ok=True)
    run(probe,working,opt.concurrent)
