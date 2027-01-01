"""Held-out measurements. Every row has a connected-match group, even across views."""
from pathlib import Path
import time

import numpy as np
import torch

import calibrate
import policy
import value
from assets import check, write, sha, load


@torch.no_grad()
def score_policy(model,human,corpus,limit=None):
    # Evaluate the fixed original holdout once. Development and final results
    # are separated by the connected group, never by individual decisions.
    by_capture=np.zeros((len(corpus.capture_split),4),np.float64)
    for j,shard in enumerate(human.parts['validation'][:limit]):
        with human._load(shard) as source:
            ids=np.load(human.base/shard['path']/'capture.npy',allow_pickle=False)
            check(np.all(corpus.capture_split[ids]>0),'holdout overlaps training')
            include=np.arange(len(ids)) if limit is None else np.flatnonzero(corpus.capture_split[ids]==1)
            for offset in range(0,len(include),256):
                ix=include[offset:offset+256]
                b=policy.Batch(source,ix,model.device)
                z=b.pad(policy.logits(model.p,b))
                correct=b.pad(b.prior,fill=0).bool()
                ce=torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~correct,-torch.inf),1)
                hit=correct.gather(1,z.argmax(1,keepdim=True)).flatten()
                w=b.weight
                stats=torch.stack([torch.ones_like(w),w,w*ce,w*hit],1)
                np.add.at(by_capture,ids[ix],stats.cpu().numpy())
    check(np.isfinite(by_capture).all(),'policy nonfinite')
    if not limit:
        check(int(by_capture[:,0].sum())==human.samples('validation'),'missing holdout decisions')
    return by_capture


def policy_metrics(by_capture):
    n,w,ce,hit=by_capture.sum(0)
    return dict(samples=int(n),weight=float(w),cross_entropy=float(ce/w),top1_accuracy=float(hit/w))


@torch.no_grad()
def learning_curve(m,human,corpus,roots):
    # This is a progress diagnostic, never used for early stopping.
    a=score_policy(m,human,corpus,limit=24)
    v=value.predict(m.p,m.arm,roots[:3],m.scale,8,limit=1024)
    b=m.reader.evaluate(m.p,m.arm,corpus.split('dev'),batch_size=96,limit=1024)
    return dict(policy=policy_metrics(a),value=value.metrics(v,1.),reader=b)


@torch.no_grad()
def final(m,human,corpus,roots,model,folder,temp,base,panel,groups,status):
    folder.mkdir(exist_ok=True)
    model_hash=sha(model/'receipt.json')
    sample=folder/'reader'
    def native_files():
        return {k:sha(sample/k) for k in ('report.json','paths.json','groups.json')}
    if (folder/'complete.json').exists():
        old=load(folder/'complete.json')
        check(old['model']==model_hash and old['table']==sha(folder/'test.npz') and
              old['native_files']==native_files() and groups==load(sample/'groups.json') and
              [Path(p).name for p in load(sample/'paths.json')]==[p.name for p in panel],
              'changed held-out result')
        return old
    start=time.time()
    status('held-out action scoring',arm=m.arm)
    scores=score_policy(m,human,corpus)
    all_policy=policy_metrics(scores)
    development=policy_metrics(scores[corpus.capture_split==1])
    test=policy_metrics(scores[corpus.capture_split==2])
    selected=np.flatnonzero(corpus.capture_split==2)
    check(len(selected)==15205,'wrong holdout fold')
    ids=np.unique(corpus.capture_group[selected])
    by_group=np.zeros((len(ids),17),np.float64)
    def pos(g):
        index=np.searchsorted(ids,g)
        check(np.array_equal(ids[index],g),'wrong group in test set')
        return index
    np.add.at(by_group[:,:4],pos(corpus.capture_group[selected]),scores[selected])
    status('held-out value scoring',arm=m.arm,policy=test)
    v=value.predict(m.p,m.arm,roots,m.scale,9)
    cap,full,y,z=v.T
    check(not full.any() and np.all(corpus.capture_split[cap.astype(int)]==2),'value evaluation split')
    z=z/temp
    p=1/(1+np.exp(np.clip(-z,-100,100)))
    nll=np.logaddexp(0.,z)-y*z
    np.add.at(by_group[:,4:8],pos(corpus.capture_group[cap.astype(int)]),
              np.column_stack([np.ones_like(y),(p-y)**2,(base-y)**2,nll]))
    values=value.metrics(v,temp)['visible']
    values.update(fit_base=base,fit_base_brier=float(np.square(base-y).mean()))
    status('held-out reader scoring',arm=m.arm,value=values)
    ds=corpus.split('test')
    for ix in ds.batches(128):
        _,metrics=m.reader._objective(m.p,m.arm,ds.batch(ix),None,False)
        np.add.at(by_group[:,8:],pos(ds.groups[ix]),np.column_stack((np.ones(len(ix)),metrics.cpu().numpy())))
    check(int(by_group[:,8].sum())==len(ds) and np.isfinite(by_group).all(),'reader counts')
    np.savez_compressed(folder/'test.npz',by_group=by_group,groups=ids)
    status('held-out native sampling',arm=m.arm,matches=len(panel))
    if sample.exists():
        sample.rename(folder/('reader-incomplete-'+str(time.time_ns())))
    native=calibrate.evaluate(model,panel,sample)
    write(sample/'groups.json',groups)
    s=by_group[:,9:].sum(0)
    summary=dict(model=model_hash,table=sha(folder/'test.npz'),native_files=native_files(),
                 groups=len(ids),policy=test,
                 all_validation=all_policy,dev_policy=development,value=values,reader=native['reader'],
                 uniform=native['uniform'],sampled=native['samples'],excluded=native['excluded'],
                 prefixes=len(ds),hand_nll=float(s[4]/s[6]),uniform_nll=float(s[5]/s[6]),
                 face=native['faces'],seconds=time.time()-start)
    write(folder/'complete.json',summary)
    status('imitation evaluation complete',arm=m.arm,**summary)
    return summary
