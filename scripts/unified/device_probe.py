"""Disposable policy-only timing probe. No checkpoints or game generation."""
from pathlib import Path
import os
import subprocess
import sys
import time
import torch

from assets import load,write,check,sha
import policy
import train

OUT=Path(os.environ['RESULTS'])
SHARDS=48


def worker(tag):
    device='cuda'
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data=policy.Human(Path(os.environ['BENCH'])/load('corpus.json')['dataset'])
    tables=load(Path(os.environ['CONTROL'])/'assets/tables.json')
    p={}
    policy.init_policy(p,tables,device)
    opt=torch.optim.Adam(p.values(),lr=.0003,fused=True)
    prep=drain=0.
    stats=0
    begin=time.time()
    before=begin
    for i,b in enumerate(data.batches('training',1,device,max_shards=SHARDS)):
        prep+=time.time()-before
        if i==0:
            parity=policy.verify_human(p,b)
        opt.zero_grad(set_to_none=True)
        loss,metrics=policy.bc_loss(p,b)
        stats=stats+metrics
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.values()),1.)
        opt.step()
        if i%128==127:
            t=time.time()
            torch.cuda.synchronize()
            drain+=time.time()-t
        before=time.time()
    torch.cuda.synchronize()
    end=time.time()
    results=dict(tag=tag,start=begin,end=end,seconds=end-begin,steps=i+1,input_seconds=prep,
                 cuda_drain_seconds=drain,peak=torch.cuda.max_memory_allocated(),digest=train.digest(p),
                 initial=parity,**policy.bc_metrics(stats))
    check(results['samples']==data.samples('training',SHARDS),'incorrect budget')
    print(results,flush=True)
    write(OUT/(tag+'.json'),results)


def measure():
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    groups=[['one'],list('ABC')]
    for tags in groups:
        processes=[subprocess.Popen([sys.executable,'-Bu',__file__,tag]) for tag in tags]
        rc=[p.wait() for p in processes]
        check(all(code==0 for code in rc),'policy probe failed')
    runs=[load(OUT/(tag+'.json')) for tag in ['one','A','B','C']]
    t=max(r['end'] for r in runs[1:])-min(r['start'] for r in runs[1:])
    throughput=3*runs[0]['samples']/t
    summary=dict(probe='same short policy run once alone, three simultaneous replicas',
                 solo=runs[0]['samples']/runs[0]['seconds'],parallel=throughput,
                 speedup=3*runs[0]['seconds']/t,equal_weights=len({r['digest'] for r in runs})==1)
    print(summary,flush=True)
    write(OUT/'finished.json',summary)


if __name__=='__main__':
    if len(sys.argv)==2:
        worker(sys.argv[1])
    else:
        measure()
