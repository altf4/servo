"""Matched joint training. A single Adam step owns every distinct parameter."""
import copy
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import policy
import trunk
import value
from assets import check, sha


# Per contributing batch, after independently averaging each task.
SETTINGS = dict(seed=42, epochs=10, rounds=0, policy_batch=256, lr=.0003,
                ppo_lr=.000003, ppo_aux_lr=.00006, ppo_batch=512, ppo_epochs=2,
                grad_clip=1., value_interval=4, per_view=320, belief_interval=12,
                histories=96, human_histories=128, value_weight=.25, belief_weight=.03)


def fresh(arm, assets, reader):
    p = {}
    policy.init_policy(p,assets.tables,reader.device)
    trunk.init_graph(p,arm,reader.device)
    reader.init(p,arm)
    check(len({v.data_ptr() for v in p.values()})==len(p),'unintended parameter aliases')
    return p


def digest(p):
    h = hashlib.sha256()
    for k,v in sorted(p.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def paths(roots, suffix, split=None):
    from assets import load
    for root in roots:
        games = load(root/'batch.json')['games']
        for g in games:
            if g['split']<8 if split is None else g['split']==split:
                yield Path(g['path']).with_suffix('.'+suffix)


def grads(arm,p,losses):
    # Measure derivatives before task weighting. Compare tied coordinates in C
    # and their independently stored counterparts in B.
    vecs,report = {},{}
    for name,l in losses.items():
        d = dict(zip(p,torch.autograd.grad(l,tuple(p.values()),retain_graph=True,allow_unused=True)))
        target = 'actor.' if name=='actor' or arm=='C' else name+'.trunk.'
        def vector(prefix):
            keys = [prefix+k for k in trunk.CORE]
            return torch.cat([d[k].flatten() if d.get(k) is not None else
                              torch.zeros_like(p['actor.'+n]).flatten() for n,k in zip(trunk.CORE,keys)])
        v = vector(target)
        vecs[name] = v
        report[name] = dict(norm=float(torch.stack([x.norm() for x in d.values() if x is not None]).norm()),
                            trunk=float(v.norm()),table=float(d[policy.IDENTITY].norm()))
        for prefix in ['actor.','value.trunk.','reader.trunk.']:
            if prefix != target:
                check(all(d.get(prefix+k) is None for k in trunk.CORE),'gradient on unrelated encoder')
    report['cosine'] = {k+'_'+j:float(F.cosine_similarity(x,y,dim=0))
                        for k,x in vecs.items() for j,y in vecs.items()
                        if k<j and report[k]['trunk'] and report[j]['trunk']}
    return report


def histories(dataset,n,size,rng):
    done = 0
    while done < n:
        for ids in dataset.batches(size,int(rng.integers(2**31))):
            yield dataset.batch(ids)
            done+=1
            if done==n:
                break


class Model:
    def __init__(self, arm, assets, reader, scale):
        self.arm, self.assets, self.reader = arm,assets,reader
        self.device = reader.device
        self.scale = torch.tensor(scale,dtype=torch.float32,device=self.device)
        self.p = fresh(arm,assets,reader)
        self.initial = dict(digest=digest(self.p),unique_parameters=sum(v.numel() for v in self.p.values()),
                            actor=digest({k:self.p[k] for k in policy.POLICY_KEYS}),
                            encoder=sum(self.p['actor.'+k].numel() for k in trunk.CORE))
        self.optimizer(False)

    def optimizer(self, rl):
        actor = [v for k,v in self.p.items() if k in policy.POLICY_KEYS or '.trunk.' in k]
        aux = [v for k,v in self.p.items() if k not in policy.POLICY_KEYS and '.trunk.' not in k]
        self.opt = torch.optim.Adam([dict(params=actor,lr=SETTINGS['ppo_lr' if rl else 'lr']),
                                     dict(params=aux,lr=SETTINGS['ppo_aux_lr' if rl else 'lr'])],
                                    fused=self.device.type=='cuda')

    def snapshot(self):
        return dict(arm=self.arm, seed=42, params=self.p, optimizer=self.opt.state_dict(),
                    scale=self.scale, init=self.initial, settings=SETTINGS)

    def restore(self,state):
        check(state['arm']==self.arm and self.initial==state['init'] and state['settings']==SETTINGS
              and torch.equal(self.scale,state['scale'].to(self.device))
              and list(state['params'])==list(self.p),'inconsistent training checkpoint')
        with torch.no_grad():
            for k,v in self.p.items():
                v.copy_(state['params'][k])
        self.opt.load_state_dict(state['optimizer'])
        self.opt.zero_grad(set_to_none=True)

    def save(self,path):
        tmp=path.with_suffix('.part')
        torch.save(self.snapshot(),tmp)
        tmp.replace(path)
        return sha(path)

    def load(self,path,expected):
        check(sha(path)==expected,'checkpoint changed')
        self.restore(torch.load(path,map_location='cpu',weights_only=True))

    @torch.no_grad()
    def export(self,path,rnd,temp=1.,corrections=None):
        p = self.p
        weights = {k:p[k].cpu().numpy() for k in policy.POLICY_KEYS}
        weights[policy.IDENTITY] = weights[policy.IDENTITY][:18264]
        weights.update(self.reader.export(p,self.arm))
        return self.assets.export(path, weights, value.export(p,self.arm,self.scale,temp),
                                  self.arm,rnd,corrections or [[0.,0.]]*6,trunk.graph_file(p,self.arm))

    def epoch(self, source, roots, ds, epoch, rnd=0, max_shards=None, progress=None, prefetch=False):
        start = last = time.monotonic()
        p,arm,device = self.p,self.arm,self.device
        cfg = SETTINGS
        seed = 42+1000*rnd+epoch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if rnd:
            n = math.ceil(source.n/cfg['ppo_batch'])
            batches = source.batches(seed,device,cfg['ppo_batch'])
            objective,metrics=source.loss,policy.ppo_metrics
        else:
            n = source.steps('training',cfg['policy_batch'],max_shards)
            batches = source.batches('training',epoch,device,cfg['policy_batch'],max_shards)
            objective,metrics=policy.bc_loss,policy.bc_metrics
        # PPO has fewer updates per epoch. Approximately cover the two auxiliary
        # streams once per epoch, independent of the number of proposals.
        if rnd:
            vi,bi=1,1
            nv=math.ceil(sum(np.count_nonzero(np.load(root/'packed/info.npy')[:,4]<8)
                             for root in roots)/(n*2))
            nb=math.ceil(len(ds)/n)
        else:
            vi,bi,nv,nb=map(cfg.get,('value_interval','belief_interval','per_view','histories'))
        human=hasattr(ds,'corpus') and not rnd
        if human:
            nb=cfg['human_histories']
            count=math.ceil(len(ds)/nb)
            if max_shards:
                count=min(count,max(1,n//2))
            check(count<=n,'more reader than action updates')
            bsteps={int(j*n//count) for j in range(count)}
            vsrc=value.human_batches(roots,device,seed,math.ceil(n/vi))
        else:
            bsteps=set(range(0,n,bi))
            vsrc=value.batches(roots,device,seed,math.ceil(n/vi),nv)
        if prefetch:
            from belief import HistoryInputs
            check(human and device.type=='cuda','prefetch only applies to human GPU training')
            inputs=HistoryInputs(self.reader,arm,ds,nb,bsteps,seed,int(rng.integers(2**31)))
            bsrc=iter(inputs.loader())
        else:
            bsrc=histories(ds,len(bsteps),nb,rng)
        last_joint=max(i for i in bsteps if i%vi==0)
        a_sum=v_sum=b_sum=grad_sum=0
        obs=values=0
        alignment=[]
        supply=auxiliary=pending=0.
        def synchronize():
            if device.type=='cuda':
                torch.cuda.synchronize(device)
        synchronize()
        begin=time.time()
        def current():
            return dict(arm=arm, round=rnd, epoch=epoch, steps=i+1, budget=n,
                        policy=metrics(a_sum), histories=obs, value_per_view=values,
                        value_ce=(v_sum/values).tolist(), belief_loss=float(b_sum/obs),
                        grad_norm=float(grad_sum/(i+1)), seconds=time.monotonic()-start,
                        policy_input_seconds=supply,aux_input_seconds=auxiliary,
                        cuda_drain_seconds=pending,started=begin,ended=time.time(),
                        prefetch=prefetch,learning_rates=[g['lr'] for g in self.opt.param_groups])
        before=time.monotonic()
        for i,b in enumerate(batches):
            supply+=time.monotonic()-before
            self.opt.zero_grad(set_to_none=True)
            a,stats=objective(p,b)
            losses={'actor':a}
            loss=a
            a_sum=a_sum+stats
            if i%vi==0:
                prep=time.monotonic()
                batch=next(vsrc)
                auxiliary+=time.monotonic()-prep
                v,x=value.loss(p,arm,batch,self.scale,1 if human else 2)
                losses['value']=v
                loss=loss+cfg['value_weight']*v
                seen=len(batch[1]) if human else nv
                v_sum=v_sum+x.double()*seen
                values+=seen
            if i in bsteps:
                prep=time.monotonic()
                if prefetch:
                    packed={k:x.to(device,non_blocking=True) for k,x in next(bsrc).items()}
                    seen=packed['events'].shape[0]
                    auxiliary+=time.monotonic()-prep
                    r=self.reader.prepared_loss(p,arm,packed)
                else:
                    rows=next(bsrc)
                    seen=len(rows)
                    auxiliary+=time.monotonic()-prep
                    r,_=self.reader.loss(p,arm,rows,seed=seed*100000+i)
                losses['reader']=r
                obs+=seen
                loss=loss+cfg['belief_weight']*r
                b_sum=b_sum+r.detach().double()*seen
            if len(losses)==3 and i in (0,last_joint):
                alignment.append(dict(step=i,**grads(arm,p,losses)))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(p.values()),cfg['grad_clip'])
            grad_sum=grad_sum+norm.double()
            self.opt.step()
            if (i+1)%128==0 or i+1==n:
                wait=time.monotonic()
                synchronize()
                pending+=time.monotonic()-wait
            if progress and time.monotonic()-last>=60:
                progress(current())
                last=time.monotonic()
            before=time.monotonic()
        if prefetch:
            check(next(bsrc,None) is None,'extra reader batches')
        info=current()
        if human and max_shards is None:
            check(obs==len(ds),'incomplete reader epoch')
        check(i+1==n and math.isfinite(info['grad_norm']) and
              info['policy']['samples']==(source.n if rnd else source.samples('training',max_shards)),
              'incomplete epoch or nonfinite gradient')
        check(p[policy.IDENTITY][0].detach().count_nonzero().item()==0, 'padding trained')
        return dict(**info,gradients=alignment)

    def improve(self, source, roots, ds, epoch, rnd, progress=None, exercise_retry=False):
        # Epoch-local seeds re-create identical batches and dropout after a rollback.
        backup=copy.deepcopy(self.snapshot())
        retries=[]
        for attempt in range(12):
            if attempt:
                self.restore(copy.deepcopy(backup))
                for group in self.opt.param_groups:
                    group['lr'] *= .5**attempt
            stats=self.epoch(source,roots,ds,epoch,rnd,progress=progress)
            kl=source.check(self.p)
            print('KL',self.arm,rnd,epoch,attempt,kl,flush=True)
            if kl['accepted'] and not (exercise_retry and attempt==0):
                return dict(**stats,kl=kl,rejected=retries)
            retries.append(dict(**stats,kl=kl,exercise=exercise_retry and attempt==0))
        self.restore(backup)
        raise RuntimeError('KL fence exhausted')
