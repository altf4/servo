"""Two views of one value function. Resolve card identities at each gradient step."""
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

import policy
import trunk
from assets import blank_value, check, load


class Shard:
    def __init__(self, root, device, split=None):
        def read(k):
            return np.load(root/'packed'/(k+'.npy'), mmap_mode='r', allow_pickle=False)
        info = read('info')
        keep = info[:,4]<8 if split is None else info[:,4]==split
        self.info = info[keep]
        self.device = device
        self.static = torch.as_tensor(read('x')[keep],device=device)
        self.score = torch.tensor((self.info[:,5]+1)*.5,dtype=torch.float32,device=device)
        # Compact sparse lists, padded only up to the largest total visible card count.
        counts = read('counts')
        lengths = counts.sum(1,dtype=np.int64)
        starts = lengths.cumsum()-lengths
        n = lengths[keep]
        width = max(1,int(n.max(initial=0)))
        row = np.repeat(np.arange(len(n)),n)
        col = np.arange(len(row)) - (n.cumsum()-n)[row]
        pairs = np.zeros((2,len(n),width),np.int32)
        pairs[0,row,col] = read('ids')[starts[keep][row]+col]
        pairs[1,row,col] = np.repeat(np.tile(np.arange(6),len(n)), counts[keep].ravel())
        self.ids, self.zone = torch.as_tensor(pairs,device=device).unbind()

    def inputs(self, p, ix):
        idx = torch.as_tensor(ix,device=self.device,dtype=torch.long)
        s = self.static.index_select(0,idx)
        ids = self.ids.index_select(0,idx).long()
        # Derive the zone sum from the SAME table the policy and reader see.
        emb = p[policy.IDENTITY].index_select(0, ids.flatten()).view(*ids.shape,16)
        zone = self.zone.index_select(0,idx).long().unsqueeze(-1)
        features = emb.new_zeros((len(ix),6,16))
        features.scatter_add_(1,zone.expand_as(emb),emb*(ids != 0).unsqueeze(-1))
        b, st, h = features.view(len(ix),2,3,16).clamp(-100.,250.).unbind(2)
        x = torch.cat((s[:,:,:88], b, s[:,:,88:112], st, s[:,:,112:136], h, s[:,:,136:]),dim=2)
        return x,self.score.index_select(0,idx)

    def batches(self, steps, per_view, rng):
        def sample(v):
            sel = np.flatnonzero(self.info[:,3]==v)
            check(len(sel),'empty value stream')
            n = steps*per_view
            take = np.concatenate([rng.permutation(sel) for _ in range((n+len(sel)-1)//len(sel))])
            return take[:n].reshape(steps,per_view)
        for ix in np.concatenate([sample(0),sample(1)],axis=1):
            yield self,ix


def batches(roots, device, seed, steps, per_view):
    rng = np.random.default_rng(seed)
    for j,k in enumerate(rng.permutation(len(roots))):
        n = steps//len(roots) + int(j < steps%len(roots))
        if n:
            yield from Shard(roots[k],device).batches(n, per_view, rng)


def human_batches(roots,device,seed,steps):
    """Shuffle complete training shards, then visit each visible observation once."""
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(roots))
    # The last capture chunk is short. Allocate its update count by the
    # number of training positions, rounding cumulative boundaries once.
    sizes=np.array([load(roots[k]/'packed.json')['n']//2 for k in order],np.int64)
    ends=(sizes.cumsum()*steps+sizes.sum()//2)//sizes.sum()
    for k,size,n in zip(order,sizes,np.diff(ends,prepend=0),strict=True):
        s=Shard(roots[k],device)
        check(n>0 and len(s.info)==size>=n and not np.any(s.info[:,3]),'human value budget')
        for chunk in np.array_split(rng.permutation(len(s.info)),n):
            yield s,chunk


def logits(p, arm, raw, scale):
    return trunk.value_logit(p,arm,(raw*scale).clamp(-8,8))


def loss(p,arm,b,scale,views=2):
    shard,idx = b
    x,y = shard.inputs(p,idx)
    z = logits(p,arm,x,scale)
    ce = binary_cross_entropy_with_logits(z,y,reduction="none").view(views,-1).mean(1)
    return ce.mean(),ce.detach()


@torch.no_grad()
def predict(p,arm,roots,scale,split,limit=None):
    # Each row retains its original deal identifier for clustered intervals.
    results = []
    for root in roots:
        s = Shard(root, scale.device, split)
        if not len(s.info):
            continue
        idx = np.arange(len(s.info))
        if limit:
            idx = np.random.default_rng(42).permutation(idx)[:limit]
        pred = []
        for k in range(0,len(idx),2048):
            x,y = s.inputs(p,idx[k:k+2048])
            pred.append(logits(p,arm,x,scale))
        results.append(np.column_stack((s.info[idx,0],s.info[idx,3],
                                        (s.info[idx,5]+1)/2,torch.cat(pred).cpu().numpy())))
        del s
    return np.concatenate(results)


def temperature(rows):
    # Convex in inverse temperature. Bound the same way for all three arms.
    y, z = rows[:,2:].T
    lo,hi = .1,4.
    for _ in range(32):
        mid = (lo+hi)/2
        g = z*(1/(1+np.exp(np.clip(-mid*z,-100,100)))-y)
        if sum(g[rows[:,1]==v].mean() for v in np.unique(rows[:,1]))>0:
            hi=mid
        else:
            lo=mid
    return float(2/(lo+hi))


def metrics(rows, temp):
    report = {}
    for k,name in enumerate(('visible','complete')):
        y,z = rows[rows[:,1]==k,2:].T
        if not len(y):
            continue
        z = z/temp
        pr = 1/(1+np.exp(np.clip(-z,-100,100)))
        report[name]=dict(n=len(y), brier=float(np.mean((pr-y)**2)),
                          cross_entropy=float(np.mean(np.logaddexp(0,z)-z*y)),
                          base_brier=float(np.mean((.5-y)**2)), prediction=float(pr.mean()),
                          target=float(y.mean()))
    return report


def export(p,arm,scale,temp):
    result = blank_value('shared')
    result.update(scale=scale.tolist(),temperature=temp)
    if arm=='A':
        result['params'] = dict(weights=p['value.scorer.0'].tolist(),bias=p['value.scorer.1'].tolist(),
                                out=p['value.final.0'].flatten().tolist(),intercept=p['value.final.1'].item())
    return result
