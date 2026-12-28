"""Pre-flight comparisons on real training inputs, with no holdout access."""
from pathlib import Path
import json
import os
import subprocess
import tempfile

import torch
import numpy as np
import calibrate
import policy
import value
from assets import check, write


@torch.no_grad()
def parity(player, m, model, roots, ds, temp):
    shard = value.Shard(roots[0],m.device)
    rng = np.random.default_rng(42)
    ix = [rng.permutation(np.flatnonzero(shard.info[:,3]==v))[:128] for v in (0,1)]
    raw,_ = shard.inputs(m.p,np.concatenate(ix))
    fixture_only = len(ix[1])==0
    if fixture_only:
        # The 150k archive has no counterfactual full hands. Test scalar/batch
        # inference on a copy with the eight visible-prompt flags removed.
        leaves=raw.clone()
        leaves[:,:,184:]=0
        raw=torch.cat([raw,leaves])
    logit = value.logits(m.p,m.arm,raw,m.scale)
    error = float((logit+value.logits(m.p,m.arm,raw.flip(1),m.scale)).abs().max())
    check(error < 1e-4,'seat order')
    p = torch.sigmoid(logit/temp).cpu().numpy()
    positions = rng.permutation(len(ds))[:48]
    rows = ds.batch(positions)
    m.reader.loss(m.p,m.arm,rows,train=False)
    z = m.reader.last_z.cpu().numpy()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
        fixture=Path(tmp)/'parity.json'
        write(fixture,dict(values=raw.flatten(1).tolist(),reader=[calibrate.probe_row(row) for row in rows]))
        native=json.loads(subprocess.check_output([player,'unified-probe',model,fixture]))
    errors=dict(visible=float(np.max(np.abs(np.asarray(native['visible'])-(2*p-1)))),
                leaf=float(np.max(np.abs(np.asarray(native['leaf'])[len(ix[0]):]-p[len(ix[0]):]))),
                reader=float(np.max(np.abs(np.asarray(native['reader'])-z))))
    check(max(errors['visible'],errors['leaf'])<.0001 and errors['reader']<.002,
          'native inference mismatch '+str(errors))
    return dict(max_abs=errors,seat_logit_abs=error,policy_only_states=len(ix[0]),
                leaf_states=len(raw)-len(ix[0]),fixture_only=fixture_only,reader_states=len(rows))


@torch.no_grad()
def starting(models,human,roots,ds):
    loader=human.batches('training',1,models['A'].device,max_shards=1)
    b=next(loader)
    shard=value.Shard(roots[0],models['A'].device)
    rows=ds.batch(np.arange(min(len(ds),48)))
    predictions,report={},{}
    for arm,m in models.items():
        raw,_=shard.inputs(m.p,np.arange(min(len(shard.info),512)))
        reader=m.reader
        c=reader._bind(m.p,arm)
        batch=reader.prepare(rows)
        heads=reader.forward(batch,c,train=False)
        predictions[arm]=dict(actor=policy.logits(m.p,b),value=value.logits(m.p,arm,raw,m.scale),**heads)
        report[arm]=dict(**m.initial,parity=policy.verify_human(m.p,b))
    for k,a in predictions['B'].items():
        torch.testing.assert_close(a,predictions['C'][k],rtol=0,atol=0)
    torch.testing.assert_close(predictions['A']['actor'],predictions['C']['actor'],rtol=0,atol=0)
    check(len({m.initial['actor'] for m in models.values()})==1,'different actor draws')
    return dict(arms=report,identical_BC=list(predictions['C']),identical_actors=True)
