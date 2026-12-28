"""Local integration test on real, disposable games. Does not use Control as an actor."""
from pathlib import Path
import sys
import os
sys.path.append('/usr/lib/python3/dist-packages')

import numpy as np
import torch
import assets, belief, collect, pack, policy, train, value
from policy_test import PACK

stage,output=sys.argv[1:]
cwd=Path.cwd()
assert cwd.name.startswith('servo-unified-joint.') and cwd==Path(os.environ['TMPDIR'])
player=cwd/'rl'
control=Path(os.environ['CONTROL'])
base=assets.Assets(control)
reader=belief.Reader(control,'cpu')
collect.space=lambda: 1  # Production disk floor is inappropriate for this small fixture.
gen=train.Model('A',base,reader,[1.]*192)
gen.export(cwd/'temporary',0)
root=cwd/'games'
h=collect.collect(player,control,cwd/'temporary',root,'warmup',20,1,26261299,6)
scale=pack.common_scale([h])
ds=belief.Dataset(train.paths([root],'belief'))
print('records',len(ds),h['rows'])
arrays={file.stem: np.load(file,allow_pickle=False) for file in PACK.glob('*.npy')}


class Fixture:
    def steps(self,*args): return 3
    def samples(self,*args): return 3*128
    def batches(self,*args):
        with policy._shard(arrays) as session:
            for i in range(3):
                yield policy.Batch(session,np.arange(i*128,(i+1)*128),'cpu')


report={}
for arm in 'ABC':
    m=train.Model(arm,base,reader,scale)
    item=report[arm]=dict(init=m.initial)
    before=value.predict(m.p,arm,[root],m.scale,8)
    if arm=='B':
        ref=before
    elif arm=='C':
        np.testing.assert_array_equal(before,ref)
    item['joint']=m.epoch(Fixture(),[root],ds,1)
    print(arm,m.initial['unique_parameters'],item['joint']['gradients'])
    item['dev']=value.metrics(value.predict(m.p,arm,[root],m.scale,8),1.)
    assert all(x['n']>0 for x in item['dev'].values())
    assert train.digest(m.p)!=m.initial['digest']
    saved=m.save(cwd/'model.pt')
    restored=train.Model(arm,base,reader,scale)
    restored.load(cwd/'model.pt',saved)
    assert train.digest(restored.p)==train.digest(m.p)
    assert len(m.opt.state)==len(restored.opt.state)
    if stage.startswith('player'):
        import verify
        f=cwd/arm
        m.export(f,0)
        item['native']=verify.parity(player,m,f,[root],ds,1.)
        import calibrate
        sub=cwd/('dev-'+arm)
        paths=list(train.paths([root],'belief',8))
        item['corrections']=calibrate.fit(f,paths,sub)
        item['evaluation']=calibrate.evaluate(f,list(train.paths([root],'belief',9)),cwd/('eval-'+arm))
        if arm=='C':
            tr=cwd/'training'
            collect.collect(player,control,f,tr,'ppo',20,1,763621,8)
            bds=belief.Dataset(train.paths([tr],'belief'))
            with policy.PPO(train.paths([tr],'ppo')) as rl:
                item['ppo']=rl.verify(m.p)
                m.optimizer(True)
                item['update']=m.improve(rl,[tr],bds,1,1,exercise_retry=True)
                assert item['update']['rejected'] and item['update']['kl']['accepted']
            bds.close()
ds.close()
assert len({r['init']['actor'] for r in report.values()})==1
assets.write(output,report)
print('Verified',stage)
