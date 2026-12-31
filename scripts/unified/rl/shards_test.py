"""Disposable integration check. Only summary receipts leave the guarded directory."""
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import merge
import shards
from assets import check, load, sha, write
import pack

HERE = Path(__file__).resolve().parent
TMP = Path(os.environ['TMPDIR'])
check(TMP == Path.cwd() and TMP.name.startswith('servo-rl-shards.'),'expected private scratch')
CONTROL = Path(os.environ['CONTROL'])
PLAYER,SEED,OUT = map(Path,sys.argv[1:])
DOMAIN = 2026122700
SHARDS = 2
WORKERS = 2


def reject(fn, message):
    try:
        fn()
    except ValueError as e:
        check(message in str(e),str(e))
    else:
        raise ValueError('invalid data accepted: '+message)


def schedule_test():
    used = set()
    catalog = merge.Catalog(CONTROL/'family-decks.json')
    for rnd in range(126):
        mode = 'ppo' if rnd else 'warmup'
        jobs = [shards.plan(mode,rnd,2026122742,2,k,1000) for k in range(2)]
        check([j['target'] for j in jobs]==([480,520] if rnd else [500,500]), 'unexpected quotas')
        offsets = []
        for j in jobs:
            size = j['target']+j['reserves']
            for i in range(size):
                g = merge.global_index(j,i)
                check(i%20 == g%20, 'split/starter shifted')
                offsets.append(g)
                if not (i%2):
                    seed = shards.stream(j['schedule_seed'],i//2)
                    check(seed not in used, 'seed collision')
                    used.add(seed)
            if rnd:
                # Fail the first and last primary blocks and one reserve.
                target = j['target']
                starts = [dict(index=i,accepted=True) for i in range(target)]
                for i in (0,target-2):
                    starts[i].update(accepted=False,error='turn_limit')
                    starts[i+1].update(accepted=False)
                starts.extend([dict(index=target,error='turn_limit',accepted=False),
                               dict(index=target+1,accepted=False),
                               dict(index=target+18,accepted=True),dict(index=target+19,accepted=True),
                               dict(index=target+20,accepted=True),dict(index=target+21,accepted=True)])
                merge.accept(starts,j,True)
                assert sum(s['accepted'] for s in starts) == target
                bad = copy.deepcopy(starts)
                bad[-1]['index'] += 20
                reject(lambda:merge.accept(bad,j,True),'incorrect primary')
                bad = copy.deepcopy(starts)
                bad[1]['accepted'] = True
                reject(lambda:merge.accept(bad,j,True),'admission')
        assert sorted(offsets) == list(range(1500 if rnd else 1000))
    assert len(used)==94250
    for n in range(1,51):
        jobs = [shards.plan('ppo',1,DOMAIN,n,k,1000) for k in range(n)]
        indices = [merge.global_index(j,i) for j in jobs for i in range(j['target']+j['reserves'])]
        assert sorted(indices)==list(range(len(indices)))
    for mode in ('policy','search'):
        for k in range(2):
            j = shards.plan(mode,1,2026122742,2,k,1000)
            seeds = {shards.stream(j['schedule_seed'],q) for q in range(j['target'])}
            assert len(seeds)==500 and not used.intersection(seeds)
            used.update(seeds)
    for k,kind in enumerate(('outside','link','duplicate')):
        with tarfile.open('bad.tgz','w:gz') as tf:
            m = tarfile.TarInfo('../outside' if kind=='outside' else 'batch.json')
            if kind=='link':
                m.type = tarfile.SYMTYPE
                m.linkname = '../outside'
                tf.addfile(m)
            else:
                m.size = 1
                tf.addfile(m,io.BytesIO(b'a'))
                if kind=='duplicate':
                    tf.addfile(m,io.BytesIO(b'b'))
        reject(lambda:shards.unpack('bad.tgz',TMP/f'bad{k}','ppo'),
               ('unexpected shard','invalid file','duplicate archive')[k])
        assert not Path('outside').exists()
    print('Verified 126 schedules, 94,250 unique training deal seeds, reserve failures and archive checks.')


def child(script, *args):
    subprocess.run([sys.executable,'-Bu',str(HERE/script),*map(str,args)],check=True)


def collect(mode,model,rnd,opponent=None):
    training = mode in shards.TRAIN
    total = 40 if training else 2
    folder = TMP / mode
    inbox = folder/'inbox'
    dest = folder/'merged'
    inbox.mkdir(parents=True,exist_ok=True)
    if (dest/'merged.json').exists():
        return dest
    base = [mode,PLAYER,CONTROL,model]
    after = [total]+([opponent] if opponent else [])
    for k in range(SHARDS):
        path = folder/str(k)
        print('Starting local shard',mode,k)
        if not (path/('batch.json' if training else 'complete.json')).is_file():
            child('shards.py',*base,path,rnd,DOMAIN,SHARDS,k,WORKERS,*after)
        if not (inbox/str(k)).exists():
            files = list(shards.BATCH_FILES)+['games'] if training else list(shards.MATCH_FILES)
            archive = folder/f'{k}.tgz'
            subprocess.run(['tar','-czf',str(archive),*files],cwd=path,check=True)
            shards.unpack(archive,inbox/str(k),mode)
    args = [*base,dest,rnd,DOMAIN,SHARDS,inbox,*after]
    if training:
        test = next((inbox/'0'/'games').glob('*.ppo' if mode=='ppo' else '*.views'))
        original = test.read_bytes()
        try:
            test.write_bytes(original[:-1]+bytes([original[-1]^1]))
            reject(lambda:merge.merge(*args),'digest mismatch')
            check(not dest.exists(), 'corrupt batch published')
        finally:
            test.write_bytes(original)
    child('merge.py',*args)
    result = load(dest/'merged.json')
    assert result['round']==rnd and result['target']==total
    if training:
        check(pack.validate(dest)['games']==result['accepted'],'admission mismatch')
        if mode=='ppo':
            assert result['split_counts']==[4]*10
    else:
        assert result['games']==8
    for f in (['summary.json','merged.json'] if training else ['result.json','merged.json']):
        shutil.copyfile(dest/f,OUT/f'{mode}-{f}')
    return dest


def learn(rnd, batch):
    run = TMP/'training'
    path = run/f'round-{rnd:03d}'
    if not (path/'complete.json').is_file():
        child('ppo.py','--smoke','--imitation',SEED,'--run',run,'--batch',batch,
              '--round',rnd,'--domain',DOMAIN,'--player',PLAYER,'--packed-sha',sha(batch/'packed.json'))
    info = load(path/'complete.json')
    assert info['round']==rnd and info['config']['smoke']
    settings = info['config']['settings']
    assert info['config']['version'] == 3 and settings['ppo_batch'] == 4096
    assert info['config']['rate_policy'] == 'static-per-round'
    rates = [settings['ppo_lr'], settings['ppo_aux_lr']]
    assert info['optimizer']['learning_rates'] == rates == [1.2e-5, 2.4e-4]
    if rnd:
        previous = load(run/f'round-{rnd-1:03d}/complete.json')
        assert info['initial_optimizer'] == previous['optimizer']
        assert info['initial_optimizer']['learning_rates'] == rates
        assert len(info['update']['epochs']) == 2
        for epoch in info['update']['epochs']:
            for rejected in epoch['rejected']:
                assert rejected['learning_rates'] == rates and not rejected['kl']['accepted']
                rates = [r / 2 for r in rates]
            assert epoch['learning_rates'] == rates and epoch['kl']['accepted']
            assert epoch['batch_size'] == 4096 and epoch['coverage']['exact_once']
            assert epoch['steps'] == (info['input']['decisions'] + 4095)//4096
            assert epoch['histories'] == info['input']['histories']
            assert epoch['value_per_view'] == epoch['coverage']['value_rows']
    model = path/'model'
    meta = shards.model_identity(model)
    shards.check_model(meta,rnd)
    assert meta['model']['rl']['initialization']==('value-warmup' if not rnd else 'ppo')
    shutil.copyfile(path/'complete.json',OUT/f'round-{rnd:03d}.json')
    return model


def legacy_resume(batch, version, driver, size, rates):
    """Saved versions must still pass their own commit and source checks."""
    # Pin the historical receipts independently of the driver generating this fixture.
    expected_learner = {
        1: '186fb7155e681010ccb521733d73d92d43b3d4fce493165875aba3891210f976',
        2: 'f91f47d8b1dd35e666a4a2c2bd195af27aba152f10d55a348041c34c8e0b4eba',
    }
    run = TMP/f'legacy-{version}'
    args = ['--smoke', '--imitation', SEED, '--run', run, '--batch', batch,
            '--round', 0, '--domain', DOMAIN, '--player', PLAYER, '--packed-sha', sha(batch/'packed.json')]
    receipt = run/'round-000/complete.json'
    child(driver, *args)
    original = sha(receipt)
    info = load(receipt)
    assert info['config']['learner'] == expected_learner[version]
    assert info['config']['version'] == version and info['config']['settings']['ppo_batch'] == size
    assert info['optimizer']['learning_rates'] == rates
    child('ppo.py', *args)
    assert sha(receipt) == original


if __name__=='__main__':
    if not (OUT/'schedules.json').exists():
        schedule_test()
        write(OUT/'schedules.json',dict(training_deals=94250,rounds=125,smoke=True))
    original = SEED/'C/round-00/model'
    warm = collect('warmup',original,0)
    init = learn(0,warm)
    legacy_resume(warm, 1, 'learner.py', 512, [3e-6, 6e-5])
    legacy_resume(warm, 2, 'ppo_v2.py', 4096, [1.2e-5, 2.4e-4])
    ppo = collect('ppo',init,1)
    candidate = learn(1,ppo)
    for mode in ('policy','search'):
        collect(mode,candidate,1,CONTROL)
    write(OUT/'checks.json',dict(player=sha(PLAYER),smoke=True,domain=DOMAIN,
          tests={f.name:sha(f) for f in OUT.glob('*.json') if f.name!='checks.json'}))
    print('Verified local C self-play, signed PPO, packing, updates and paired evaluation.')
