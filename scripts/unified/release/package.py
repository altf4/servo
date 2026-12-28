"""Create a verified native archive and install an inactive, sealed registry entry."""
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from receipt import (HERE,ROOT,REG,MODEL,ROUND,PLAYER,OUT,OLD,PANEL,BASE,CHECKPOINT,
                     MANIFEST,TARGET,PREVIOUS,prepare,read,sha,check,save,copy)
from registry import PROTOCOL,inventory,run,verify,replay,check_sums,check_active,select
from check_panel import verify as evidence

def hashes(path,files):
    data=''.join(f'{v}  {k}\n' for k,v in sorted(files.items()))
    if not path.exists():
        with path.open('x') as fp:
            fp.write(data)
    check(path.read_text()==data,'hash file differs '+str(path))

def bundle(tmp):
    check(prepare()==PROTOCOL,'different receipt')
    check_sums(OLD)
    root=tmp/'inference'
    root.mkdir()
    for name in ['control.json','evaluation-protocol.json','outcome-v1/protocol.json']:
        copy(MODEL/name,root/name)
    copy(OLD/'family-decks.json',root/'family-decks.json')
    for folder in ['assets','outcome-v1']:
        for file in sorted((PLAYER/folder).iterdir()):
            copy(file,root/folder/file.name)
    receipt=read(root/'evaluation-protocol.json')
    check(inventory(root/'outcome-v1')==receipt['values'],'value bundle')
    check(sha(root/'assets/manifest.json')==receipt['manifest_sha256']==MANIFEST,'wrong player')
    check(inventory(root/'assets')==dict(receipt['player']['files'],**{'manifest.json':MANIFEST}),'assets')
    files=inventory(root)
    hashes(root/'INFERENCE.sha256',files)
    check_sums(root,'INFERENCE.sha256')
    name='native-models.tar.xz'
    subprocess.run(['tar','--sort=name','--mtime=@0','--owner=0','--group=0','--numeric-owner',
                    '-cJf',tmp/name,'INFERENCE.sha256',*sorted(files)],cwd=root,check=True,
                   env=dict(os.environ,XZ_OPT='-2 -T1'))
    copy(tmp/name,MODEL/name)
    copy(root/'INFERENCE.sha256',MODEL/'INFERENCE.sha256')
    hashes(MODEL/(name+'.sha256'),{name:sha(tmp/name)})
    check_sums(MODEL,name+'.sha256')
    print('Verified inference archive',sha(tmp/name))

def negatives(root,tmp,model=MODEL,target=TARGET):
    probe=tmp/'negative'
    probe.mkdir()
    subprocess.run(['tar','-xJf',model/'native-models.tar.xz','-C',probe],check=True)
    errors={}
    for key in ('assets/graph.json','assets/weights.f32','assets/bank.json','assets/manifest.json',
                'family-decks.json','control.json','outcome-v1/sampled.json','evaluation-protocol.json'):
        file=probe/key
        if key=='control.json':
            cfg=read(file)
            cfg['player']['search']['depth']+=1
            file.write_text(json.dumps(cfg))
        else:
            with file.open('ab') as f:
                f.write(b' ')
        errors[key]=run(root,'verify-control',probe,reject=True)
        shutil.copyfile(root/key,file)
    (probe/'assets/graph.json').unlink()
    errors['missing_graph']=run(root,'verify-control',probe,reject=True)
    copy(root/'assets/graph.json',probe/'assets/graph.json')
    check_sums(probe,'INFERENCE.sha256')
    check(run(root,'verify-control',probe)==target,'bad portable release')
    return sorted(errors)

def neural(root,tmp,previous=None):
    if previous is None:
        previous=read(PANEL/'verified.json')['final']
    rng=random.Random(42)
    fixture=tmp/'fixture.json'
    fixture.write_text(json.dumps(dict(values=[[rng.gauss(0,.4) for _ in range(384)] for _ in range(64)],
        reader=[dict(events=[[0]*37]*n,board=[[4,2,1,1,2]],size=60,exposed=[4]) for n in [1,2,5,10]])))
    check(sha(fixture)==previous['fixture'],'fixture')
    result=json.loads(run(root,'unified-probe',root,fixture))
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
    check(len(set(result['visible']))>1 and len(set(result['leaf']))>1 and
          digest==previous['probe_sha256'],'neural probe mismatch')
    return dict(fixture=sha(fixture),outputs=digest,visible=64,leaf=64,reader=4,
                matched_panel_runner=previous['runner'],nonconstant_values=True)

def archived(root):
    # Reassign only the reporting seat. The controllers and their draws stay fixed.
    deals=read(PANEL/'schedule.json')[:4]
    want=[]
    with (PANEL/'control/games.jsonl').open() as fp:
        for i,deal in enumerate(deals):
            g=json.loads(next(fp))
            check(deal['index']==g['index']==i and g['reason'] is None,'fixture')
            deal['learner_seat']=1-deal['learner_seat']
            expect={k:g[k] for k in ('index','transcript','future_draws','actor','reason')}
            expect.update(outcome={'loss':'win','win':'loss','draw':'draw'}[g['outcome']],
                          changed=g['opponent_changes'],opponent_changes=g['player']['changed'])
            want.append(expect)
    save(root/'verify/incumbent-seats.json',deals)
    save(root/'verify/expected.json',want)
    replay(root,OLD)

def mirror(root,tmp,target=TARGET):
    cfg=read(root/'control.json')
    cfg.update(control_opponent=str(root),deals=2,schedule_seed=2026122802,workers=4)
    save(tmp/'config.json',cfg)
    folder=tmp/'mirror'
    run(root,'run',root/'assets',root/'family-decks.json',root/'outcome-v1',tmp/'config.json',folder)
    proof=read(folder/'protocol.json')
    other=proof['opponent']
    check(proof['config']['player']==other['settings']==cfg['player'] and
          other['release']==target and other['player']==proof['player'] and other['values']==proof['values'],'asymmetric')
    rows=sorted((json.loads(l) for l in (folder/'games.jsonl').read_text().splitlines()),key=lambda g:g['index'])
    check([g['index'] for g in rows]==list(range(8)) and all(g['reason'] is None for g in rows),'mirror unfinished')
    changes=[sum(g['player']['changed'] for g in rows),sum(g['opponent_changes'] for g in rows)]
    check(min(changes)>0,'no changed moves')
    return dict(seed=cfg['schedule_seed'],games=len(rows),changes=changes,schedule=sha(folder/'schedule.json'),
                transcripts=[g['transcript'] for g in rows],future_draws=[g['future_draws'] for g in rows])

def test_switch(root,tmp,target=TARGET,old=OLD,registry=REG):
    """Use a disposable registry for a real select, rollback and failed load."""
    parent=old.name
    reg=tmp/'test-registry'
    reg.mkdir()
    for name,path in [(parent,old),(target,root)]:
        for line in (path/'INFERENCE.sha256').read_text().splitlines():
            rel=line.split('  ',1)[1]
            copy(path/rel,reg/name/rel)
        for rel in ('bin/belief-search','bin/libpatchwork_replay_converter.so'):
            copy(path/rel,reg/name/rel)
    copy(registry/'README.md',reg/'README.md')
    index=(reg/'README.md').read_bytes()
    (reg/'control').symlink_to(parent)
    select(reg,tmp,False,target)
    check_active(reg,target)
    select(reg,tmp,True,target)
    check_active(reg,parent)
    (reg/target/'assets/graph.json').unlink()
    try:
        select(reg,tmp,False,target)
    except subprocess.CalledProcessError:
        check_active(reg,parent)
    else:
        raise ValueError('broken release did not trigger rollback')
    check((reg/'README.md').read_bytes()==index,'rollback changed the original index')
    print('Verified selection, rollback and active recovery after failed load in temporary registry.',flush=True)

def validate(root,tmp):
    check_sums(root,'INFERENCE.sha256')
    for name in ['belief-search-150k-2026-12-17','belief-search-rl-100k-2026-12-18',
                 'belief-search-shared-2026-12-25',PREVIOUS]:
        check(run(root,'verify-control',REG/name)==name,'historical loader '+name)
    check(run(root,'verify-control',root)==TARGET,'candidate identity')
    engine=json.loads(run(root,'verify-engine'))
    tests=negatives(root,tmp)
    match=neural(root,tmp)
    print('Verified inference archive, graph, calibration, rejections and historical players.',flush=True)
    archived(root)
    try:
        cases=json.loads(run(root,'cases',root/'assets',root/'outcome-v1'))
    except subprocess.CalledProcessError as e:
        print(e.stdout,flush=True)
        raise
    check(not cases['failed'] and len(cases['passed'])>=18,'native cases failed')
    summary=mirror(root,tmp)
    test_switch(root,tmp)
    save(root/'verify/verified.json',dict(release=TARGET,engine=engine,negative_checks=tests,probes=match,
         reproduced_control_games=4,rollback_verified=True,native_cases=cases,mirror=summary,binary=sha(root/'bin/belief-search')))
    print('Verified cases and full search on both sides.',flush=True)

def seal(root):
    previous=read(OLD/'base-model.json')
    files=inventory(root)
    receipt=read(root/'evaluation-protocol.json')
    data=read(root/'training/complete.json')
    arch=dict(branch='C',parameter_slots=7072757,shared_graph_parameters=7392,shared_card_embeddings=True,
              shared_policy_reader_value_graph=True,separate_critic=False,unified_value=True,
              actor_width=32,identity_width=16,graph='assets/graph.json',value_features_per_seat=192)
    gameplay=dict(actor_round=125,belief_round=125,selection='search',baseline_selection='sampled',
             temperature=.5,assets='assets',values='outcome-v1',shared_leaf=True,unified_value=True,
             controller=receipt['control'],settings=receipt['config']['player'],profile='control.json',
             runner='bin/belief-search',runner_sha256=files['bin/belief-search'],profile_sha256=files['control.json'],
             exported_weights_sha256=files['assets/weights.f32'],graph_sha256=files['assets/graph.json'],
             leaf_model_sha256=files['outcome-v1/sampled.json'],value_model='outcome-v1/sampled.json')
    info=dict(name='Control',role=previous['role'],release=TARGET,previous_release=PREVIOUS,
            previous_base_sha256=BASE,promoted='2026-12-28',initialization='scratch',round=125,seed=42,
            source_run='servo-unified-rl-100k-20261227',source_revision=read(PANEL/'common.json')['adapter'],
            source_checkpoint=CHECKPOINT,representation=previous['representation'],
            schema=receipt['schema'],rustmage_revision=receipt['rules'],training_schema=227,
            checkpoint='assets/weights.f32',checkpoint_sha256=files['assets/weights.f32'],
            manifest='assets/manifest.json',manifest_sha256=MANIFEST,archive_sha256=sha(MODEL/'native-models.tar.xz'),
            architecture=arch,gameplay=gameplay,protocol='evaluation-protocol.json',
            training=dict(format='PyTorch',checkpoint='training/state.pt',sha256=CHECKPOINT,
                          digest=data['digest'],optimizer=data['optimizer'],ppo_games=100000,rounds=125),
            evaluation=dict(games=20000,deals=5000,opponent=PREVIOUS,catalog='family-decks.json',
                recipe='evaluation-protocol.json',recipe_sha256=PROTOCOL,score_and_95pct=receipt['score_and_95pct']),
            verification='verify/verified.json',files=files)
    save(root/'base-model.json',info)
    hashes(root/'SHA256SUMS',inventory(root))

def install(tmp,build):
    check(prepare()==PROTOCOL and sha(OUT/'state.pt')==CHECKPOINT,'checkpoint')
    check_sums(build)
    check_sums(MODEL,'native-models.tar.xz.sha256')
    check(not Path((build/'scratch').read_text().strip()).exists(),'build scratch still live')
    record=evidence(ROOT)
    print('Panel and training receipts verified.',flush=True)
    target=REG/TARGET
    check(not target.is_symlink() and not target.exists(),'already installed')
    with tempfile.TemporaryDirectory(prefix='.stage-c-',dir=REG) as private:
        root=Path(private)/TARGET
        root.mkdir()
        subprocess.run(['tar','-xJf',MODEL/'native-models.tar.xz','-C',root],check=True)
        for item in ['belief-search','sources.sha256']:
            copy(build/item,root/'bin'/item)
        copy(OLD/'bin/libpatchwork_replay_converter.so',root/'bin/libpatchwork_replay_converter.so')
        copy(ROUND/'complete.json',root/'training/complete.json')
        copy(OUT/'state.pt',root/'training/state.pt')
        copy(PLAYER/'receipt.json',root/'training/export.json')
        copy(MODEL/'evaluation-result.json',root/'evaluation-result.json')
        copy(MODEL/'README.md',root/'README.md')
        save(root/'verify/panel.json',record)
        save(root/'training/receipt.json',dict(format='PyTorch',checkpoint='state.pt',checkpoint_sha256=CHECKPOINT,
            round=125,branch='C',complete_sha256=sha(ROUND/'complete.json'),optimizer=read(ROUND/'complete.json')['optimizer']))
        validate(root,tmp)
        seal(root)
        digest=sha(root/'base-model.json')
        verify(root,REG,digest)
        for key in ['base-model.json','SHA256SUMS','bin/sources.sha256','training/receipt.json',
                    'training/export.json','training/complete.json','verify/panel.json','verify/verified.json',
                    'verify/expected.json','verify/incumbent-seats.json']:
            copy(root/key,MODEL/key)
        lock=os.open(REG,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(lock,fcntl.LOCK_EX)
            check_active(REG,PREVIOUS)
            check(not target.exists() and not target.is_symlink(),'concurrent install')
            root.rename(target)
        finally:
            os.close(lock)
    check(not Path(private).exists(),'staging cleanup')
    print('Verified registry stage cleanup',private)
    print('Installed inactive',target,digest)

if __name__=='__main__':
    tmp=Path(os.environ['TMPDIR'])
    check(tmp.name.startswith('servo-unified-c.') and tmp.parent==Path('/tmp'),'private scratch required')
    if sys.argv[1:]==['bundle']:
        bundle(tmp)
    elif len(sys.argv)==3 and sys.argv[1]=='install':
        install(tmp,OUT/sys.argv[2])
    else:
        raise SystemExit('bundle | install build-NN')
