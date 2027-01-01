"""Independent check against the archived volunteer scan. Read-only on Raytracer.

The older scan also reads finalMatchResult. It serves solely to detect
disagreements, never to fill an absent or ambiguous game label.
"""
from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path.home()/'benchmarks'
SOURCE = BASE/'imitation-expanded-20261214/volunteer-audit'
LABELS = BASE/'servo-unified-architecture-20261226/labels'
LOGS = {
    'participation.tsv':'b6c28819fc989e644032c0b1c1e56f2e6a2fc6c4dc98b96376c85774584ee256',
    'validation-participation.tsv':'5e5d65b4bf9ffc4213f564dbbdd4ad9bbf2e3c304020b618a0f5f549762531d7',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(partial):
    if not __debug__:
        raise RuntimeError('The audit requires Python assertions')
    manifest = LABELS/'manifest.json'
    identity = json.loads(manifest.read_bytes())
    end_file = LABELS/('progress.json' if partial else 'finished.json')
    content = end_file.read_bytes()
    receipt = json.loads(content)
    if partial:
        receipt['manifest'] = digest(manifest)
        receipt['chunks'] = [digest(LABELS/f'chunk-{i:05}.json') for i in range(receipt['chunks'])]
    assert digest(manifest)==receipt['manifest']
    assert digest(LABELS/'human_outcomes.py')==identity['source']
    arrays = {}
    for name,sha in identity['files'].items():
        path = LABELS/(name+'.npy')
        assert digest(path)==sha
        arrays[name] = np.load(path,allow_pickle=False)
    groups,split,offsets = (arrays[k] for k in ('group','split','offsets'))
    assert offsets[0]==0 and offsets[-1]==10088204 and np.all(offsets[1:]>=offsets[:-1])
    assert np.all((groups>=0) & (groups<=np.arange(len(groups))))
    assert np.all(split[groups]==split)
    assert [int((split==i).sum()) for i in (0,8,9)]==[119810,15032,15205]
    previous = {}
    for name,sha in LOGS.items():
        path = SOURCE/name
        assert digest(path)==sha
        with path.open() as stream:
            for row in csv.DictReader(stream,delimiter='\t'):
                i,j = int(row['i']),int(row['g'])
                assert (int(row['part'])==0)==(split[i]==0) and (i,j) not in previous
                previous[i,j] = (int(row['seat']),int(row['team']),int(row['win']),row['reason'],
                                 int(row['roster_problem']),int(row['over']))
    n = Counter()
    folds = {0:'training',8:'development',9:'holdout'}
    by_fold = {name:Counter() for name in folds.values()}
    by_group = {}
    cursor = 0
    for k,sha in enumerate(receipt['chunks']):
        path = LABELS/f'chunk-{k:05}.json'
        assert digest(path)==sha
        meta = json.loads(path.read_bytes())
        assert meta['manifest']==receipt['manifest'] and meta['start']==cursor
        path = path.with_suffix('.npz')
        assert digest(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as a:
            game,seat,score = (a[k] for k in ('game','seat','score'))
        end = meta['end']
        ids = np.repeat(np.arange(cursor,end),np.diff(offsets[cursor:end+1]))
        cursor = end
        assert len(ids)==len(game)==len(seat)==len(score)
        assert np.isin(score,[-1,0,1,2]).all()
        valid = score!=2
        n['responses']+=len(ids)
        n['labeled_responses']+=int(valid.sum())
        for k,name in folds.items():
            in_fold = split[ids]==k
            by_fold[name]['responses']+=int(in_fold.sum())
            by_fold[name]['assigned']+=int((in_fold & valid).sum())
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        g,y,s,c = game[idx],score[idx],seat[idx],ids[idx]
        first = np.r_[True,(g[1:]!=g[:-1])|(c[1:]!=c[:-1])]
        assert not np.any(((s[1:]!=s[:-1])|(y[1:]!=y[:-1])) & ~first[1:])
        for i,j,p,r in zip(c[first],g[first],s[first],y[first],strict=True):
            i,j,p,r = map(int,(i,j,p,r))
            n['labeled_games']+=1
            counts = by_fold[folds[split[i]]]
            counts['labeled_games']+=1
            counts[{-1:'losses',0:'draws',1:'wins'}[r]]+=1
            if (i,j) not in previous:
                n['no_previous_game']+=1
                continue
            player,team,win,why,bad,over = previous[i,j]
            if bad:
                n['previous_roster_issue']+=1
                continue
            # The previous single-pass scanner could see the roster late and
            # derive its own label from a final result list. This extractor
            # independently requires a terminal event for the specific game.
            if not over:
                n['earlier_scan_without_over_flag']+=1
            assert player==p and why!='Timeout' and team in (1,2)
            if win>=0:
                assert 2*win-1==r
                n['win_loss_agreements']+=1
            else:
                assert r==0
                n['draw_agreements']+=1
            # Every capture of a shared game must agree from team 1's perspective.
            team1 = r if team==1 else -r
            key = int(groups[i]),j
            if key in by_group:
                n['repeat_observer_checks']+=1
                assert by_group[key]==team1
            by_group[key] = team1
    if partial:
        assert cursor==receipt['captures'] and n['responses']==offsets[cursor]
    else:
        assert cursor==len(split)==150047 and n['responses']==10088204
    assert n['labeled_responses']==sum(v['assigned'] for v in receipt['counts'].values())
    for name,stats in by_fold.items():
        assert stats['responses']==receipt['counts'][name]['responses']
        assert stats['assigned']==receipt['counts'][name]['assigned']
        assert stats['labeled_games']<=receipt['counts'][name]['known_games']
    print(json.dumps(dict(archive=LOGS,checked=hashlib.sha256(content).hexdigest(),
                          captures=cursor,complete=not partial,counts=dict(n),by_fold=by_fold,
                          unique_compared_games=len(by_group),disagreements=0)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    audit(parser.parse_args().partial)
