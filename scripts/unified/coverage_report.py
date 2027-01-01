"""Outcome-blind review of common deal and observer coverage."""
from collections import Counter
import argparse
import json
from pathlib import Path
import tarfile
from assets import check, load, sha, write


def summarize(folder,count):
    families,accepted,turns,reasons,history=map(lambda _:Counter(),range(5))
    seeds=set()
    labels=[[0]*5,[0]*5]
    splits=[0]*10
    total=finished=visible=leaves=decisions=nonpriority=0
    for n in range(1,count+1):
        path=folder/f'batch-{n:02}.tgz'
        check(sha(path)==load(path.with_suffix('.json'))['sha256'],'changed batch')
        with tarfile.open(path,'r|gz') as archive:
            for member in archive:
                if member.name=='schedule.json':
                    schedule=json.load(archive.extractfile(member))
                if member.name=='starts.jsonl':
                    games=[json.loads(line) for line in archive.extractfile(member)]
                    break
        for g,s in zip(games,schedule,strict=True):
            total+=1
            if s['index']%2==0:
                check(s['seed'] not in seeds,'overlapping schedule')
                seeds.add(s['seed'])
            families.update(s['decks'])
            if not g['accepted']:
                reasons[g['error']]+=1
                continue
            accepted.update(s['decks'])
            splits[g['split']]+=1
            finished+=1
            t=g['controller']['turns']
            turns['1–3' if t<=3 else '4–7' if t<=7 else '8–11' if t<=11 else '12+']+=1
            for i,v in enumerate(g['belief_revisions']):
                labels[i//5][i%5]+=int(v is not None)
            for h in g['history']:
                history[h['broken'] or 'ok']+=1
            visible+=g['visible_rows']
            nonpriority+=g['nonpriority_rows']
            leaves+=g['leaf_rows']
            decisions+=g['decisions']
    check(total==count*1000==len(seeds)*2,'schedule count')
    return dict(starts=total,finished=finished,completion=finished/total,deals=len(seeds),excluded=reasons,
                decisions=decisions,splits=splits,turns=turns,visible=visible,nonpriority=nonpriority,
                complete_hand=leaves,histories=history,belief_by_seat_and_band=labels,
                families_drawn=len(families),families_completed=len(accepted),family_counts=accepted)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    parser.add_argument('batches',type=int)
    args=parser.parse_args()
    result=summarize(args.study/'verda/batches',args.batches)
    write(args.study/f'coverage-{args.batches}.json',result)
    print({k:v for k,v in result.items() if k!='family_counts'})
