"""Validate logical shards against local inputs, merge by schedule and publish atomically."""
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import shards as native
else:
    import shards as native

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pack
from assets import write

check, load, sha = native.check, native.load, native.sha
SPLIT = 'block_id modulo 10, train 0-7, development 8, holdout 9'
SCORE = {'win':1.,'draw':.5,'loss':0.,'unfinished':.5}


def regular(path):
    s = path.lstat()
    check(stat.S_ISREG(s.st_mode) and s.st_size>0, f'invalid file {path}')
    return s.st_size


def release(control, player):
    check(sha(player)==native.PLAYER_SHA and sha(control/'base-model.json')==native.BASE_SHA,
          'wrong binary or release')
    files = load(control/'base-model.json')['files']
    for name in ('control.json','verify/mirror/protocol.json','family-decks.json'):
        check(sha(control/name)==files[name], f'changed reference {name}')
    profile = load(control/'verify/mirror/protocol.json')['opponent']
    check(profile['settings']==load(control/'control.json')['player'], 'wrong search profile')
    return profile, files['family-decks.json']


class Catalog:
    """Reproduce each native family and variant draw from the pinned catalog."""
    def __init__(self, path):
        self.families = load(path)['families']
        self.total = sum(x['weight'] for x in self.families)

    def draw(self, seed):
        rng = np.random.PCG64(seed)

        def choose(n):
            while True:
                p = int(rng.random_raw()) * n
                if (p & native.MASK) >= (1<<64) % n:
                    return p >> 64
        ticket = choose(self.total)
        for f in self.families:
            if ticket < f['weight']:
                v = f['variants']
                return f['id'],v[choose(len(v))]['id']
            ticket -= f['weight']
        raise ValueError('bad family ticket')

    def verify(self, schedule, job, training, used):
        size = job['target'] + job['reserves'] if training else job['target'] * 4
        width = 2 if training else 4
        check(len(schedule) == size, 'wrong number of scheduled starts')
        for i in range(0,size,width):
            block = i // width
            seed = native.stream(job['schedule_seed'],block)
            check(seed not in used,'duplicate deal across shards')
            used.add(seed)
            decks, variants = map(list,zip(*(self.draw(native.stream(seed,0x6465636b + s))
                                           for s in range(2))))
            for k in range(width):
                d = dict(seed=seed,index=i+k,block_id=block,learner_seat=0 if training else k%2,
                         decks=decks,deck_variants=variants,starting_player=f'P{k if training else k//2}')
                check(schedule[i+k] == d, f'invalid deck/seat assignment {i+k}')


def global_index(job, i):
    if job['reserve_offset'] is not None and i >= job['target']:
        return job['reserve_offset'] + i - job['target']
    return job['primary_offset'] + i


def protocol_expected(mode, profile, catalog, model, opponent, job, schedule_hash):
    train = mode in native.TRAIN
    policy = mode in ('warmup','policy')
    settings = dict(profile['settings'], mode='policy' if policy else 'search')
    keys = dict(mode=mode, seconds=180 if policy else 480, selection='sampled',temperature=.5,
                schedule_seed=job['schedule_seed'],schedule=schedule_hash,
                binary=native.PLAYER_SHA,catalog=catalog)
    if train:
        keys.update(build='player',round=job['native_round'],domain=job['native_domain'],
                    seed=42,target=job['target'],reserves=job['reserves'],split=SPLIT,
                    control=profile,settings=settings,planner_seed=job['planner_seed'],
                    both_seats='self-play',**model)
    else:
        keys.update(pair='AB',round_robin=False,deals=job['target'],
                    pinned_profile=profile,both_seats=settings)
    return keys


def compare(actual, expected, context):
    for field,value in expected.items():
        check(field in actual and actual[field]==value,f'{context}: incorrect {field}')


def metadata(src, receipts, training):
    files = native.BATCH_FILES if training else native.MATCH_FILES
    check(stat.S_ISDIR(src.lstat().st_mode), 'invalid shard folder')
    names = set(p.name for p in src.iterdir())
    if 'working' in names:
        working = src/'working'
        check(stat.S_ISDIR(working.lstat().st_mode) and not any(working.iterdir()), 'unfinished workers')
        names.remove('working')
    check(names == set(files) | ({'games'} if training else set()),'unexpected shard files')
    receipts.mkdir(parents=True)
    digests = {}
    for name in files:
        regular(src/name)
        shutil.copyfile(src/name,receipts/name)
        digests[name] = sha(receipts/name)
    return digests


def accept(starts, job, ppo):
    """Replay the exact pair-level reserve waves and admission policy."""
    target = job['target']
    cursor = [target + 2*k for k in range(10)]
    offset = errors = 0
    jobs = list(range(target))
    while jobs:
        wave = starts[offset:offset+len(jobs)]
        check([r['index'] for r in wave] == jobs, 'incorrect primary or reserve wave')
        offset += len(jobs)
        jobs = []
        for j in range(0,len(wave),2):
            pair = wave[j:j+2]
            failed = sum('error' in g for g in pair)
            errors += failed
            for g in pair:
                accepted = 'error' not in g and (not ppo or not failed)
                check(g['accepted'] is accepted, 'wrong admission status')
            if ppo and failed:
                split = pair[0]['index']//2 % 10
                next_id = cursor[split]
                check(next_id+1 < target+job['reserves'], 'exhausted replacement budget')
                jobs.extend((next_id,next_id+1))
                cursor[split] += 20
        jobs.sort()
    check(offset == len(starts),'unsolicited reserve starts')
    check(not ppo or errors <= max(10,target//10),'too many failed starts')


def batch_stats(starts, seconds):
    finished = [g for g in starts if 'error' not in g]
    games = [g for g in starts if g['accepted']]
    check(math.isfinite(seconds) and seconds>0 and games, 'empty or untimed training sample')
    seats = [sum(g['seats'][j]['attempts'] for g in finished) for j in (0,1)]
    def seat_sum(key):
        return sum(s[key] for g in finished for s in g['seats'])
    return dict(starts=len(starts),finished=len(finished),accepted=len(games),seconds=seconds,
                reasons=dict(Counter(g['error'] for g in starts if 'error' in g)),
                games_per_minute=len(finished)*60/max(.001,seconds),per_seat=seats,attempts=sum(seats),
                overrides=seat_sum('overrides'),completed=seat_sum('completed'),
                bytes=sum(g['bytes'] for g in finished),decisions=sum(g['decisions'] for g in finished),
                steps=sum(g['controller']['steps'] for g in finished),
                peak_worker_kib=max(g['peak_kib'] for g in finished),
                visible_rows=sum(g['visible_rows'] for g in games),leaf_rows=sum(g['leaf_rows'] for g in games),
                belief_rows=[sum(r is not None for g in games for r in g['belief_revisions'][j:j+5])
                             for j in (0,5)],
                split_counts=[sum(g['split']==j for g in games) for j in range(10)])


def validate_stats(starts, job, summary, ppo):
    stats = batch_stats(starts,summary['seconds'])
    rate = stats.pop('games_per_minute')
    compare(summary,stats,'native summary')
    check(math.isclose(rate,summary['games_per_minute']), 'incorrect elapsed rate')
    check(min(stats['belief_rows'])>0 and stats['visible_rows'] and stats['leaf_rows'], 'missing labels')
    if ppo:
        check(stats['split_counts']==[job['target']//10]*10 and min(stats['per_seat'])>0
              and stats['completed']>0,'PPO split or planner inactive')
    else:
        check(stats['attempts']==stats['completed']==stats['overrides']==0,'warmup planned moves')


def files_for_game(g, src, dest, index, ppo, seen):
    """Copy tapes by trusted numeric names, never the worker's filesystem paths."""
    exts = {'views','belief','ppo'} if ppo else {'views','belief'}
    check(set(g['sizes'])==set(g['sha256'])==exts and g['bytes']==sum(g['sizes'].values()),
          'missing or wrong training tapes')
    for ext in sorted(exts):
        name = f"{g['index']}.{ext}"
        seen.add(name)
        before, after = src/name,dest/f'{index}.{ext}'
        check(regular(before)==g['sizes'][ext] and not after.exists(), 'unexpected tape or collision')
        shutil.copyfile(before,after)
        check(sha(after)==g['sha256'][ext],f'{name} tape digest mismatch')
        if ext=='belief':
            samples = load(after)['samples']
            check(sum(r is not None for r in g['belief_revisions'])==len(samples) and
                  all(0 < len(s['events']) <= 37*1024 and len(s['events'])%37==0 for s in samples),
                  'invalid belief labels')
        if ext=='ppo':
            with gzip.open(after,'rb') as f:
                magic,reward,n = struct.unpack('<8siI',f.read(16))
            check(magic==b'BSPPO002' and reward==g['reward'] and n==g['decisions'] and n>0,
                  'expected signed PPO trajectory matching the game')


def training_rows(src, receipts, stage, job, schedule, ppo):
    summary = load(receipts/'summary.json')
    check(sha(receipts/'starts.jsonl')==summary['starts_sha256'], 'changed starts')
    starts = [json.loads(x) for x in (receipts/'starts.jsonl').read_bytes().splitlines()]
    accepted = [g for g in starts if g['accepted']]
    check(load(receipts/'batch.json')==dict(round=job['native_round'],games=accepted),
          'batch admission list mismatch')
    accept(starts,job,ppo)
    validate_stats(starts,job,summary,ppo)
    check(stat.S_ISDIR((src/'games').lstat().st_mode),'missing games folder')
    seen = set()
    original = None
    for g in starts:
        i = g['index']
        index = global_index(job,i)
        deal = schedule[i]
        compare(g,dict(block=i//2,split=i//2%10,starter=i%2,seed=deal['seed'],decks=deal['deck_variants']),
                'start')
        check(index//2%10 == g['split'] and i%2 == index%2, 'shifted split or starter')
        if 'error' in g:
            check(isinstance(g['error'],str) and not {'path','sha256','sizes'}.intersection(g),
                  'invalid failed game receipt')
        else:
            compare(g,dict(policy_seed=native.stream(g['seed'],0x706f6c),
                           game_index=native.stream(job['planner_seed'],i)), 'training RNG')
            check(g['reward'] in (-1,0,1) and len(g['seats'])==len(g['history'])==2 and
                  all(0 <= s['overrides'] <= s['completed'] <= s['attempts'] for s in g['seats']) and
                  all(h['broken']!='history_gap' for h in g['history']) and
                  0 <= g['visible_rows'] <= 72 and 0 <= g['leaf_rows'] <= 72 and
                  len(g['belief_revisions'])==10, 'invalid finished game receipt')
            path = Path(g['path'])
            if original is None:
                original = path.parent
            check(path.is_absolute() and path == original/str(i) and original.name=='games' and
                  '..' not in path.parts,'invalid source path')
            files_for_game(g,src/'games',stage/'games',index,ppo,seen)
            g['path'] = str(stage/'games'/str(index))
        g.update(index=index,block=index//2,native_index=i,shard=job['shard'])
    check(seen=={f.name for f in (src/'games').iterdir()},'extra game files')
    return starts, summary['seconds']


def interval(values):
    """Same 5,000 whole-deal resamples and nearest-rank endpoints as Servo."""
    n = len(values)
    if not n:
        return None
    gen = np.random.PCG64(42)
    samples = []
    for i in range(0,5000,64):
        raw = gen.random_raw((min(64,5000-i),n))
        low = (raw & 0xffffffff) * n
        high = (raw >> 32) * n + (low >> 32)
        remainder = ((high & 0xffffffff) << 32) | (low & 0xffffffff)
        check(not (remainder < ((1 << 64) % n)).any(), 'unexpected bootstrap rejection')
        samples.extend(values[(high >> 32).astype(np.int32)].mean(axis=1))
    samples.sort()
    return [float(values.mean()),float(samples[125]),float(samples[4874])]


def match_stats(rows, mode):
    scores = np.array([SCORE[r['outcome']] for r in rows]).reshape(-1,4)
    missing = np.array([r['outcome']=='unfinished' for r in rows]).reshape(-1,4)
    reasons = Counter(r['reason'] for r in rows if r['reason'] is not None)
    counts = Counter(r['outcome'] for r in rows)
    check(counts['unfinished']==sum(reasons.values()), 'missing failure reasons')
    n = len(rows)
    natural = scores[~missing]
    results = dict(games=n,wins=counts['win'],losses=counts['loss'],draws=counts['draw'],
                   unfinished=counts['unfinished'],score=float(scores.mean()),
                   natural_score=float(natural.mean()) if natural.size else None,
                   sensitivity=[float((scores+sign*.5*missing).mean()) for sign in (-1,1)])
    attempts = [a for r in rows for a in r['player']['attempts']]
    search = dict(attempts=len(attempts), completed=sum(a.get('failure') is None for a in attempts),
                  changed=sum(a['changed'] for a in attempts))
    opp = sum(r['opponent_attempts'] for r in rows)
    done = sum(r['opponent_completed'] for r in rows)
    if mode=='policy':
        check(not (attempts or opp), 'policy evaluation invoked search')
    else:
        check(min(done,search['completed'])>0, 'inactive search evaluation')
    return dict(deals=n//4,results=results,unfinished=dict(reasons),opponent_attempts=opp,
                opponent_completed=done,search=search,score_and_95pct=interval(scores.mean(axis=1)))


def match_rows(receipts, job, mode, digests):
    result = load(receipts/'result.json')
    seal = load(receipts/'complete.json')
    rows = sorted((json.loads(x) for x in (receipts/'games.jsonl').read_bytes().splitlines()),
                  key=lambda r:r['index'])
    n = job['target']*4
    check(len(rows)==n and seal['games']==n and seal['deals']==n//4 and
          [r['index'] for r in rows]==list(range(n)), 'missing or duplicate match')
    for row in rows:
        check((row['outcome']=='unfinished') == (row['reason'] is not None) and
              0 <= row['opponent_completed'] <= row['opponent_attempts'] and
              row['player']['changed']==sum(a['changed'] for a in row['player']['attempts']),
              'invalid match row')
    stats = match_stats(rows,mode)
    compare(result['search'],stats.pop('search'),'search counters')
    compare(result,dict(**stats,protocol_sha256=digests['protocol.json'],games_sha256=digests['games.jsonl']),
            'direct results')
    seconds = result['elapsed_seconds']
    check(math.isfinite(seconds) and seconds>0 and seconds==seal['elapsed_seconds'] and
          math.isclose(seal['games_per_hour'],n*3600/seconds) and
          seal['scores']=={'AB':stats['score_and_95pct']}, 'wrong match completion')
    for row in rows:
        i = row['index']
        row.update(index=global_index(job,i),native_index=i,shard=job['shard'])
    return rows,seconds


def json_lines(path, rows):
    with path.open('w') as f:
        for row in rows:
            print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
    return sha(path)


def seal_batch(stage,out,rows,rnd,elapsed):
    # pack.py validates absolute paths. Perform the full check inside the
    # private staging tree, then rebase just the receipts before publishing.
    summary = batch_stats(rows,elapsed)
    summary['seconds_basis'] = 'sum of native shard durations'
    games = [g for g in rows if g['accepted']]
    def publish():
        summary['starts_sha256'] = json_lines(stage/'starts.jsonl',rows)
        write(stage/'batch.json',dict(round=rnd,games=games))
        write(stage/'summary.json',summary)
    publish()
    report = pack.pack(stage)
    for g in rows:
        if 'error' not in g:
            g['path'] = str(out/'games'/str(g['index']))
    publish()
    for k in ('batch','summary'):
        report[k+'_sha'] = sha(stage/(k+'.json'))
    write(stage/'packed.json',report)
    return dict(starts=len(rows),accepted=len(games),packed=sha(stage/'packed.json'),
                split_counts=summary['split_counts'])


def seal_match(stage, rows, mode, elapsed):
    stats = match_stats(rows,mode)
    x = np.array([SCORE[r['outcome']] for r in rows]).reshape(-1,4)
    missing = np.array([r['outcome']=='unfinished' for r in rows]).reshape(-1,4)
    natural = x[~missing.any(1)]
    stats.update(games_sha256=json_lines(stage/'games.jsonl',rows),
                 protocol_sha256=sha(stage/'protocol.json'),elapsed_seconds=elapsed,
                 seconds_basis='sum of native shard durations',all_natural_deals=len(natural),
                 all_natural_block_score_and_95pct=interval(natural.mean(axis=1)) if len(natural) else None,
                 unfinished_as_losses_and_95pct=interval((x-.5*missing).mean(axis=1)),
                 unfinished_as_wins_and_95pct=interval((x+.5*missing).mean(axis=1)))
    write(stage/'result.json',stats)
    write(stage/'complete.json',dict(games=len(rows),deals=len(rows)//4,scores={'AB':stats['score_and_95pct']},
                                     elapsed_seconds=elapsed,games_per_hour=len(rows)*3600/elapsed,
                                     seconds_basis=stats['seconds_basis']))
    return dict(games=len(rows),score_and_95pct=stats['score_and_95pct'])


def merge(mode, player, control, model, out, rnd, domain, shards, inbox, total, opponent=None):
    player,control,model,inbox = (Path(x).resolve(strict=True) for x in (player,control,model,inbox))
    training = mode in native.TRAIN
    check((opponent is None)==training,'opponent required only for a match')
    out = Path(out).absolute()
    check(out.parent.resolve(strict=True)==out.parent and not os.path.lexists(out),
          'new output under a canonical path required')
    profile,catalog = release(control,player)
    decks = Catalog(control/'family-decks.json')
    identity = native.model_identity(model)
    native.check_model(identity,max(0,rnd-1) if training else rnd)
    if opponent:
        opponent = Path(opponent).resolve(strict=True)
    other = native.model_identity(opponent) if opponent else None
    jobs = [native.plan(mode,rnd,domain,shards,i,total) for i in range(shards)]
    check(jobs and {f.name for f in inbox.iterdir()}=={str(k) for k in range(shards)},
          'inbox must contain exactly one directory per logical shard')
    records, schedule, used = [],[],set()
    elapsed = 0.
    with TemporaryDirectory(prefix='.native-merge-',dir=out.parent) as tmp:
        stage = Path(tmp)/'batch'
        stage.mkdir()
        if training:
            (stage/'games').mkdir()
        for job in jobs:
            number = str(job['shard'])
            src = inbox/number
            receipts = stage/'original'/number
            digests = metadata(src,receipts,training)
            actual = load(receipts/'protocol.json')
            expected = protocol_expected(mode,profile,catalog,identity,other,job,digests['schedule.json'])
            compare(actual,expected,f'shard {number}')
            check(1<=actual['workers']<=48 and
                  hashlib.sha256(actual['source'].encode()).hexdigest()==native.SOURCES_SHA,
                  'workers or native sources changed')
            if not training:
                compare(actual['player'],identity,'candidate model')
                compare(actual['opponent'],other,'opponent model')
            deals = load(receipts/'schedule.json')
            decks.verify(deals,job,training,used)
            for d in deals:
                i = global_index(job,d['index'])
                schedule.append(dict(d,index=i,block_id=i//(2 if training else 4)))
            if training:
                rows,seconds = training_rows(src,receipts,stage,job,deals,mode=='ppo')
            else:
                rows,seconds = match_rows(receipts,job,mode,digests)
            records.extend(rows)
            elapsed += seconds
            job.update(workers=actual['workers'],seconds=seconds,files=digests)
        schedule.sort(key=lambda d:d['index'])
        records.sort(key=lambda g:g['index'])
        check([d['index'] for d in schedule]==list(range(len(schedule))) and
              len({g['index'] for g in records})==len(records),'invalid global schedule')
        write(stage/'schedule.json',schedule)
        protocol = dict(actual)
        for key in ('planner_seed','schedule_seed'):
            protocol.pop(key,None)
        protocol.update(round=rnd,domain=domain,shards=jobs,workers=sum(j['workers'] for j in jobs),
                        schedule=sha(stage/'schedule.json'),workers_basis='sum of logical worker slots')
        if training:
            protocol.update(target=total,reserves=len(schedule)-total,model_path=str(model))
        else:
            protocol.update(deals=total,player=dict(identity,path=str(model)),opponent=dict(other,path=str(opponent)))
        write(stage/'protocol.json',protocol)
        if training:
            result = seal_batch(stage,out,records,rnd,elapsed)
            if mode=='ppo':
                check(result['accepted']==total and result['split_counts']==[total//10]*10,
                      'invalid combined PPO budget')
        else:
            result = seal_match(stage,records,mode,elapsed)
        files = native.BATCH_FILES if training else native.MATCH_FILES
        result.update(version=1, mode=mode, round=rnd, domain=domain, target=total,
                      files={k:sha(stage/k) for k in files},shards=shards,seconds=elapsed,
                      seconds_basis='sum of native shard durations', merger=sha(__file__),
                      runner=sha(native.__file__), manifest=identity['manifest_sha256'])
        write(stage/'merged.json',result)
        stage.rename(out)
    return result


if __name__=='__main__':
    print(json.dumps(merge(**vars(native.arguments(False).parse_args()))))
