"""Audit a transferred warmup directory and publish a local, fully repacked copy.

The destination is a full path ending in batch-01 through batch-60. Supply
trusted paths for the local release, executable and generator. Recorded remote
paths are checked as strings, never opened. --verify-only makes no changes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
from tempfile import TemporaryDirectory

import numpy as np

from assets import BASE_SHA, check, load, sha, write
import pack

TARGET = 1000
WORKERS = 48
DOMAIN = 262612
META = ('batch.json', 'protocol.json', 'summary.json', 'schedule.json', 'starts.jsonl')
MASK = (1 << 64) - 1


def stream(root, label):
    # Same SplitMix64 streams as Servo's native schedule, independently replayed.
    x = (root + 0x9E3779B97F4A7C15 * (label + 1)) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def schedule(catalog, seed):
    families = catalog['families']
    total = sum(f['weight'] for f in families)

    def draw(seed):
        rng = np.random.PCG64(seed)
        def index(n):
            while True:
                prod = int(rng.random_raw()) * n
                if (prod & MASK) >= (1 << 64) % n:
                    return prod >> 64
        ticket = index(total)
        for f in families:
            if ticket < f['weight']:
                variants = f['variants']
                return f['id'], variants[index(len(variants))]['id']
            ticket -= f['weight']
        raise ValueError('deck ticket')

    for block in range(TARGET // 2):
        game_seed = stream(seed, block)
        decks, variants = map(list, zip(*(draw(stream(game_seed, 0x6465636b + s)) for s in (0, 1))))
        for starter in (0, 1):
            yield dict(index=2*block+starter, block_id=block, starting_player=f'P{starter}',
                       learner_seat=0, decks=decks, deck_variants=variants, seed=game_seed)


def regular(path, max_size):
    attr = path.lstat()
    check(stat.S_ISREG(attr.st_mode) and 0 < attr.st_size <= max_size, f'invalid file {path}')
    return attr.st_size


def trusted_inputs(control, generator, player, rnd):
    check(sha(control/'base-model.json') == BASE_SHA, 'wrong release')
    files = load(control/'base-model.json')['files']
    for name in ('verify/mirror/protocol.json','family-decks.json','control.json'):
        check(sha(control/name) == files[name], f'modified Control input {name}')
    opposition = load(control/'verify/mirror/protocol.json')['opponent']
    check(opposition['settings'] == load(control/'control.json')['player'], 'wrong profile')
    gen = load(generator/'receipt.json')
    manifest = load(generator/'assets/manifest.json')
    check(gen['schema'] == BASE_SHA and gen['arm'] == 'generator' and gen['round'] == 0
          and gen['files'] == manifest['files'] and gen['manifest'] == sha(generator/'assets/manifest.json')
          and manifest['rl']['branch'] == 'generator', 'wrong generator')
    for file,digest in gen['files'].items():
        check(Path(file).name == file and sha(generator/'assets'/file) == digest, f'generator {file}')
    values = {f+'.json':sha(generator/'outcome-v1'/(f+'.json')) for f in ('visible','board','sampled')}
    check(gen['value'] == values['sampled.json'], 'generator value')
    seed = stream(stream(stream(42,0x7761726d7570),DOMAIN),rnd)
    protocol = dict(build='warmup', mode='warmup', round=rnd, domain=DOMAIN, seed=42,
                    target=TARGET, workers=WORKERS, seconds=180, reserves=0, both_seats='self-play',
                    selection='sampled', temperature=.5, control=opposition, catalog=files['family-decks.json'],
                    settings=dict(opposition['settings'], mode='policy'), model=manifest,
                    values=values, manifest_sha256=gen['manifest'], binary=sha(player),
                    schedule_seed=seed, planner_seed=stream(seed,0x706c616e),
                    split='block_id modulo 10, train 0-7, development 8, holdout 9')
    return protocol


def remote_path(raw):
    p = Path(raw)
    check(p.is_absolute() and '..' not in p.parts and str(p) == raw, 'invalid recorded absolute path')
    return p


def verify(source, dest, control, generator, player):
    match = re.fullmatch(r'batch-(\d{2})',dest.name)
    check(dest.is_absolute() and match and 1 <= int(match[1]) <= 60, 'expected absolute batch-NN path')
    rnd = int(match[1])
    for d in (source,source/'games'):
        check(stat.S_ISDIR(d.lstat().st_mode), f'invalid source directory {d}')
    names = list(META)
    if os.path.lexists(source/'packed.json'):
        names.append('packed.json')
    digests = {}
    for name in names:
        regular(source/name,64*2**20)
        digests[name] = sha(source/name)
    protocol = load(source/'protocol.json')
    expected = trusted_inputs(control,generator,player,rnd)
    expected['schedule'] = digests['schedule.json']
    for k,v in expected.items():
        check(protocol[k] == v, f'protocol mismatch {k}')
    remote_path(protocol['model_path'])
    for path in (player.with_name('native.sha256'),player.with_name('sources.sha256')):
        if path.is_file():
            check(protocol['source'] == path.read_text(), 'source inventory mismatch')
            break
    else:
        inventory = protocol['source'].encode()
        check(len(inventory) > 1024 and inventory in player.read_bytes(), 'unrecognized source inventory')
    ordered = load(source/'schedule.json')
    check(ordered == list(schedule(load(control/'family-decks.json'),expected['schedule_seed'])),
          'incorrect deal schedule')
    summary = load(source/'summary.json')
    batch = load(source/'batch.json')
    check(summary['starts_sha256'] == digests['starts.jsonl'], 'changed starts')
    starts = [json.loads(row) for row in (source/'starts.jsonl').read_bytes().splitlines()]
    games = [g for g in starts if g['accepted']]
    check(len(starts) == TARGET and games and batch == dict(round=rnd, games=games), 'admission mismatch')
    original = remote_path(games[0]['path']).parent.parent
    reasons = Counter()
    tapes = set()
    tape_sha = hashlib.sha256()
    for i,(g,d) in enumerate(zip(starts,ordered,strict=True)):
        check(g['index'] == i and g['seed'] == d['seed'] and g['block'] == i//2
              and g['split'] == i//2 % 10 and g['decks'] == d['deck_variants']
              and g['starter'] == i%2 and g['accepted'] is ('error' not in g), f'invalid start {i}')
        if not g['accepted']:
            check('path' not in g and isinstance(g['error'],str), 'bad exclusion')
            reasons[g['error']] += 1
            continue
        check(remote_path(g['path']) == original/'games'/str(i), f'invalid path {i}')
        check(g['policy_seed'] == stream(g['seed'],0x706f6c)
              and g['game_index'] == stream(expected['planner_seed'],i)
              and g['reward'] in (-1,0,1) and len(g['seats']) == len(g['history']) == 2
              and all(h['broken'] != 'history_gap' for h in g['history'])
              and all(s[k] == 0 for s in g['seats'] for k in ('attempts','completed','overrides'))
              and 0 <= g['visible_rows'] <= 72 and 0 <= g['leaf_rows'] <= 72
              and len(g['belief_revisions']) == 10 and g['bytes'] == sum(g['sizes'].values())
              and set(g['sizes']) == set(g['sha256']) == {'views','belief'}, f'bad warmup record {i}')
        for ext in ('belief','views'):
            name = f'{i}.{ext}'
            path = source/'games'/name
            check(regular(path,16*2**20) == g['sizes'][ext] and sha(path) == g['sha256'][ext],
                  f'damaged tape {name}')
            tapes.add(name)
            tape_sha.update(bytes.fromhex(g['sha256'][ext]))
        samples = load(source/'games'/f'{i}.belief')['samples']
        check(len(samples) == sum(x is not None for x in g['belief_revisions'])
              and all(0 < len(s['events']) <= 37*1024 and len(s['events'])%37 == 0 for s in samples),
              f'belief row count {i}')
    check(tapes == {p.name for p in (source/'games').iterdir()}, 'unexpected tape names')
    def total(k):
        return sum(g[k] for g in games)
    stats = dict(accepted=len(games), starts=TARGET, finished=len(games), reasons=dict(reasons),
                 decisions=total('decisions'), bytes=total('bytes'), attempts=0, completed=0,
                 steps=sum(g['controller']['steps'] for g in games), overrides=0, per_seat=[0,0],
                 peak_worker_kib=max(g['peak_kib'] for g in games),
                 split_counts=[sum(g['split']==j for g in games) for j in range(10)],
                 visible_rows=total('visible_rows'), leaf_rows=total('leaf_rows'),
                 belief_rows=[sum(r is not None for g in games for r in g['belief_revisions'][j:j+5])
                              for j in (0,5)])
    check(min(stats['belief_rows']) > 0 and min(stats['visible_rows'],stats['leaf_rows']) > 0,
          'missing supervision')
    for k,v in stats.items():
        check(summary[k] == v, f'summary mismatch {k}')
    t = summary['seconds']
    check(math.isfinite(t) and t > 0 and math.isclose(summary['games_per_minute'],len(games)*60/max(.001,t)),
          'incorrect elapsed rate')
    if 'packed.json' in names:
        previous = load(source/'packed.json')
        check(previous['tape_sha'] == tape_sha.hexdigest() and previous['games'] == len(games)
              and all(previous[k+'_sha'] == digests[k+'.json'] for k in ('batch','summary','protocol')),
              'incorrect packed receipt')
    return dict(version=1,original_path=str(original),original_generator=protocol['model_path'],
                destination=str(dest),generator=str(generator),binary=protocol['binary'],
                manifest=protocol['manifest_sha256'],round=rnd,tapes=len(tapes),tape_sha=tape_sha.hexdigest(),
                original=digests,summary=stats,importer=sha(__file__))


def rebase(stage, destination, generator):
    receipts = stage/'original'
    starts = [json.loads(row) for row in (receipts/'starts.jsonl').read_bytes().splitlines()]
    with (stage/'starts.jsonl').open('w') as fp:
        for i,g in enumerate(starts):
            if g['accepted']:
                g['path'] = str(destination/'games'/str(i))
            print(json.dumps(g,separators=(',',':'),allow_nan=False),file=fp)
    batch = load(receipts/'batch.json')
    batch['games'] = [g for g in starts if g['accepted']]
    write(stage/'batch.json',batch)
    summary = load(receipts/'summary.json')
    summary['starts_sha256'] = sha(stage/'starts.jsonl')
    write(stage/'summary.json',summary)
    protocol = load(receipts/'protocol.json')
    protocol['model_path'] = str(generator)
    write(stage/'protocol.json',protocol)


def import_batch(source, dest, control, generator, player, verify_only=False):
    result = verify(source,dest,control,generator,player)
    if verify_only:
        return result
    check(dest.parent.resolve(strict=True) == dest.parent and not os.path.lexists(dest),
          'destination must be a new path under a canonical directory')
    with TemporaryDirectory(dir=dest.parent,prefix='.'+dest.name+'.import-') as scratch:
        stage = Path(scratch)/'batch'
        receipts = stage/'original'
        receipts.mkdir(parents=True)
        for name,digest in result['original'].items():
            shutil.copyfile(source/name,receipts/name)
            check(sha(receipts/name) == digest, 'receipt changed during transfer')
        shutil.copyfile(receipts/'schedule.json',stage/'schedule.json')
        (stage/'games').mkdir()
        starts = load(receipts/'batch.json')['games']
        for g in starts:
            for ext in ('views','belief'):
                name = f"{g['index']}.{ext}"
                shutil.copyfile(source/'games'/name,stage/'games'/name)
        # Pack against staging paths first. Only path-dependent metadata digests
        # change at publication. Numerical arrays never contain filesystem paths.
        rebase(stage,stage,generator)
        packed = pack.pack(stage)
        check(packed['tape_sha'] == result['tape_sha'], 'changed tapes during transfer')
        if 'packed.json' in result['original']:
            previous = load(receipts/'packed.json')
            for k in ('games','rows','tapes','tape_sha','n','digests'):
                check(previous[k] == packed[k], f'repack differs for {k}')
        rebase(stage,dest,generator)
        for k in ('batch','summary','protocol'):
            packed[k+'_sha'] = sha(stage/(k+'.json'))
        write(stage/'packed.json',packed)
        check(pack.validate(stage,verify_tapes=False) == packed,'rebase validation')
        result['published'] = {name:sha(stage/name) for name in (*META,'packed.json')}
        write(stage/'import.json',result)
        check(not os.path.lexists(dest), 'destination already exists')
        stage.rename(dest)
    check(not Path(scratch).exists(), 'import scratch remains')
    check(pack.validate(dest) == packed, 'publication validation')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--control',type=Path,default=os.getenv('CONTROL'))
    ap.add_argument('--player',type=Path,default=os.getenv('WARMUP_PLAYER','./belief-search'))
    ap.add_argument('--generator',type=Path)
    args = ap.parse_args()
    if not args.control:
        ap.error('set CONTROL or pass --control')
    def stop(signum,frame):
        raise SystemExit(128+signum)
    for sig in (signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,stop)
    gen = (args.generator or args.dest.parent/'generator').resolve(strict=True)
    result = import_batch(args.source,args.dest,args.control,gen,args.player.resolve(strict=True),args.verify_only)
    print(json.dumps(result,separators=(',',':'),allow_nan=False))


if __name__ == '__main__':
    main()
