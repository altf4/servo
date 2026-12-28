"""Consume one verified, local C self-play batch. No collection or data transfers.

Round 000 adapts only the value head. Rounds 001..125 continue the same Adam
state. A round is published by one directory rename after inference parity
and a full checkpoint round trip. The caller owns the input batch lifetime.
"""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

if '--smoke' in sys.argv:
    # The laptop CPU wheel uses distro SymPy, after the venv's NumPy.
    sys.path.append('/usr/lib/python3/dist-packages')

import numpy as np
import torch
from torch.nn import functional as F

# Support the repository layout and the standalone learner bundle.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import assets
from assets import check, load, sha, write
import belief
import calibrate
import pack
import policy
import train
import trunk
import value
import verify


PINS = {
    'lock.json': 'e86d15133b7e27566930b9994402790ce92cdf03781bb82b5d5520a3f3641606',
    'C/epoch-10/complete.json': '89ee19d3d84680813fe1b946c2c5663c4a9f96bc22c78a56a11048729ae558cc',
    'C/round-00/complete.json': '7e03c9dfc088dfdb917c2ba4b3d9a004ffbe5e13a1fcc5acb37f3fc22b484cbe',
}
WARMUP = dict(epochs=4, lr=.0003, batch=512, clip=1.)
ROUNDS = 125
TARGET = 1000


def model_files(folder, info):
    """Bind both the native manifest and the separately loaded value files."""
    receipt = info['player']
    manifest = load(folder/'assets/manifest.json')
    check(receipt == load(folder/'receipt.json') and receipt['arm'] == info['arm'] == 'C'
          and receipt['round'] == info['round'] == manifest['rl']['round']
          and manifest['rl']['branch'] == 'C' and manifest['shared_leaf'] is True
          and receipt['schema'] == assets.BASE_SHA
          and sha(folder/'assets/manifest.json') == receipt['manifest']
          and receipt['files'] == manifest['files']
          and set(receipt['files']) == {'encoder.json', 'semantics.json', 'tables.json',
                                        'graph.json', 'bank.json', 'weights.f32'}, 'player receipt')
    for name, digest in receipt['files'].items():
        check(sha(folder/'assets'/name) == digest, 'player file changed '+name)
    outcomes = {k+'.json': sha(folder/'outcome-v1'/(k+'.json')) for k in ('visible','board','sampled')}
    check(receipt['value'] == outcomes['sampled.json']
          and load(folder/'assets/bank.json')['corrections'] == info['corrections']
          and load(folder/'outcome-v1/sampled.json')['temperature'] == info['temperature'],
          'player calibration changed')
    return dict(model=manifest, manifest_sha256=receipt['manifest'], values=outcomes)


def imitation(root, player):
    for path, expected in PINS.items():
        check(sha(root/path) == expected, 'imitation receipt changed '+path)
    lock = load(root/'lock.json')
    epoch = load(root/'C/epoch-10/complete.json')
    export = load(root/'C/round-00/complete.json')
    check(epoch['arm'] == 'C' and epoch['epoch'] == 10 and epoch['lock'] == PINS['lock.json']
          and epoch['digest'] == export['digest'] and export['round'] == 0
          and lock['settings'] == train.SETTINGS and sha(root/'C/epoch-10/state.pt') == epoch['checkpoint'],
          'wrong C starting weights or configuration')
    model_files(root/'C/round-00/model', export)
    for module in (assets, belief, train, pack, verify, calibrate, policy, trunk, value):
        path = Path(module.__file__)
        check(sha(path) == lock['training'][path.name], 'training code changed '+path.name)
    check(sha(belief.ref.__file__) == lock['training']['belief_reference.py']
          and sha(os.environ['LIBPOLICY']) == lock['libpolicy']
          and sha(player) == lock['player'], 'changed runtime')
    return lock, epoch, export


def adam_identity(model):
    """Include steps, moments and group settings, in registered parameter order."""
    state = model.opt.state_dict()
    groups = state['param_groups']
    h = hashlib.sha256(json.dumps(groups, sort_keys=True, allow_nan=False).encode())
    steps = []
    for i, item in sorted(state['state'].items()):
        check(set(item) == {'step','exp_avg','exp_avg_sq'}, 'unexpected Adam state')
        steps.append(int(item['step'].item()))
        for name, x in sorted(item.items()):
            arr = x.detach().cpu().numpy()
            check(np.isfinite(arr).all(), 'nonfinite Adam '+name)
            h.update(str((i, name, arr.shape, arr.dtype.str)).encode())
            h.update(arr.tobytes())
    return dict(sha256=h.hexdigest(), parameters=len(steps), steps=max(steps, default=0),
                learning_rates=[g['lr'] for g in groups])


def load_state(m, folder, info):
    m.load(folder/'state.pt', info['checkpoint'])
    check(train.digest(m.p) == info['digest'], 'checkpoint parameter digest')
    if 'optimizer' in info:
        check(adam_identity(m) == info['optimizer'], 'optimizer did not round trip')


def value_only(name):
    return name.startswith('views.value.') or name == 'views.zone'


def warmup(m, root, status):
    """One pass visits every fitting row once. Give each view half the loss."""
    shard = value.Shard(root, m.device)
    indices = [np.flatnonzero(shard.info[:,3] == view) for view in (0,1)]
    sizes = list(map(len, indices))
    n = math.ceil(sum(sizes)/WARMUP['batch'])
    check(0 < n <= min(sizes) and np.all(shard.info[:,4] < 8), 'warmup split or size')
    frozen = {k: v for k,v in m.p.items() if not value_only(k)}
    head = {k: v for k,v in m.p.items() if value_only(k)}
    check(len(head) == 9 and all(v.requires_grad for v in m.p.values()), 'unexpected C value head')
    original = train.digest(frozen)
    before = train.digest(head)
    optimizer = torch.optim.Adam(head.values(), lr=WARMUP['lr'], fused=m.device.type == 'cuda')
    epochs = []
    try:
        for param in frozen.values():
            param.requires_grad_(False)
        for epoch in range(1, WARMUP['epochs']+1):
            rng = np.random.default_rng(42 + epoch)
            shuffled = [np.array_split(rng.permutation(ix), n) for ix in indices]
            total = torch.zeros(2, dtype=torch.float64, device=m.device)
            for a,b in zip(*shuffled, strict=True):
                optimizer.zero_grad(set_to_none=True)
                x,y = shard.inputs(m.p, np.concatenate((a,b)))
                z = value.logits(m.p, 'C', x, m.scale)
                losses = F.binary_cross_entropy_with_logits(z,y,reduction='none')
                sums = torch.stack([losses[:len(a)].sum(),losses[len(a):].sum()])
                total += sums.detach()
                loss = (sums[0]/len(a) + sums[1]/len(b))*.5
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(head.values()), WARMUP['clip'], error_if_nonfinite=True)
                optimizer.step()
            row = dict(epoch=epoch, steps=n, rows=sizes, ce=(total.cpu().numpy()/sizes).tolist())
            epochs.append(row)
            status('value warmup', **row)
    finally:
        for param in frozen.values():
            param.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
    check(train.digest(frozen) == original and train.digest(head) != before, 'invalid value-only update')
    # Discard the imitation and value-only optimizers. This empty Adam is the
    # parent of every subsequent PPO update, including after a process restart.
    m.optimizer(True)
    return dict(frozen_digest=original, before=before, after=train.digest(head), epochs=epochs)


def inputs(args, parent_model, previous_seeds):
    """The merge checked each raw shard. Recheck what the learner actually reads."""
    root = args.batch
    check(sha(root/'packed.json') == args.packed_sha, 'wrong packed batch')
    report = pack.validate(root)
    seal = load(root/'merged.json')
    files = {name:sha(root/name) for name in ('batch.json','protocol.json','summary.json',
                                              'starts.jsonl','schedule.json')}
    protocol = load(root/'protocol.json')
    summary = load(root/'summary.json')
    batch = load(root/'batch.json')
    games = batch['games']
    warm = args.round == 0
    n = protocol['target']
    check(n == TARGET or (args.smoke and 20 <= n <= TARGET and n % 20 == 0), 'game budget')
    expected = dict(**parent_model, mode='warmup' if warm else 'ppo',
                    domain=args.domain, round=args.round, seed=42, binary=sha(args.player),
                    catalog=sha(args.control/'family-decks.json'), selection='sampled',
                    temperature=.5, both_seats='self-play', schedule=sha(root/'schedule.json'))
    for name, wanted in expected.items():
        check(protocol[name] == wanted, 'wrong frozen collection input '+name)
    check(seal['version'] == 1 and seal['files'] == files and seal['manifest'] == expected['manifest_sha256']
          and seal['packed'] == args.packed_sha and seal['shards'] == len(protocol['shards'])
          and all(seal[k] == protocol[k] for k in ('mode','round','domain','target'))
          and all(seal[k] == summary[k] for k in ('starts','accepted','split_counts')),
          'wrong merged collection receipt')
    settings = load(args.control/'control.json')['player']
    if warm:
        settings['mode'] = 'policy'
    check(protocol['settings'] == settings and batch['round'] == args.round, 'search settings or round')
    check(sha(root/'starts.jsonl') == summary['starts_sha256'], 'changed collection log')
    with (root/'starts.jsonl').open() as f:
        starts = [json.loads(r) for r in f]
    check(games == [g for g in starts if g['accepted']] and summary['starts'] == len(starts)
          and len({g['index'] for g in starts}) == len(starts)
          and len(games) == summary['accepted'] == report['games'], 'accepted game list')
    schedule = load(root/'schedule.json')
    seeds = [d['seed'] for d in schedule[::2]]
    check(len(schedule) == len(set(seeds))*2 and not previous_seeds.intersection(seeds),
          'deal seed reused within or across rounds')
    for i,d in enumerate(schedule):
        check(d['index'] == i and d['seed'] == seeds[i//2]
              and d['block_id'] == i//2, 'deal pairing')
    accepted = {g['index'] for g in games}
    counts = [0]*10
    for g in games:
        i = g['index']
        check(0 <= i < len(schedule) and g['block'] == i//2 and g['starter'] == i%2
              and g['split'] == i//2%10 and g['seed'] == seeds[i//2]
              and g['decks'] == schedule[i]['deck_variants']
              and (warm or (i^1) in accepted) and g['reward'] in (-1,0,1), 'wrong deal or split')
        counts[g['split']] += 1
    check(counts == summary['split_counts'] and min(counts) > 0, 'missing split')
    if warm:
        check(len(starts) == n and summary['attempts'] == 0
              and (args.smoke or min(counts) >= n*.08), 'incomplete warmup')
    else:
        check(counts == [n//10]*10 and summary['completed'] > 0 and min(summary['per_seat']) > 0,
              'unbalanced PPO or missing search')
    info = np.load(root/'packed/info.npy', allow_pickle=False)
    check(info.shape == (report['rows'],6) and info.dtype == np.int64
          and np.isin(info[:,2:4],[0,1]).all(), 'bad value labels')
    offset = 0
    for g in games:
        nvis, nfull = g['visible_rows'], g['leaf_rows']
        rows = info[offset:offset+nvis+nfull]
        check(len(rows) == nvis+nfull and np.all(rows[:,0] == g['index'])
              and np.all(rows[:,4] == g['split']) and rows[:,3].sum() == nfull
              and np.all(rows[:,5] == g['reward']*(1-2*rows[:,2])), 'packed value split or result')
        offset += len(rows)
    check(offset == len(info) and report['n'] == 2*np.count_nonzero(info[:,4] < 8),
          'incorrect fitting coverage')
    fit = [g for g in games if g['split'] < 8]
    return dict(packed=args.packed_sha, merged=sha(root/'merged.json'),
                protocol=report['protocol_sha'], tapes=report['tape_sha'], schedule=expected['schedule'],
                summary=report['summary_sha'], batch=report['batch_sha'], seeds=seeds,
                starts=len(starts), accepted=len(games), fitting=len(fit), development=counts[8],
                holdout=counts[9], decisions=sum(g['decisions'] for g in fit),
                histories=sum(r is not None for g in fit for r in g['belief_revisions']),
                signed_baseline=None if warm else 'BSPPO002, 2*p-1',
                search={k:summary[k] for k in ('attempts','completed','overrides','per_seat')})


def ppo(m, root, rnd, ds, expected, status):
    """All policy rows, reader prefixes and value labels come from splits 0–7."""
    with policy.PPO(train.paths([root], 'ppo')) as source:
        check(source.stats['games'] == expected['fitting'] and source.n == expected['decisions'],
              'signed PPO count')
        status('checking native proposal probabilities', **source.stats)
        proof = source.verify(m.p)
        check(proof['cpu_bit_exact_options'] == source.stats['options'], 'incomplete replay')
        status('verified on-policy proposals', **proof)
        epochs = []
        for e in range(1, train.SETTINGS['ppo_epochs']+1):
            row = m.improve(source, [root], ds, e, rnd,
                            progress=lambda x:status('training', stats=x))
            check(row['kl']['accepted'] and row['policy']['samples'] == source.n, 'failed PPO update')
            epochs.append(row)
            status('epoch complete', epoch=e, policy=row['policy'], kl=row['kl'],
                   rejected=len(row['rejected']), rates=row['learning_rates'])
        return dict(tapes=source.stats, replay=proof, epochs=epochs)


def evaluation(m, root, rnd, status):
    development = value.predict(m.p, 'C', [root], m.scale, 8)
    temp = value.temperature(development)
    check(math.isfinite(temp) and .25 <= temp <= 10, 'invalid value temperature')
    # Fit one temperature for the shared pair of views. Keep the reader
    # corrections fixed at the calibrated parent with only 100 dev games.
    heldout = value.predict(m.p, 'C', [root], m.scale, 9)
    report = {}
    for name, data in [('development',development), ('holdout',heldout)]:
        check(np.isfinite(data).all(), 'nonfinite value predictions')
        metrics = value.metrics(data, temp)
        check(set(metrics) == {'visible','complete'}, 'missing view')
        for j,key in enumerate(('visible','complete')):
            metrics[key]['games'] = int(len(np.unique(data[data[:,1] == j,0])))
        report[name] = metrics
    full = report['holdout']
    skill = all(v['brier'] < v['base_brier'] and v['cross_entropy'] < math.log(2)
                for v in full.values())
    status('value evaluation', temperature=temp, skill=skill, **report)
    if rnd:
        with closing(belief.Dataset(train.paths([root], 'belief', 9))) as test:
            report['reader'] = m.reader.evaluate(m.p, 'C', test, batch_size=64)
    return temp, report, skill


def export(m, dest, rnd, parent, temp):
    """Record the frozen parent in the deployed manifest, as well as the receipt."""
    player = m.export(dest, rnd, temp, parent['corrections'])
    path = dest/'assets/manifest.json'
    manifest = load(path)
    manifest['rl'].update(parent=parent['player']['manifest'],
                          initialization='value-warmup' if not rnd else 'ppo')
    write(path, manifest)
    player['manifest'] = sha(path)
    write(dest/'receipt.json', player)
    return player


def directory(run, rnd):
    return run/f'round-{rnd:03}'


def chain(args, config, base):
    """Audit all small receipts. The immediately preceding tensors are checked on load."""
    parent = base
    link = PINS['C/round-00/complete.json']
    path = args.imitation/'C/round-00'
    seeds = set()
    for k in range(args.round):
        path = directory(args.run, k)
        receipt = load(path/'complete.json')
        check(receipt['round'] == k and receipt['config'] == config
              and receipt['parent'] == link and receipt['parent_digest'] == parent['digest']
              and receipt['parent_manifest'] == parent['player']['manifest']
              and receipt['corrections'] == base['corrections'], 'changed round history')
        ordered = receipt['input']['seeds']
        check(len(ordered) == len(set(ordered)) and not seeds.intersection(ordered), 'reused deal seeds')
        seeds.update(ordered)
        parent = receipt
        link = sha(path/'complete.json')
    return path, parent, link, seeds


def run(args, status):
    started = time.monotonic()
    rnd = args.round
    status('checking parent')
    lock, epoch, base = imitation(args.imitation, args.player)
    config = dict(version=1, branch='C', seed=42, domain=args.domain, smoke=args.smoke,
                  imitation=PINS, learner=sha(__file__), warmup=WARMUP, rounds=ROUNDS,
                  settings=train.SETTINGS, torch=str(torch.__version__), cuda=torch.version.cuda,
                  reader_corrections='frozen', value_temperature='self-play development')
    path, parent, link, seeds = chain(args, config, base)
    parent_model = model_files(path/'model', parent)
    target = directory(args.run, rnd)
    if target.is_dir():
        info = load(target/'complete.json')
        check(info['parent'] == link and info['input']['packed'] == args.packed_sha
              and info['round'] == rnd and info['config'] == config
              and sha(target/'state.pt') == info['checkpoint'], 'committed round conflict')
        model_files(target/'model', info)
        status('already committed', receipt=sha(target/'complete.json'))
        return
    status('validating self-play batch')
    data = inputs(args, parent_model, seeds)
    free = shutil.disk_usage(args.run).free
    check(free > 512*2**20, 'insufficient disk for round')
    status('restoring checkpoint', fitting=data['fitting'], development=data['development'],
           holdout=data['holdout'], decisions=data['decisions'], free_bytes=free)
    reader = belief.Reader(args.control, 'cpu' if args.smoke else 'cuda')
    m = train.Model('C', assets.Assets(args.control), reader, lock['values']['scale'])
    load_state(m, path if rnd else args.imitation/'C/epoch-10', parent if rnd else epoch)
    previous = adam_identity(m)
    if rnd:
        check(previous == parent['optimizer'], 'PPO optimizer continuity')
    with closing(belief.Dataset(train.paths([args.batch], 'belief'))) as ds:
        check(ds.games == data['fitting'] and len(ds) == data['histories'], 'reader split')
        status('training started', histories=len(ds), optimizer=previous)
        update = ppo(m, args.batch, rnd, ds, data, status) if rnd else warmup(m, args.batch, status)
        current = adam_identity(m)
        steps = sum(v['steps'] for v in update['epochs'])
        check(current['steps'] == (previous['steps']+steps if rnd else 0), 'optimizer step drift')
        temp, scores, skill = evaluation(m, args.batch, rnd, status)
        check(rnd or args.smoke or skill, 'warmup failed heldout value skill gate')
        status('checking export')
        # The staging folder is on the same filesystem as the atomic publication.
        with tempfile.TemporaryDirectory(dir=args.run, prefix=f'.round-{rnd:03}-') as tmp:
            stage = Path(tmp)
            model = stage/'model'
            player = export(m, model, rnd, parent, temp)
            parity = verify.parity(args.player, m, model, [args.batch], ds, temp)
            check(not parity['fixture_only'] and parity['leaf_states'] > 0, 'no complete-hand parity')
            info = dict(arm='C', round=rnd, config=config, parent=link,
                        parent_digest=parent['digest'], parent_manifest=parent['player']['manifest'],
                        input=data, histories=ds.raw_sha256, update=update,
                        initial_optimizer=previous, optimizer=current, temperature=temp,
                        corrections=parent['corrections'], values=scores, skill=skill, parity=parity,
                        player=player, digest=train.digest(m.p), checkpoint=m.save(stage/'state.pt'))
            model_files(model, info)
            load_state(m, stage, info)
            info.update(seconds=time.monotonic()-started, peak_cuda_bytes=(
                0 if args.smoke else torch.cuda.max_memory_allocated(m.device)))
            write(stage/'complete.json', info)
            stage.rename(target)
    status('round committed', receipt=sha(target/'complete.json'), digest=info['digest'],
           checkpoint=info['checkpoint'], manifest=player['manifest'], seconds=info['seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('imitation','run','batch','player'):
        parser.add_argument('--'+k, type=lambda path:Path(path).resolve(), required=True)
    parser.add_argument('--domain', type=int, required=True)
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--packed-sha', required=True)
    parser.add_argument('--smoke', action='store_true', help='disposable CPU integration test')
    args = parser.parse_args()
    args.control = Path(os.environ['CONTROL']).resolve()
    check(0 <= args.round <= ROUNDS and 0 <= args.domain < 2**64, 'round or domain')
    if args.smoke:
        check(args.run.is_relative_to(Path(os.environ['TMPDIR']).resolve()), 'smoke outside scratch')
    args.run.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not args.smoke:
        torch.cuda.set_per_process_memory_fraction(.4)

    def status(event, **fields):
        row = dict(event=event, round=args.round, time=time.time(), **fields)
        write(args.run/'progress.json', row)
        with (args.run/'history.jsonl').open('a') as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(json.dumps(row, allow_nan=False)[:1400], flush=True)

    with (args.run/'learner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args, status)
        except Exception as e:
            status('learner failed', error=str(e))
            raise


if __name__ == '__main__':
    main()
