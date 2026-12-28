"""Collect a small local batch from a fresh random actor. Run in private TMPDIR."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import analyze
import collect
import pack
import policy
from assets import Assets, check, load, sha, write, PREFIX


def reject_mutation(path, validate, expected):
    with path.open('r+b') as fp:
        x = fp.read(1)
        fp.seek(0)
        fp.write(bytes([x[0] ^ 1]))
        fp.flush()
        try:
            validate()
        except ValueError as e:
            check(str(e) == expected, str(e))
        else:
            raise AssertionError('Accepted corruption of ' + path.name)
        finally:
            fp.seek(0)
            fp.write(x)


def smoke(args, scratch):
    model = scratch/'random'
    dest = scratch/'batch'
    assets = Assets(args.control)
    p = {}
    policy.init_policy(p,assets.tables,'cpu')
    data = np.concatenate([p[key].detach().numpy()[:shape[0]].ravel()
                           for key,(off,shape) in sorted(assets.tables.items(),key=lambda kv:kv[1][0])
                           if off < PREFIX])
    gen = assets.export_generator(model, data, assets.tables)
    check(sha(model/'assets/weights.f32') == gen['files']['weights.f32'], 'bad weights')
    # Production checks the WSL disk and C: drive for the whole 60k collection.
    # This local, disposable test runs on a small tmpfs.
    check(shutil.disk_usage(scratch).free > 2**30, 'insufficient scratch space')
    with patch.object(collect, 'space', return_value=shutil.disk_usage(scratch).free / 2**30):
        report = collect.collect(args.player,args.control,model,dest,'warmup',args.starts,1,26261299,args.workers)
    check(pack.validate(dest) == report and report['games'] >= 8, 'insufficient verified games')
    catalog, files, profile = analyze.reference(args.control)
    proto = load(dest/'protocol.json')
    check(proto['control'] == profile and proto['catalog'] == files['family-decks.json']
          and proto['settings'] == dict(profile['settings'], mode='policy'), 'changed player settings')
    seeds, schedules = analyze.training_seeds([dest],catalog)
    check(len(seeds)*2 == args.starts and schedules == [proto['schedule']], 'invalid deal draws')
    ids = np.load(dest/'packed/ids.npy',allow_pickle=False)
    check(0 < ids.min() <= ids.max() < 18268, 'card id')
    games = load(dest/'batch.json')['games']
    summary = load(dest/'summary.json')
    info = np.load(dest/'packed/info.npy',allow_pickle=False)
    for game in games:
        rows = info[info[:,0] == game['index']]
        check(np.all(rows[:,4] == game['block'] % 10), 'wrong split')
        check(np.all(rows[:,5] == (1 - 2*rows[:,2])*game['reward']), 'wrong reward')
        check(np.bincount(rows[:,3],minlength=2).tolist() == [game['visible_rows'],game['leaf_rows']],
              'wrong view counts')
    scale = pack.common_scale([report])
    check(scale.shape == (192,) and np.all((0 < scale) & (scale <= 1)), 'bad value normalization')
    base = Path(games[0]['path'])
    reject_mutation(base.with_suffix('.views'), lambda: pack.pack(dest), 'damaged tape')
    reject_mutation(base.with_suffix('.belief'), lambda: pack.validate(dest), 'damaged tape')
    reject_mutation(dest/'packed/ids.npy', lambda: pack.validate(dest), 'changed packed values')
    check(pack.validate(dest) == report == pack.pack(dest), 'non-reproducible repack')
    return dict(player=sha(args.player), generator=gen['manifest'], fixture='random_init_policy_seed_42',
                verified_schedules=schedules, verified_deals=len(seeds), profile=profile['settings'],
                code={p.name:sha(p) for p in (Path(__file__), Path(collect.__file__), Path(pack.__file__),
                                              Path(__file__).with_name('assets.py'))},
                actor=hashlib.sha256(data.tobytes()).hexdigest(),
                summary={k:summary[k] for k in ('starts','accepted','belief_rows','visible_rows','leaf_rows',
                                                'attempts','split_counts')}, tape_sha=report['tape_sha'],
                bytes=report['tapes'], rows=report['rows'], id_range=[int(ids.min()),int(ids.max())],
                rejected_mutations=['views','belief','ids.npy'], repack_identical=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('player', 'control', 'report'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--starts',type=int,default=20)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    with TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        report = smoke(args,Path(d))
    check(not Path(d).exists(), 'fixture cleanup failed')
    write(args.report,dict(report,fixture_cleanup=True))
    print(report)


if __name__ == '__main__':
    main()
