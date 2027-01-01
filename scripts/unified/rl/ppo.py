"""Default Unified C learner for one verified round of a new or resumed run.

New runs use fixed rates across rounds, with temporary KL backoff within a
round. Saved runs retain the learner and optimizer policy they started with.
"""
import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

# The frozen learner also sets up the shared imports in the flat GPU bundle.
if __package__:
    from . import learner, ppo_model, ppo_v2
else:
    import learner
    import ppo_model
    import ppo_v2

import assets
from assets import check, load, sha, write
import belief
import torch
import train
import verify


def configuration(args):
    return dict(version=3, rate_policy='static-per-round',
                branch='C', seed=train.SETTINGS['seed'], domain=args.domain,
                smoke=args.smoke, imitation=learner.PINS, learner=sha(__file__),
                base_learner=sha(learner.__file__), ppo_model=sha(ppo_model.__file__),
                warmup=learner.WARMUP, rounds=learner.ROUNDS,
                settings=ppo_model.SETTINGS,
                torch=str(torch.__version__), cuda=torch.version.cuda,
                reader_corrections='frozen', value_temperature='self-play development')


def ppo_round(m, batch, rnd, ds, data, status):
    rates = [ppo_model.PPO['ppo_lr'], ppo_model.PPO['ppo_aux_lr']]
    check([g['lr'] for g in m.opt.param_groups] == rates, 'unexpected starting PPO rates')
    update = learner.ppo(m, batch, rnd, ds, data, status)
    # Both passes have succeeded. Keep their actual rates in the epoch records.
    # Rollback may have replaced the groups, so look them up again here.
    for group, rate in zip(m.opt.param_groups, rates, strict=True):
        group['lr'] = rate
    return update


def run(args, status):
    # Choose under learner.lock. Each historical driver verifies its own source
    # hash, configuration, parent chain and optimizer against the saved run.
    first = learner.directory(args.run, 0) / 'complete.json'
    if first.is_file():
        version = load(first)['config']['version']
        if version in (1, 2):
            return ppo_v2.run(args, status)
        check(version == 3, 'unknown Unified C learner version')
    started = time.monotonic()
    rnd = args.round
    status('checking parent', ppo=ppo_model.PPO)
    lock, epoch, base = learner.imitation(args.imitation, args.player)
    config = configuration(args)
    path, parent, link, seeds = learner.chain(args, config, base)
    parent_model = learner.model_files(path/'model', parent)
    target = learner.directory(args.run, rnd)
    if target.is_dir():
        info = load(target/'complete.json')
        check(info['parent'] == link and info['input']['packed'] == args.packed_sha
              and info['round'] == rnd and info['config'] == config
              and sha(target/'state.pt') == info['checkpoint'], 'committed round conflict')
        learner.model_files(target/'model', info)
        status('already committed', receipt=sha(target/'complete.json'))
        return
    status('validating self-play batch')
    data = learner.inputs(args, parent_model, seeds)
    free = shutil.disk_usage(args.run).free
    check(free > 512*2**20, 'insufficient disk for round')
    status('restoring checkpoint', fitting=data['fitting'], development=data['development'],
           holdout=data['holdout'], decisions=data['decisions'], free_bytes=free)
    reader = belief.Reader(args.control, 'cpu' if args.smoke else 'cuda')
    m = ppo_model.Model('C', assets.Assets(args.control), reader, lock['values']['scale'])
    if rnd:
        learner.load_state(m, path, parent)
    else:
        m.load_imitation(args.imitation/'C/epoch-10/state.pt', epoch)
    previous = learner.adam_identity(m)
    if rnd:
        check(previous == parent['optimizer'], 'PPO optimizer continuity')
    with closing(belief.Dataset(train.paths([args.batch], 'belief'))) as ds:
        check(ds.games == data['fitting'] and len(ds) == data['histories'], 'reader split')
        status('training started', histories=len(ds), optimizer=previous)
        update = ppo_round(m, args.batch, rnd, ds, data, status) if rnd else learner.warmup(m, args.batch, status)
        current = learner.adam_identity(m)
        steps = sum(v['steps'] for v in update['epochs'])
        check(current['steps'] == (previous['steps']+steps if rnd else 0), 'optimizer step drift')
        temp, scores, skill = learner.evaluation(m, args.batch, rnd, status)
        check(rnd or args.smoke or skill, 'warmup failed heldout value skill gate')
        status('checking export')
        # The staging folder is on the same filesystem as the atomic publication.
        with tempfile.TemporaryDirectory(dir=args.run, prefix=f'.round-{rnd:03}-') as tmp:
            stage = Path(tmp)
            model = stage/'model'
            player = learner.export(m, model, rnd, parent, temp)
            parity = verify.parity(args.player, m, model, [args.batch], ds, temp)
            check(not parity['fixture_only'] and parity['leaf_states'] > 0, 'no complete-hand parity')
            info = dict(arm='C', round=rnd, config=config, parent=link,
                        parent_digest=parent['digest'], parent_manifest=parent['player']['manifest'],
                        input=data, histories=ds.raw_sha256, update=update,
                        initial_optimizer=previous, optimizer=current, temperature=temp,
                        corrections=parent['corrections'], values=scores, skill=skill, parity=parity,
                        player=player, digest=train.digest(m.p), checkpoint=m.save(stage/'state.pt'))
            learner.model_files(model, info)
            learner.load_state(m, stage, info)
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
    check(0 <= args.round <= learner.ROUNDS and 0 <= args.domain < 2**64, 'round or domain')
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
