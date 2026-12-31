"""Check C recovery, value-only isolation, Adam continuity and corruption handling.

Run with the CPU PyTorch interpreter under the resource guard. Arguments are
a fresh directory inside private TMPDIR and the pinned imitation lock path.
This test creates no games and consumes no supervision from the human archive.
"""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.append('/usr/lib/python3/dist-packages')
import learner
import ppo
import ppo_model
from learner import assets, belief, check, load, model_files, np, sha, torch, train, write


def rejects(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('accepted a changed artifact')


def check_schedule():
    # One example beyond two full batches must not become a one-row update.
    info = np.zeros((17, 6), dtype=np.int64)
    info[7:, 3] = 1
    lengths = np.arange(11) % 4
    steps = (8193 + ppo_model.SETTINGS['ppo_batch'] - 1) // ppo_model.SETTINGS['ppo_batch']
    batches, coverage = ppo_model._schedule(8193, info, lengths, steps, 1043)
    check(steps == 3 and coverage['decision_batch_range'] == [2731, 2731], 'tiny last batch')
    for parts, expected in zip(zip(*batches), (range(8193), range(7), range(7,17), range(11)), strict=True):
        check(np.array_equal(np.sort(np.concatenate(parts)), list(expected)), 'uneven coverage')
    info[0, 4] = 8
    rejects(lambda: ppo_model._schedule(8193, info, lengths, steps, 1043))


def exercise_round(driver, model, root, rnd, outcomes):
    """Use real PPO passes, rollback and Adam, substituting tiny losses and KL decisions."""
    def attempt(*args, **kwargs):
        rates = [g['lr'] for g in model.opt.param_groups]
        model.opt.zero_grad(set_to_none=True)
        loss = sum(model.p[k].square().mean() for k in ('views.value.player.0', 'actor.score.0'))
        loss.backward()
        model.opt.step()
        return dict(learning_rates=rates, policy=dict(samples=1))

    with patch.object(learner.policy, 'PPO') as tapes, patch.object(model, 'epoch', side_effect=attempt):
        source = tapes.return_value.__enter__.return_value
        source.stats = dict(games=1, options=2)
        source.n = 1
        source.verify.return_value = dict(cpu_bit_exact_options=2)
        source.check.side_effect = [dict(accepted=ok) for ok in outcomes]
        return driver(model, root, rnd, None, dict(fitting=1, decisions=1), lambda *a, **kw: None)


def fixture(root, lockfile):
    check(root.resolve().is_relative_to(Path(os.environ['TMPDIR']).resolve()), 'fixture outside scratch')
    root.mkdir()
    prior = lockfile.parent.parent
    seed = prior.parent/'servo-unified-rl-100k-20261227/seed'
    lock, epoch, base = learner.imitation(seed, prior/'player-final/belief-search')
    check(sha(lockfile) == epoch['lock'], 'fixture lock')
    control = Path(os.environ['CONTROL'])
    def fresh():
        return ppo_model.Model('C', assets.Assets(control), belief.Reader(control, 'cpu'), lock['values']['scale'])
    m = fresh()
    m.load_imitation(seed/'C/epoch-10/state.pt', epoch)
    check(learner.adam_identity(m)['steps'] > 0, 'missing BC moments')
    # Tiny numeric tensors cover both views. Corrupting the held-out labels
    # must have no effect on the fitting update.
    packed = root/'packed'
    packed.mkdir()
    x = np.random.default_rng(42).normal(size=(64,2,144)).astype('<f4')
    x[:,:,136:] = 0
    rows = np.array([[i,0,0,i%2,i//6,(-1)**(i//2)] for i in range(60)], '<i8')
    for name, a in [('x',x[:60]), ('info',rows), ('counts',np.ones((60,6),'<u2')),
                    ('ids',np.arange(1,361,dtype='<u2'))]:
        np.save(packed/(name+'.npy'), a, allow_pickle=False)
    result = learner.warmup(m, root, lambda *a,**k: None)
    check(not m.opt.state and learner.adam_identity(m)['learning_rates'] == [1.2e-5, 2.4e-4], 'fresh PPO Adam')
    snapshot = m.snapshot()
    check(snapshot['settings']['ppo_batch'] == 4096 and snapshot['imitation_settings'] == lock['settings']
          and snapshot['imitation_settings']['ppo_batch'] == 512, 'effective settings')
    rejects(lambda: m.restore(dict(snapshot, settings=dict(snapshot['settings'], ppo_batch=512))))
    rejects(lambda: m.restore(dict(snapshot, imitation_settings={})))
    check(all(t.requires_grad for t in m.p.values()), 'warmup freeze leaked')
    check(result['epochs'][-1]['rows'] == [24,24], 'wrong split')
    digest = train.digest(m.p)
    rows[rows[:,4] >= 8,5] *= -1
    np.save(packed/'info.npy', rows, allow_pickle=False)
    second = fresh()
    second.load_imitation(seed/'C/epoch-10/state.pt', epoch)
    learner.warmup(second, root, lambda *a,**k: None)
    check(train.digest(second.p) == digest, 'held-out data influenced warmup')
    exported = learner.export(m, root/'model', 0, base, 1.)
    info = dict(arm='C', round=0, temperature=1., corrections=base['corrections'], player=exported)
    model_files(root/'model', info)
    graph = root/'model/assets/graph.json'
    graph.write_bytes(graph.read_bytes()+b' ')
    rejects(lambda: model_files(root/'model', info))
    # Fail once in each pass. Pass two must inherit the first reduction.
    rates = [1.2e-5, 2.4e-4]
    half, quarter = [6e-6, 1.2e-4], [3e-6, 6e-5]
    outcomes = [False, True, False, True]
    one, two = exercise_round(ppo.ppo_round, m, root, 1, outcomes)['epochs']
    check(one['rejected'][0]['learning_rates'] == rates and one['learning_rates'] == half
          and two['rejected'][0]['learning_rates'] == half and two['learning_rates'] == quarter,
          'wrong within-round retry rates')
    state = learner.adam_identity(m)
    check(state['learning_rates'] == rates and state['steps'] == 2, 'static rates or step count')

    # The v2 path still commits the reduced rates. After changing only its
    # rates, every weight, moment, group setting and counter must match v3.
    exercise_round(learner.ppo, second, root, 1, outcomes)
    check(learner.adam_identity(second)['learning_rates'] == quarter, 'legacy rates')
    rejects(lambda: exercise_round(ppo.ppo_round, second, root, 2, [True, True]))
    for group, rate in zip(second.opt.param_groups, rates, strict=True):
        group['lr'] = rate
    check(train.digest(m.p) == train.digest(second.p) and learner.adam_identity(second) == state,
          'rate reset changed weights or Adam state')
    info.update(checkpoint=m.save(root/'state.pt'), digest=train.digest(m.p), optimizer=learner.adam_identity(m))
    learner.load_state(second, root, info)
    for model in (m, second):
        result = exercise_round(ppo.ppo_round, model, root, 2, [True, True])
        check(all(e['learning_rates'] == rates for e in result['epochs'])
              and learner.adam_identity(model)['steps'] == 4, 'next round rates or step count')
    check(train.digest(m.p) == train.digest(second.p) and learner.adam_identity(m) == learner.adam_identity(second),
          'resume diverged')
    rejects(lambda: learner.load_state(m, root, dict(info,checkpoint='changed')))
    print('Verified C warmup, export, temporary KL reductions, static rates, Adam resume and corruption checks')


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_schedule()
    parser = argparse.ArgumentParser()
    parser.add_argument('scratch', type=Path)
    parser.add_argument('lockfile', type=Path)
    args = parser.parse_args()
    fixture(args.scratch, args.lockfile)
