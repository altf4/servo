"""Check C recovery, value-only isolation, Adam continuity and corruption handling.

Run with the CPU PyTorch interpreter under the resource guard. Arguments are
a fresh directory inside private TMPDIR and the pinned imitation lock path.
This test creates no games and consumes no supervision from the human archive.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.append('/usr/lib/python3/dist-packages')
import learner
from learner import assets, belief, check, load, model_files, np, sha, torch, train, write


def rejects(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('accepted a changed artifact')


def fixture(root, lockfile):
    check(root.resolve().is_relative_to(Path(os.environ['TMPDIR']).resolve()), 'fixture outside scratch')
    root.mkdir()
    prior = lockfile.parent.parent
    seed = prior.parent/'servo-unified-rl-100k-20261227/seed'
    lock, epoch, base = learner.imitation(seed, prior/'player-final/belief-search')
    check(sha(lockfile) == epoch['lock'], 'fixture lock')
    control = Path(os.environ['CONTROL'])
    def fresh():
        return train.Model('C', assets.Assets(control), belief.Reader(control, 'cpu'), lock['values']['scale'])
    m = fresh()
    learner.load_state(m, seed/'C/epoch-10', epoch)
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
    check(not m.opt.state and m.opt.param_groups[0]['lr'] == train.SETTINGS['ppo_lr'], 'fresh PPO Adam')
    check(all(t.requires_grad for t in m.p.values()), 'warmup freeze leaked')
    check(result['epochs'][-1]['rows'] == [24,24], 'wrong split')
    digest = train.digest(m.p)
    rows[rows[:,4] >= 8,5] *= -1
    np.save(packed/'info.npy', rows, allow_pickle=False)
    second = fresh()
    learner.load_state(second, seed/'C/epoch-10', epoch)
    learner.warmup(second, root, lambda *a,**k: None)
    check(train.digest(second.p) == digest, 'held-out data influenced warmup')
    exported = learner.export(m, root/'model', 0, base, 1.)
    info = dict(arm='C', round=0, temperature=1., corrections=base['corrections'], player=exported)
    model_files(root/'model', info)
    graph = root/'model/assets/graph.json'
    graph.write_bytes(graph.read_bytes()+b' ')
    rejects(lambda: model_files(root/'model', info))
    def update(model):
        model.opt.zero_grad(set_to_none=True)
        loss = sum(model.p[k].square().mean() for k in ('views.value.player.0','actor.score.0'))
        loss.backward()
        model.opt.step()
    update(m)
    info.update(checkpoint=m.save(root/'state.pt'), digest=train.digest(m.p), optimizer=learner.adam_identity(m))
    learner.load_state(second, root, info)
    for model in (m, second):
        update(model)
    check(train.digest(m.p) == train.digest(second.p) and learner.adam_identity(m) == learner.adam_identity(second),
          'resume diverged')
    rejects(lambda: learner.load_state(m, root, dict(info,checkpoint='changed')))
    print('Verified C restore, warmup isolation, holdout isolation, export hashes, Adam continuation and corruption checks')


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('scratch', type=Path)
    parser.add_argument('lockfile', type=Path)
    args = parser.parse_args()
    fixture(args.scratch, args.lockfile)
