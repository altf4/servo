"""Run one host-independent game shard with the frozen native player.

Worker dependency: Python's standard library. A retry must use a fresh output
directory and the original checkpoint + logical shard arguments.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tarfile

PLAYER_SHA = 'b36a7d11772be99000b1114d809d31d4fd1a588cd3d4a1b712047075abf3b1fb'
SOURCES_SHA = 'cda9a8e14ee0da29a6da37a3401dc3d104969e04200e893518a2559a2a830fbe'
BASE_SHA = '320fab65726e94082aa0325061d492a4bbcfd23699b405ecc263614c96c34dc6'
MASK = (1 << 64) - 1
TRAIN = ('warmup', 'ppo')
PLAY = ('policy', 'search')
BATCH_FILES = ('batch.json','summary.json','schedule.json','protocol.json','starts.jsonl')
MATCH_FILES = ('result.json','complete.json','schedule.json','protocol.json','games.jsonl')
TAPE = re.compile(r'games/(?:0|[1-9][0-9]{0,3})\.(views|belief|ppo)')


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data := stream.read(2**20):
            digest.update(data)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def unpack(archive, dest, mode):
    """Decode only regular, bounded native receipts and numbered tapes.

    dest must be new and private. A failed extraction is never reusable.
    """
    check(mode in TRAIN+PLAY, 'unsupported archive mode')
    dest = Path(dest)
    dest.mkdir(mode=0o700)
    expected = BATCH_FILES if mode in TRAIN else MATCH_FILES
    if mode in TRAIN:
        (dest/'games').mkdir()
    seen, amount = set(), 0
    with tarfile.open(archive,mode='r|gz') as tf:
        for member in tf:
            name = member.name
            check(name not in seen, 'duplicate archive member')
            seen.add(name)
            if member.isdir() and name in (('working','games') if mode in TRAIN else ('working',)):
                continue
            item = TAPE.fullmatch(name) if mode in TRAIN else None
            check(name in expected or (item and (item[1] != 'ppo' or mode == 'ppo')),
                  f'unexpected shard entry {name!r}')
            check(member.isreg() and member.sparse is None and 0 < member.size <=
                  ((1024 if name=='games.jsonl' else 128) << 20), 'invalid file or length')
            amount += member.size
            check(amount < 8 * 2**30 and len(seen) <= 4600, 'oversize shard')
            with tf.extractfile(member) as src, (dest/name).open('xb') as dst:
                shutil.copyfileobj(src,dst,2**20)
                check(dst.tell() == member.size, 'short shard entry')
    check(all(k in seen for k in expected), 'missing native metadata')
    return dest


def stream(root, label):
    """Native stream(root, label), also used by the independent deal audit."""
    x = (root + 0x9E3779B97F4A7C15 * (label + 1)) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def plan(mode, rnd, domain, shards, shard, total):
    """Return native CLI parameters, independent of host, retry count and workers."""
    check(mode in TRAIN + PLAY and 0 <= domain <= MASK and 0 <= shard < shards,
          'invalid mode, domain or shard')
    check((mode == 'warmup' and rnd == 0) or (mode == 'ppo' and 1 <= rnd <= 125)
          or (mode in PLAY and 0 <= rnd <= 125), 'invalid learner round')
    unit = 20 if mode in TRAIN else 1
    check(total % unit == 0 and shards * unit <= total <= (1000 if mode in TRAIN else 20000),
          'invalid number of games or deals')
    each, extra = divmod(total // unit, shards)
    quotas = [unit * (each + (k < extra)) for k in range(shards)]
    # Keep each preceding reserve offset divisible by 20, even at 2 shards.
    if mode == 'ppo' and shards == 2 and quotas[0] > 400 and quotas[0] % 40:
        quotas[0] -= 20
        quotas[1] += 20
    quota = quotas[shard]
    reserves = [max(200,q // 2) if mode == 'ppo' else 0 for q in quotas]
    native_round = rnd if mode != 'warmup' else 1
    # Layout-independent from deployment details. The phase and round separate
    # direct panels even if an experiment reuses the same root domain.
    raw = b'servo-unified-rl-v1/' + mode.encode() + struct.pack('<QQQQQ',domain,rnd,total,shards,shard)
    native_domain = int.from_bytes(hashlib.sha256(raw).digest()[:8], 'little')
    seed = native_domain
    if mode in TRAIN:
        stage = 0x7761726D7570 if mode == 'warmup' else 0x70706F
        seed = stream(stream(stream(42,stage),native_domain),native_round)
    return dict(shard=shard, target=quota, reserves=reserves[shard],
                primary_offset=unit_offset(mode,sum(quotas[:shard])),
                reserve_offset=total+sum(reserves[:shard]) if mode=='ppo' else None,
                native_round=native_round, native_domain=native_domain, schedule_seed=seed,
                planner_seed=stream(seed,0x706C616E) if mode in TRAIN else None)


def unit_offset(mode, quota):
    return quota if mode in TRAIN else 4 * quota


def model_identity(path):
    path = Path(path)
    manifest = path/'assets'/'manifest.json'
    meta = load(manifest)
    for name,digest in meta['files'].items():
        check(Path(name).name == name and sha(path/'assets'/name)==digest, f'changed asset {name}')
    values = {name+'.json':sha(path/'outcome-v1'/(name+'.json')) for name in ('board','visible','sampled')}
    return dict(model=meta, manifest_sha256=sha(manifest), values=values)


def check_model(model, rnd):
    meta = model['model']
    check(meta['shared_leaf'] and meta['rl']['branch']=='C' and meta['rl']['round']==rnd
          and 'graph.json' in meta['files'], 'expected unified C snapshot for this round')


def run(mode, player, control, model, out, rnd, domain, shards, shard, workers, total, opponent=None):
    job = plan(mode,rnd,domain,shards,shard,total)
    player, control, model = (Path(x).resolve(strict=True) for x in (player,control,model))
    out = Path(out).resolve()
    check(not out.exists() and 1 <= workers <= 48, 'expected new destination and 1–48 workers')
    check(sha(player)==PLAYER_SHA and sha(control/'base-model.json')==BASE_SHA,
          'unexpected native binary or release')
    check_model(model_identity(model), max(0,rnd-1) if mode in TRAIN else rnd)
    if mode in TRAIN:
        check(opponent is None, 'self-play accepts only one checkpoint')
        args = ['unified-batch',control,model,out,mode,workers,job['target'],job['native_round'],job['native_domain']]
    else:
        check(opponent is not None, 'direct match requires a second player')
        opponent = Path(opponent).resolve(strict=True)
        model_identity(opponent)
        args = ['unified-match',control,model,opponent,out,mode,workers,job['target'],job['schedule_seed']]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = str(control/'bin') + ((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else '')
    subprocess.run([str(player),'rl',*map(str,args)],env=env,check=True)
    protocol = load(out/'protocol.json')
    check(protocol['binary']==PLAYER_SHA and protocol['schedule_seed']==job['schedule_seed']
          and protocol['workers']==workers and protocol['mode']==mode and
          protocol['schedule']==sha(out/'schedule.json'), 'unexpected native invocation')
    return job


def arguments(worker):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=TRAIN+PLAY)
    for name in ('player','control','model','out'):
        p.add_argument(name,type=Path)
    p.add_argument('rnd',metavar='ROUND',type=int)
    for name in ('domain','shards'):
        p.add_argument(name,type=int)
    if worker:
        p.add_argument('shard',type=int)
        p.add_argument('workers',type=int)
    else:
        p.add_argument('inbox',type=Path)
    p.add_argument('total',type=int)
    p.add_argument('opponent',type=Path,nargs='?')
    return p


if __name__=='__main__':
    print(json.dumps(run(**vars(arguments(True).parse_args()))))
