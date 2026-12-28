"""Index training views and seal a native batch. All arrays are safe for NumPy mmap."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from assets import load, sha, write, check

# Fixed header and 2 x 144 non-identity features, then six variable card lists.
START = struct.Struct('<IIQ')
COUNTS = struct.Struct('<6H')
STATIC = 288 * 4


def check_tapes(root, games, mode):
    extensions = {'views','belief'} if mode == 'warmup' else {'views','belief','ppo'}
    sizes = {'belief':0, 'views':0, 'ppo':0}
    digest = hashlib.sha256()
    for game in games:
        base = root/'games'/str(game['index'])
        check(base.resolve() == Path(game['path']) and
              set(game['sizes']) == set(game['sha256']) == extensions, 'unexpected record path or tapes')
        for k, size in sorted(game['sizes'].items()):
            path = base.with_suffix('.'+k)
            check(path.stat().st_size == size and sha(path) == game['sha256'][k], 'damaged tape')
            sizes[k] += size
            digest.update(bytes.fromhex(game['sha256'][k]))
    return sizes, digest.hexdigest()


def pack(root):
    batch = load(root / 'batch.json')
    proto = load(root / 'protocol.json')
    summary = load(root / 'summary.json')
    check(sha(root/'starts.jsonl') == summary['starts_sha256'] and
          sha(root/'schedule.json') == proto['schedule'], 'bad schedule or event log')
    games = batch['games']
    with (root/'starts.jsonl').open() as fp:
        starts = [json.loads(line) for line in fp]
    check(len(starts) == summary['starts'] and len(games) == summary['accepted']
          and games == [g for g in starts if g['accepted']], 'admission list mismatch')
    sizes, tape_digest = check_tapes(root, games, proto['mode'])
    n = summary['visible_rows'] + summary['leaf_rows']
    x = np.empty((n,2,144), '<f4')
    info = np.empty((n,6), '<i8')
    counts = np.empty((n,6), '<u2')
    ids = bytearray()
    pos = 0
    for game in games:
        base = Path(game['path'])
        data = base.with_suffix('.views').read_bytes()
        dx = 0
        check(game['reward'] in (-1,0,1) and game['accepted'], 'training record')
        vc = [0,0]
        while dx < len(data):
            seat, full, revision = START.unpack_from(data,dx)
            check(seat < 2 and full < 2, 'invalid viewer or view')
            vc[full] += 1
            dx += START.size
            x[pos] = np.frombuffer(data,'<f4',288,dx).reshape(2,144)
            dx += STATIC
            ns = COUNTS.unpack_from(data,dx)
            counts[pos] = ns
            dx += COUNTS.size
            nw = 2*sum(ns)
            ids.extend(data[dx:dx+nw])
            dx += nw
            result = game['reward']*(1-2*seat)
            info[pos] = (game['index'],revision,seat,full,game['split'],result)
            pos += 1
        check(dx == len(data) and vc == [game['visible_rows'], game['leaf_rows']], 'row count mismatch')
    ids = np.frombuffer(ids,'<u2')
    check(pos == n and np.isfinite(x).all() and ids.size == counts.sum() and
          ids.size and 0 < ids.min() <= ids.max() < 18268, 'view integrity')
    check(not np.any(x[info[:,3]==1,:,136:]), 'full rows include missing-hand flags')
    check(np.count_nonzero(info[:,3]) == summary['leaf_rows'], 'view partition')
    packed = root/'packed'
    packed.mkdir(exist_ok=True)
    digests={}
    for k, arr in [('x',x),('info',info),('counts',counts),('ids',ids)]:
        out = packed/(k+'.npy')
        np.save(out,arr,allow_pickle=False)
        digests[k] = sha(out)
    train = x[info[:,4]<8].astype(np.float64)
    # Feature normalizer estimated on the fitting split only.
    report = dict(games=len(games), rows=pos, tapes=sizes, tape_sha=tape_digest,
                  digests=digests, n=2*len(train), ss=np.square(train).sum((0,1)).tolist(),
                  batch_sha=sha(root/'batch.json'), protocol_sha=sha(root/'protocol.json'),
                  summary_sha=sha(root/'summary.json'))
    write(root/'packed.json',report)
    return report


def common_scale(reports):
    rms = (np.sum([a['ss'] for a in reports],axis=0)/sum(a['n'] for a in reports))**.5
    scale = np.ones(192,'<f4')
    scale[:88] = 1/np.maximum(1,rms[:88])
    scale[104:128] = 1/np.maximum(1,rms[88:112])
    scale[144:168] = 1/np.maximum(1,rms[112:136])
    return scale


def validate(root, verify_tapes=True):
    report = load(root/'packed.json')
    for k, v in report['digests'].items():
        check(sha(root/'packed'/(k+'.npy')) == v, 'changed packed values')
    for k in ('batch','summary','protocol'):
        check(sha(root/(k+'.json')) == report[k+'_sha'], 'changed '+k)
    if verify_tapes:
        sizes, digest = check_tapes(root, load(root/'batch.json')['games'], load(root/'protocol.json')['mode'])
        check(sizes == report['tapes'] and digest == report['tape_sha'], 'changed tapes')
    return report
