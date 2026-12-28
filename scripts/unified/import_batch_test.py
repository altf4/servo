"""Real local native batch import, relocation and integrity checks in private scratch."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import collect
import import_batch as transfer
import pack
import policy
from assets import Assets, check, load, sha, write, PREFIX
from collect_test import reject_mutation


def smoke(root, player, control):
    original = root/'remote'/'batch-01'
    model = root/'remote'/'generator'
    assets = Assets(control)
    p = {}
    policy.init_policy(p,assets.tables,'cpu')
    data = np.concatenate([p[key].detach().numpy()[:shape[0]].ravel()
                           for key,(off,shape) in sorted(assets.tables.items(),key=lambda kv:kv[1][0])
                           if off < PREFIX])
    assets.export_generator(model,data,assets.tables)
    with patch.object(collect, 'space', return_value=1):
        old = collect.collect(player,control,model,original,'warmup',20,1,transfer.DOMAIN,4)
    src = root/'source'
    dest = root/'local'/'batch-01'
    gen = dest.parent/'generator'
    original.rename(src)
    dest.parent.mkdir()
    model.rename(gen)
    args = (src,dest,control,gen,player)
    def verify():
        return transfer.import_batch(*args,verify_only=True)
    def fail(fn, label):
        try:
            fn()
        except ValueError as e:
            check(label in str(e), str(e))
            return
        raise AssertionError('accepted malformed input '+label)
    proof = verify()
    check(not dest.exists() and 'published' not in proof, 'validation wrote data')
    game = load(src/'batch.json')['games'][0]
    record = src/'games'/f"{game['index']}.belief"
    reject_mutation(record,verify,f'damaged tape {record.name}')
    target = root/'backup'
    record.rename(target)
    try:
        record.symlink_to(target)
        fail(verify,'invalid file')
    finally:
        target.replace(record)
    fail(lambda:transfer.verify(src,dest.with_name('batch-02'),control,gen,player),'protocol mismatch round')
    raw = (src/'summary.json').read_bytes()
    write(src/'summary.json',dict(load(src/'summary.json'),attempts=1))
    fail(verify,'summary mismatch attempts')
    (src/'summary.json').write_bytes(raw)
    # Verify the native-only case as well as a sender that already packed its data.
    packed_src = src/'packed.json'
    packed_src.rename(target)
    raw_proof = verify()
    target.rename(packed_src)
    check('packed.json' not in raw_proof['original'], 'native-only batch')
    receipt = transfer.import_batch(*args)
    imported = pack.validate(dest)
    check(verify()==proof and receipt==load(dest/'import.json'), 'changed original')
    check(old['tape_sha']==imported['tape_sha'] and old['digests']==imported['digests'],'unequal arrays')
    check(imported==pack.pack(dest),'non-reproducible import')
    check(all(sha(dest/'original'/k)==v for k,v in proof['original'].items()),'receipt retention')
    check(not list(dest.parent.glob('.batch-01.import-*')), 'unremoved import stage')
    fail(lambda:transfer.import_batch(*args),'destination must be a new path')
    return dict(source='untrained actor, local disposable moved batch', games=imported['games'],
                rows=imported['rows'], tape_sha=imported['tape_sha'], arrays=imported['digests'],
                checks=['verify-only','native-only','full import','identical repack','retained receipts',
                        'reject corrupt tape','reject symlink','reject wrong round','reject search','reject overwrite'],
                importer=sha(transfer.__file__),player=sha(player))


if __name__=='__main__':
    player,control,out = map(Path,sys.argv[1:])
    with TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        with patch.object(transfer,'TARGET',20),patch.object(transfer,'WORKERS',4):
            result = smoke(Path(d),player,control)
    check(not Path(d).exists(), 'fixture remained')
    write(out, dict(result,fixture_cleanup=True))
    print(result)
