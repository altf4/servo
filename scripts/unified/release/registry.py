"""Verify and select only the named Control release. Also runs standalone on Raytracer."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

PREVIOUS = 'belief-search-unified-2026-12-25'
TARGET = 'belief-search-unified-c-100k-2026-12-28'
OLD_SHA = '320fab65726e94082aa0325061d492a4bbcfd23699b405ecc263614c96c34dc6'
PROTOCOL = '301a601f0625130fad4478d1eebe86232092b8964062b9de018739d2425e8b47'
CHECKPOINT = 'd23161ae2ae3baedb1659fed54069eca8f71df541cced6a6cdbdad41405090be'

CURRENT = TARGET + '-s271'
CURRENT_PROTOCOL = 'e56945a605b6c64c456f4bc8a3131d1fe66b12322b08a83c6705890897b8b7e6'
CURRENT_RULES = '633fba0b17e201a2cb7b6017e798de0bb4dbea29'
PARENTS = {
    TARGET: (PREVIOUS, OLD_SHA, PROTOCOL),
    CURRENT: (TARGET, 'e93cdbcac53668dae29000eed9edf44b429af7370f1978f865965354796e72a3', CURRENT_PROTOCOL),
}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def inventory(root):
    check(not root.is_symlink() and not any(p.is_symlink() for p in root.rglob('*')), 'linked release content')
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}

def check_sums(root, name='SHA256SUMS'):
    subprocess.run(['sha256sum','-c','--quiet',name],cwd=root,check=True)

def run(root,*args,reject=False):
    p=subprocess.run([root/'bin/belief-search',*args],text=True,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if reject else None,check=not reject,timeout=600,
        env=dict(os.environ,LD_LIBRARY_PATH=str(root/'bin'),RUST_MIN_STACK='12582912'))
    if reject:
        check(p.returncode>0 and 'belief-search:' in p.stderr,'expected rejection '+str(args[0]))
        return p.stderr.strip().splitlines()[-1].split(':')[0]
    return p.stdout.strip()

def replay(root,previous):
    """Replay four starts from the matching runtime and check both seats."""
    v=root/'verify'
    raw=run(root,'verify-control-pair',previous,root,v/'incumbent-seats.json')
    got=[json.loads(x) for x in raw.splitlines()]
    want=read(v/'expected.json')
    for i,(a,b) in enumerate(zip(got,want,strict=True)):
        check(a==b,'recorded game mismatch '+str((i,[k for k in b if a.get(k)!=b[k]])))
    check(len(got)==4 and min(sum(g[k] for g in got) for k in ['changed','opponent_changes'])>0,'inactive opponent')
    print('Reproduced the four archived games with C in the Control slot.',flush=True)

def verify(root,reg,digest,target=TARGET):
    parent, parent_sha, protocol = PARENTS[target]
    previous=reg/parent
    check(sha(previous/'base-model.json')==parent_sha and sha(root/'base-model.json')==digest,'manifest changed')
    meta=read(root/'base-model.json')
    check(meta['release']==target and meta['previous_release']==parent and meta['previous_base_sha256']==parent_sha and meta['round']==125,'wrong release')
    files=inventory(root)
    for k in ['base-model.json','SHA256SUMS']:
        del files[k]
    check(files==meta['files'] and files['evaluation-protocol.json']==protocol
          and files['training/state.pt']==CHECKPOINT and read(root/'training/complete.json')['checkpoint']==CHECKPOINT,
          'incomplete or changed payload')
    check_sums(root)
    check_sums(root,'INFERENCE.sha256')
    check_sums(previous)
    check(run(root,'verify-control',root)==target,'wrong native opponent')
    check(run(previous,'verify-control',previous)==parent,'rollback unavailable')
    if target == CURRENT:
        check(meta['schema']==271 and meta['rustmage_revision']==CURRENT_RULES, 'wrong deployment schema')
        # The graph and frozen training state must be identical across runtimes.
        for name, digest in read(previous/'base-model.json')['files'].items():
            if name.startswith(('assets/', 'training/', 'outcome-v1/')) or name in ('control.json', 'family-decks.json'):
                check(files[name]==digest,'changed model input '+name)
        run(root,'verify-control',previous,reject=True)
        run(previous,'verify-control',root,reject=True)
    else:
        check(run(root,'verify-control',previous)==parent,'wrong prior player')
    print('Verified',root.name,digest,flush=True)

def header(name):
    if name==CURRENT:
        label='unified C round 125 player on schema 271'
        prev=TARGET
    elif name==TARGET:
        label='unified C round 125 player'
        prev=PREVIOUS
    else:
        label='unified value player'
        prev='belief-search-shared-2026-12-25'
    return (f'[Control](control/README.md) selects the [{label}]({name}/README.md) '
            'for new comparisons. Resolve the alias once, record the release and the checksum of '
            '[base-model.json](control/base-model.json), then use the native \x60control_opponent\x60 setting. '
            f'The [previous selection]({prev}/README.md) remains available at its immutable path.')

def check_active(reg,name):
    alias=reg/'control'
    check(alias.is_symlink() and os.readlink(alias)==name and alias.resolve(strict=True)==reg/name,
          'unexpected active Control')
    check(run(alias,'verify-control',alias)==name,'could not load active Control')
    check((reg/'README.md').read_text().split('\n\n',2)[1]==header(name),'registry index mismatch')

def select(reg,scratch,rollback,target=TARGET):
    parent = PARENTS[target][0]
    new,old=(parent,target) if rollback else (target,parent)
    alias=reg/'control'
    if alias.is_symlink() and os.readlink(alias)==new:
        check_active(reg,new)
        return
    check_active(reg,old)
    index=reg/'README.md'
    orig=index.read_bytes()
    updated=orig.replace(header(old).encode(),header(new).encode(),1)
    check(updated!=orig,'unexpected registry README')
    def switch(value):
        tmp=scratch/'next'
        tmp.symlink_to(value,target_is_directory=True)
        os.replace(tmp,alias)
    def write(data):
        tmp=scratch/'index'
        tmp.write_bytes(data)
        tmp.chmod(index.stat().st_mode & 0o777)
        os.replace(tmp,index)
    try:
        check(os.readlink(alias)==old and index.read_bytes()==orig,'concurrent change')
        switch(new)
        check(index.read_bytes()==orig,'concurrent registry edit')
        write(updated)
        check_active(reg,new)
    except BaseException:
        if alias.is_symlink() and os.readlink(alias)==new:
            switch(old)
        if index.read_bytes()==updated:
            write(orig)
        raise
    print('Selected',alias,'->',new,flush=True)

def main(reg,digest,action,target=TARGET):
    parent=PARENTS[target][0]
    reg=reg.resolve(strict=True)
    root=reg/target
    lock=os.open(reg,os.O_DIRECTORY|os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix='.servo-control-',dir=reg) as tmp:
            scratch=Path(tmp)
            if action=='install':
                # The archive is sent over SSH by the already verified local registry.
                check_active(reg,parent)
                check(not root.exists() and not root.is_symlink(),'target already exists')
                stage=scratch/target
                stage.mkdir()
                subprocess.run(['tar','--no-same-owner','-xzf','-','-C',stage],check=True)
                verify(stage,reg,digest,target)
                replay(stage,stage if target==CURRENT else reg/parent)
                stage.rename(root)
            verify(root,reg,digest,target)
            if action in ('select','rollback'):
                select(reg,scratch,action=='rollback',target)
            elif action=='active':
                check_active(reg,target)
                print('Active Control',target,flush=True)
            elif action not in ('install','verify'):
                raise ValueError(action)
        check(not scratch.exists(),'staging cleanup '+str(scratch))
        print('Verified registry scratch cleanup',scratch)
    finally:
        os.close(lock)

def stop(sig,frame):
    raise SystemExit(128+sig)

if __name__=='__main__':
    for sig in [signal.SIGHUP,signal.SIGTERM]:
        signal.signal(sig,stop)
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*sys.argv[4:])
