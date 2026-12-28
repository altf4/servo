"""Trusted SSH channel. Receipts and checkpoint publication gate every new round."""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from assets import check, load, sha, write
from series import NAME, N, PLAN, SHARDS, rnd_name, step

RAY = '"$HOME/benchmarks/' + NAME + '"'
FIELDS = 'assets/manifest.json assets/weights.f32 assets/graph.json assets/bank.json outcome-v1/sampled.json receipt.json'


def run(script, timeout=120, **kw):
    cmd = shlex.join(['bash','-euo','pipefail','-c',f'umask 077; cd {RAY}; '+script])
    # The Windows WSL proxy may leave a relay behind on disconnect. Use a
    # job-private control socket for all polls and the three upload threads.
    socket=os.environ.get('RL_RAY_SOCKET')
    mux=(['-S',socket,'-o','ControlMaster=auto','-o','ControlPersist=1200'] if socket else [])
    args=['ssh',*mux,'-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=12',
          '-o','ServerAliveCountMax=3','-T','raytracer',cmd]
    for attempt in range(4):
        try:
            if attempt:
                if 'stdin' in kw:
                    kw['stdin'].seek(0)
                if hasattr(kw.get('stdout'),'seek'):
                    kw['stdout'].seek(0)
                    kw['stdout'].truncate()
            return subprocess.run(args,check=True,timeout=timeout,stderr=subprocess.PIPE,**kw)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as err:
            if attempt==3 or getattr(err,'returncode',255)!=255:
                raise
            print(time.ctime(),'retrying interrupted Raytracer transfer')
            time.sleep(12)


def request(script, timeout=120):
    try:
        return run(script,timeout,capture_output=False,stdout=subprocess.PIPE).stdout
    except subprocess.CalledProcessError as e:
        print(e.stderr.decode(errors='replace')[-700:],file=sys.stderr)
        raise


def get_status():
    # Require a live consumer before provisioning any paid capacity.
    raw = request(f"""
if ! systemctl --user is-active --quiet {NAME}; then
    grep -q '"phase":"completed"' status.json || {{ cat status.json >&2; exit 1; }}
fi
test ! -e PAUSE
test "$(df -B1 --output=avail /mnt/c | tail -1)" -gt 25769803776
cat plan-v2.json status.json""")
    plan, status = map(json.loads,raw.splitlines())
    check(plan==PLAN,'remote plan mismatch')
    return status


def wait_for_round(out, previous=None, timeout=2100):
    start = time.monotonic()
    while True:
        state = get_status()
        write(out/'ray-status.json',state)
        check(state['phase'] in ('collecting','validating','training','completed'),str(state))
        i = state['next']
        check(0<=i<=N+1 and (previous is None or previous<=i<=previous+1),'round continuity')
        if state['phase'] in ('collecting','completed') and (previous is None or i==previous+1):
            if i:
                dest = out/'receipts'/rnd_name(i-1)
                dest.mkdir(parents=True,exist_ok=True)
                raw=request('cat training/'+dest.name+'/complete.json')
                meta=json.loads(raw)
                check(meta['round']==i-1 and meta['arm']=='C' and not meta['config']['smoke']
                      and (i==1 or meta['input']['fitting']==800),'wrong update')
                path=dest/'complete.json'
                if path.exists():
                    check(raw==path.read_bytes(),'changed checkpoint receipt')
                else:
                    tmp=dest/'complete.tmp'
                    tmp.write_bytes(raw)
                    tmp.replace(path)
                print('Confirmed',dest.name,'training games',(i-1)*800,
                      'GPU phase seconds',round(meta['seconds'],1),'manifest',meta['player']['manifest'])
            return i
        check(time.monotonic()-start<timeout,'GPU update timed out')
        time.sleep(4)


def fetch_model(out, folder, i):
    # Only the inference export goes to Verda. The three fixed tables come from control.
    if i:
        meta=load(out/'receipts'/rnd_name(i-1)/'complete.json')
        model='training/'+rnd_name(i-1)+'/model'
    else:
        meta=load(out/'imitation/complete.json')
        model='../servo-unified-architecture-20261226/imitation/C/round-00/model'
    archive=folder/'model.tgz'
    with archive.open('wb') as fp:
        run(f'cd {model}; tar --sort=name --mtime=@0 --owner=0 --group=0 -cf - {FIELDS} | gzip -1n',
            timeout=200,stdout=fp)
    import tarfile,hashlib
    with tarfile.open(archive,'r:gz') as f:
        check([x.name for x in f]==FIELDS.split(),'unexpected export members')
        player=meta['player']
        for name in FIELDS.split():
            data=f.extractfile(name).read()
            if name=='receipt.json':
                check(json.loads(data)==player,'wrong player')
                continue
            expected=(player['manifest'] if name.endswith('/manifest.json') else
                      player['value'] if name.startswith('outcome-') else player['files'][Path(name).name])
            check(hashlib.sha256(data).hexdigest()==expected,'changed inference output')
    from shards import model_identity
    ident=model_identity(out/'imitation/model')
    for k in ('encoder.json','tables.json','semantics.json'):
        check(ident['model']['files'][k]==player['files'][k],'changed static metadata')
    with tarfile.open(archive,'r:gz') as f:
        ident.update(model=json.load(f.extractfile('assets/manifest.json')),manifest_sha256=player['manifest'])
    ident['values']['sampled.json']=player['value']
    write(folder/'input.json',dict(round=i,model=ident,archive=sha(archive)))
    print('Staged',step(i),i,'from',player['manifest'])


def send(archive, receipt):
    i,k=receipt['round'],receipt['shard']
    digest=receipt['sha256']
    check(sha(archive)==digest and 0<=k<SHARDS,'invalid transfer')
    payload=shlex.quote(json.dumps(receipt,separators=(',',':')))
    script=f"""
cd batches/{rnd_name(i)}
if test -f {k}.json; then
    echo '{digest}  {k}.tgz' | sha256sum --check --quiet
    cat > /dev/null
    exit 0
fi
cat > {k}.part
echo '{digest}  {k}.part' | sha256sum --check --quiet
mv {k}.part {k}.tgz
echo {payload} > {k}.json.part
mv {k}.json.part {k}.json"""
    with archive.open('rb') as fp:
        run(script,timeout=480,stdin=fp)
