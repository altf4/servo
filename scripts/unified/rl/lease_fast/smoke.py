"""Exercise the real supervision path with offline stand-ins in a private directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def fake_provider():
    args=sys.argv[1:]
    def option(k):
        return args[args.index(k)+1]
    def read(p):
        return json.loads(p.read_text())
    def inventory(k):
        return [read(p) for p in Path.cwd().glob(k+'-*')]
    def output(d):
        print(json.dumps(d))
    if Path(sys.argv[0]).name=='curl':
        sys.stdin.buffer.read()
        if args[-1].endswith('/token'):
            return output(dict(access_token='fixture'))
        if args[-1].endswith('/trash'):
            return output(inventory('trash'))
        assert option('--request')=='DELETE'
        Path('trash-'+args[-1].split('/')[-1]).unlink()
        return output({})
    assert args.pop(0)=='--agent'
    cmd=' '.join(args[:2])
    if cmd=='status':
        return output(dict(financials=dict(balance=float(Path('balance').read_text()),currency='usd',
                                           burn_rate_hourly=0,unrelated='must-not-persist'),
                           instances=dict(total=len(inventory('vm'))),volumes=dict(total=0)))
    if cmd=='availability --spot':
        return output([dict(location_code='us-southwest-1',instance_types=['CPU-TURIN.96V.384G'])])
    if cmd=='ssh-key list':
        return output([dict(key='ssh-ed25519 fixture',id='test')])
    if cmd=='cost estimate':
        assert '--spot' in args and option('--os-volume')=='50'
        return output(dict(instance_type=option('--type'),spot=True,total=dict(hourly=0.4745)))
    if cmd=='images --type':
        return output([dict(image_type='24.04.base')])
    if cmd=='vm create':
        assert option('--contract')=='spot' and option('--os-volume-on-spot-discontinue')=='delete_permanently'
        name=option('--hostname')
        vm=dict(id=str(uuid.uuid4()),os_volume_id=str(uuid.uuid4()),hostname=name,is_spot=True,
                volume_ids=[],instance_type=option('--instance-type'),status='running',
                ip='192.0.2.'+str(1+int(name[-1])))
        Path('vm-'+vm['id']).write_text(json.dumps(vm))
        return output(vm)
    if cmd=='vm describe':
        return output(read(Path('vm-'+args[2])))
    if cmd=='vm delete':
        path=Path('vm-'+args[2])
        vm=read(path)
        assert '--with-volumes' in args
        trash=dict(id=vm['os_volume_id'],name=vm['hostname']+'-os',location='us-southwest-1',
                   status='deleted',size=50,deleted_at='fixture',is_os_volume=True,
                   is_permanently_deleted=False,instance_id=None,instances=[])
        Path('trash-'+trash['id']).write_text(json.dumps(trash))
        path.unlink()
        return output({})
    if cmd in ('vm list','volume list'):
        return output(inventory(args[0]))
    raise AssertionError(cmd)


def driver():
    assert 'VERDA' not in os.environ
    hosts=json.loads(os.environ['WORKERS'])
    assert len(hosts)==int(sys.argv[2]) and all(w['cpus']==96 for w in hosts)
    assert float(os.environ['LEASE_DEADLINE'])>time.time()
    assert (Path(os.environ['LEASE_JOURNAL'])/'workers.json').exists()
    heartbeat=Path(os.environ['LEASE_HEARTBEAT'])
    heartbeat.touch()
    if sys.argv[1]=='stale':
        os.utime(heartbeat,(0,0))
    if sys.argv[1]=='ok':
        if len(hosts)>1:
            root=Path(os.environ['LEASE_JOURNAL'])
            first,second=(h['host'] for h in hosts[:2])
            (root/('retire-'+first)).write_text(second+'\n')
            time.sleep(.65)
            assert len(list(Path.cwd().glob('vm-*')))==len(hosts)
            (root/'ready').write_text(first+'\n')
            (root/'ready').replace(root/('retire-'+first))
            for _ in range(100):
                if json.loads((root/'lease-0.json').read_bytes()).get('verified'):
                    break
                time.sleep(.1)
            assert json.loads((root/'lease-0.json').read_bytes()).get('verified')
            assert len(list(Path.cwd().glob('vm-*')))==len(hosts)-1
            assert not json.loads((root/'lease-1.json').read_bytes()).get('verified')
        return
    if sys.argv[1]=='fail':
        raise SystemExit(7)
    Path('started').touch()
    time.sleep(12)


def check():
    root=Path.cwd()
    assert root==Path(os.environ['TMPDIR']) and root.name.startswith('servo-rl-lease-fast.')
    ledger=root/'ledger'
    assert Path(os.environ['SERVO_LEDGER'])==ledger
    binary=(root/sys.argv[1]).resolve()
    tools=root/'tools'
    tools.mkdir()
    # No system CLI, curl, real account profile or credentials in this environment.
    for name in ('curl','verda'):
        path=tools/name
        path.write_text('#!/usr/bin/python3 -B\n'+Path(__file__).read_text())
        path.chmod(0o700)
    for name in ('timeout','python3'):
        (tools/name).symlink_to('/usr/bin/'+name)
    (root/'.ssh').mkdir()
    (root/'.ssh/id_ed25519.pub').write_text('ssh-ed25519 fixture')
    (root/'.verda').mkdir()
    (root/'.verda/credentials').write_text('[default]\nverda_client_id=fixture\nverda_client_secret=fixture\n')
    Path('balance').write_text('31.94')
    env=dict(PATH=str(tools),HOME=str(root),VERDA=str(tools/'verda'),PYTHONDONTWRITEBYTECODE='1')
    def args(mode,n=1):
        return [binary,'run',ledger,str(n),'180','balance','python3','-Bu',Path(__file__).resolve(),mode,str(n)]
    def run(cmd,ok=True):
        p=subprocess.run(cmd,capture_output=True,env=env,timeout=50)
        assert (p.returncode==0)==ok, (p.returncode,p.stdout,p.stderr)
        return p.stdout
    def status():
        return json.loads(run([binary,'status',ledger]))
    def clean(n):
        s=status()
        assert s['active'] is None and s['waves']==n+7 and .4<s['estimated_usd']<1
        assert not list(root.glob('vm-*')) and not list(root.glob('trash-*'))
        assert 'must-not-persist' not in (ledger/s['last']/'after.json').read_text()
    ledger.mkdir()
    src=ledger/'ledger.json'
    backup=ledger/'ledger-v1.json'
    migrate=[binary,'migrate',ledger]
    prior=dict(version=1,study='servo-unified-rl-100k-20261227',active={'id':'fixture'},
               estimated_usd=.4,observed_usd=.45,used_usd=.5,waves=7,cap_usd=20.,
               opening_usd=32.4,remaining_usd=19.5,last='inherited')
    src.write_text(json.dumps(prior))
    run(migrate,False)
    run([binary,'recover',ledger],False)
    assert not backup.exists()
    prior['active']=None
    raw=json.dumps(prior).encode()
    src.write_bytes(raw)
    run(args('ok'),False)
    Path('vm-foreign').write_text('{}')
    run(migrate,False)
    assert src.read_bytes()==raw and not backup.exists()
    Path('vm-foreign').unlink()
    run(migrate)
    run(migrate)
    assert backup.read_bytes()==raw
    state=status()
    assert state['version']==2 and state['cap_usd'] is None and state['remaining_usd']>30
    assert state['waves']==7 and state['estimated_usd']==.4 and state['used_usd']==.5
    assert state['last']==prior['last']
    run([binary,'recover',ledger])
    run(args('ok',5))
    clean(1)
    assert json.loads((ledger/status()['last']/'disks.json').read_text())['checked']==5
    run(args('fail'),False)
    clean(2)
    run(args('stale'),False)
    clean(3)
    for i,stop in enumerate(('PAUSE','TERM','KILL'),4):
        Path('started').unlink(missing_ok=True)
        with subprocess.Popen(args('sleep'),env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as p:
            for _ in range(200):
                if Path('started').exists():
                    break
                time.sleep(.05)
            assert Path('started').exists() and status()['active'] is not None
            run(args('ok'),False)
            if stop=='PAUSE':
                (ledger/'PAUSE').touch()
            elif stop=='TERM':
                p.terminate()
            else:
                p.kill()
            assert p.wait(timeout=30)!=0
            if stop=='KILL':
                assert status()['active'] is not None and len(list(root.glob('vm-*')))==1
                run(args('ok'),False)
                run([binary,'recover',ledger])
                run([binary,'recover',ledger])
            if stop=='PAUSE':
                run(args('ok'),False)
                (ledger/'PAUSE').unlink()
            clean(i)
    Path('balance').write_text('0.13')
    run(args('ok',5),False)
    assert status()['waves']==13 and len(list(root.glob('vm-*')))==0 and backup.read_bytes()==raw
    print('Offline lifecycle simulation passed. Version 1 migration, early retirement, five hosts, driver failure, heartbeat, lock, PAUSE, SIGTERM, SIGKILL recovery, budget and disk verification.')


if __name__=='__main__':
    if Path(sys.argv[0]).name in ('verda','curl'):
        fake_provider()
    elif 'LEASE_JOURNAL' in os.environ:
        driver()
    else:
        check()
