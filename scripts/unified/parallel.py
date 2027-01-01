"""Measure identical supervised epochs in isolated processes sharing one GPU."""
from pathlib import Path
import os
import subprocess
import sys
import time

from assets import load,sha,write,check


def launch(root,probe,log,through):
    workers={}
    try:
        for arm in 'ABC':
            workers[arm]=subprocess.Popen([sys.executable,'-Bu','main.py','probe' if probe else 'train'],
                             env=dict(os.environ,BC_ARM=arm,BC_ROOT=str(root),BC_THROUGH=str(through)))
        while any(proc.poll() is None for proc in workers.values()):
            for arm,proc in workers.items():
                check(proc.poll() in (None,0),f'worker {arm} failed ({proc.returncode})')
            time.sleep(1)
        for arm,proc in workers.items():
            check(proc.wait()==0,'failed child '+arm)
        log('concurrent workers complete')
    finally:
        for proc in workers.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in workers.values():
            proc.wait()


def compare(serial,parallel,out):
    result={}
    digests={}
    for mode,folder in [('serial',serial),('concurrent',parallel)]:
        rows=[load(folder/a/'epoch-01/complete.json') for a in 'ABC']
        digests[mode]=[r['digest'] for r in rows]
        check(len({r['policy']['samples'] for r in rows})==1,'budget')
        t0=min(r['started'] for r in rows)
        t1=max(r['ended'] for r in rows)
        wall=t1-t0 if mode=='concurrent' else sum(r['ended']-r['started'] for r in rows)
        result[mode]=dict(active_wall_seconds=wall,samples_per_second=sum(
            r['policy']['samples'] for r in rows)/wall,epochs=rows)
    result.update(speedup=result['serial']['active_wall_seconds']/result['concurrent']['active_wall_seconds'],
                  equal_weights=digests['serial']==digests['concurrent'])
    write(out/'parallel.json',result)
    return result
