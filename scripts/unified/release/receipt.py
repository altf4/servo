"""Bind the exact tested C export to the paired head-to-head and frozen search profile."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
SERVO = HERE.parents[2]
ROOT = SERVO.parent
REG = ROOT/'replays/numpy/base-models'
TARGET = 'belief-search-unified-c-100k-2026-12-28'
PREVIOUS = 'belief-search-unified-2026-12-25'
OLD = REG/PREVIOUS
MODEL = SERVO/'models/belief-search-unified-c-100k-20261228'
OUT = ROOT/'outputs/servo-control-unified-c-20261228'
PANEL = ROOT/'outputs/servo-unified-vs-control-20261228'
RL = ROOT/'outputs/servo-unified-rl-100k-20261227'
ROUND = RL/'receipts/round-125'
PLAYER = ROUND/'model'
BASE = '320fab65726e94082aa0325061d492a4bbcfd23699b405ecc263614c96c34dc6'
MANIFEST = '74c7c680e8fa7ba48c5dbf68587347c3385ad018913b0a2cad2abeed45752fe2'
CHECKPOINT = 'd23161ae2ae3baedb1659fed54069eca8f71df541cced6a6cdbdad41405090be'
EVAL = '173e3394da60f164fee058a8d8909e179c070f1efc64d80d2c0bf38d53d42ec6'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_bytes())

def save(p,obj):
    data=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('x') as f:
            f.write(data)
    check(p.read_text()==data,'immutable file changed '+str(p))

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        with dst.open('xb') as out, src.open('rb') as f:
            shutil.copyfileobj(f,out)
        shutil.copymode(src,dst)
    check(sha(src)==sha(dst),str(dst))

def prepare():
    trial=PANEL/'control/analysis.json'
    check(sha(trial)==EVAL and sha(OLD/'base-model.json')==BASE and
          sha(ROUND/'complete.json')=='02c81893e9b6da4af6bb953b4e959fc18785a0d387685565e7a6a3f6698ce661','release inputs')
    a=read(trial)
    p=a['protocol']
    meta=read(ROUND/'complete.json')
    ident=meta['player']
    manifest=read(PLAYER/'assets/manifest.json')
    config=read(OLD/'control.json')
    check(p['control_base']==BASE and p['opponent']==PREVIOUS and p['settings']==config['player']
          and config['seconds']==p['seconds'] and sha(OLD/'family-decks.json')==p['catalog'],'profile')
    check(a['results']['games']==20000 and a['score_and_95pct'][1]>.5 and p['schema']==259 and
          sha(PANEL/'schedule.json')==p['schedule'] and p['temperature']==.5,'evaluation')
    check(sha(PLAYER/'assets/manifest.json')==MANIFEST==p['model_manifest']==ident['manifest'] and
          read(PLAYER/'receipt.json')==ident and meta['checkpoint']==CHECKPOINT and
          manifest['files']==ident['files'] and manifest['rl']['round']==125 and manifest['rl']['branch']=='C','challenger')
    for name,h in manifest['files'].items():
        check(sha(PLAYER/'assets'/name)==h,name)
    values={n:sha(PLAYER/'outcome-v1'/n) for n in ('board.json','visible.json','sampled.json')}
    check(values['sampled.json']==p['sampled']==ident['value'] and
          read(PLAYER/'outcome-v1/sampled.json')['temperature']==meta['temperature'],'value')
    copy(OLD/'control.json',MODEL/'control.json')
    copy(trial,MODEL/'evaluation-result.json')
    value=MODEL/'outcome-v1/protocol.json'
    save(value,dict(version=2,kind='shared',branch='C',width=192,scoring_seat_first=True,
         graph_sha256=manifest['files']['graph.json'],actor_sha256=manifest['files']['weights.f32'],
         network='shared policy graph with reader and value projections in assets/graph.json',
         calibration='development games',temperature=meta['temperature'],signed_ppo='2*p-1',
         sampled='outcome-v1/sampled.json supplies scales and temperature',
         untrained_diagnostics=['board.json','visible.json']))
    values['protocol.json']=sha(value)
    receipt=dict(format=1,release=TARGET,previous_release=PREVIOUS,previous_base_sha256=BASE,
        config=config,selection=p['mode'],baseline_selection='sampled',temperature=p['temperature'],
        rules=p['engine'],schema=p['schema'],catalog=p['catalog'],control=read(OLD/'evaluation-protocol.json')['control'],
        player=manifest,manifest_sha256=MANIFEST,values=values,training_checkpoint=CHECKPOINT,
        evaluation='paired full-search games against '+PREVIOUS,validation_games=20000,
        deals=5000,schedule=p['schedule'],evaluation_seed=p['seed'],evaluation_binary=p['binary'],
        result_sha256=EVAL,score_and_95pct=a['score_and_95pct'])
    save(MODEL/'evaluation-protocol.json',receipt)
    return sha(MODEL/'evaluation-protocol.json')

if __name__=='__main__':
    print(prepare())
