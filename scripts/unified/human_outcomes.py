"""Terminal game labels for the frozen 150,047 human Arena recordings.

Each chunk covers 1,024 captures in the certified ledger order. Flat vectors
score, game and seat line up with the native response array for each capture.
For (capture i, response r), look up chunk i//1024 at offsets[i]+r-offsets[
1024*(i//1024)]. Unknown scores are 2 and must be masked. Every atomic choice
from one human reply has this same key. The archived response weight sums to
one per informative reply. Game and seat numbers are one-based.

No final-match outcome or later game's cumulative result supplies a label.
Only the game's own explicit terminal state can do so. Terminal information
never enters the learner's input features.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import orjson


WIDTH = 1024
UNKNOWN = 2
HOME = Path.home()/'benchmarks'
ROOT = HOME/'imitation-expanded-20261214'
NATIVE = ROOT/'native'
ARCHIVE = NATIVE/'arena-native-replays.jsonl.gz'
PACK = ROOT/'rustmage-ed9af17267/feature-refresh/staged-corrected'
OUT = HOME/'servo-unified-architecture-20261226/labels'
INPUT = {
    'raw-files.txt': '74a1aac99403d5169201adae068da2c740750af2039d97f31ce4a27b70c6eb67',
    'native/capture_groups.jsonl.gz': '13738e825237aa8ed33d00fabe7c699e15d7e86a86042409153aad0a5dac5cfd',
    'native/capture_partitions.npy': '7951be75eb95926bdfdfbdb43a54f4fc0f9004d0e5b4be9fa06ee42c8a24f181',
    'native/captures.jsonl.gz': 'e4887f2dc2430ee351008175adff6efd4fce50870ef7dde9870dcd3140b3720a',
    'native/arena-native-replays.jsonl.gz': 'e05e05ac9163b8aaa86d482c59e173fe0520098c631c4393503ddd288086496e',
    'rustmage-ed9af17267/feature-refresh/staged-corrected/dataset.json':
        '2a77781cbb5b683adc25ee409e5bae6c57f6ec704efde12c02e20ae30a24c0e5',
}
RAW = 'faf69dbb3d6e5287027bc652ed1e5643231e746045cad313f2adc4ae65f98bac'
FOLDS = {0:'training', 8:'development', 9:'holdout'}
HEADERS = {'GreToClientEvent','ClientToGremessage','ClientToGreMessage','MatchGameRoomStateChangedEvent'}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    with Path(path).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def put(path, data):
    tmp = path.with_suffix(path.suffix+'.pending')
    tmp.write_bytes(orjson.dumps(data,option=orjson.OPT_SORT_KEYS)+b'\n')
    tmp.replace(path)


def array(path, x):
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as fp:
        np.save(fp, x, allow_pickle=False)
    tmp.replace(path)
    return sha(path)


def inventory():
    for name,digest in INPUT.items():
        require(sha(ROOT/name) == digest, 'input mismatch '+name)
    parts = np.load(NATIVE/'capture_partitions.npy',allow_pickle=False)
    names = (ROOT/'raw-files.txt').read_text().splitlines()
    require(len(parts) == len(names) == 150047, 'capture count')
    offsets = np.zeros(len(parts)+1,np.int64)
    groups = np.empty(len(parts),np.int32)
    split = np.zeros(len(parts),np.uint8)
    raw_sha, blocks, seen = hashlib.sha256(), [], {}
    cursor = 0
    with gzip.open(NATIVE/'captures.jsonl.gz') as source, gzip.open(NATIVE/'capture_groups.jsonl.gz') as components:
        for i,(row,group,part) in enumerate(zip(source,components,parts,strict=True)):
            c,g = orjson.loads(row),orjson.loads(group)
            require(c['index']==g['capture']==i and c['file']==names[i] and Path(names[i]).name==names[i]
                    and c['records']==g['records'] and c['archive_offset']==cursor
                    and g['partition']==('validation' if part else 'training'), f'ledger mismatch {i}')
            key = g['group']
            fold = 8+(hashlib.sha256(('belief-eval-v1/'+key).encode()).digest()[0]&1) if part else 0
            groups[i],split[i] = seen.setdefault(key,(i,fold))
            require(int(split[i])==fold,'split leakage')
            offsets[i+1] = offsets[i]+c['records']
            raw_sha.update((c['sha256']+'  '+c['file']+'\n').encode())
            blocks.append((i,names[i],c['sha256'],cursor,c['archive_bytes'],c['records'],tuple(c['match_ids'])))
            cursor += c['archive_bytes']
    require(raw_sha.hexdigest()==RAW and cursor==ARCHIVE.stat().st_size and offsets[-1]==10088204,
            'incomplete native or raw inventory')
    require([int((split==k).sum()) for k in FOLDS]==[119810,15032,15205],'fold mismatch')
    files = {k:array(OUT/(k+'.npy'),x) for k,x in [('split',split),('group',groups),('offsets',offsets)]}
    return blocks,split,offsets,files


def parse(raw):
    """Select only GameOver blocks and explicit recorder roster entries."""
    teams = defaultdict(set)
    terminal = defaultdict(set)
    endings = {}
    clients = []
    block = -1
    for entry in raw['log'].split('[UnityCrossThreadLogger]')[1:]:
        header,_,body = entry.partition('\n')
        kind = header.rstrip().rsplit(': ',1)[-1]
        if kind not in HEADERS:
            continue
        block += 1
        if kind.startswith('ClientToGre'):
            clients.append(block)
            continue
        if kind=='GreToClientEvent' and 'GameStage_GameOver' not in body:
            continue
        try:
            msg = orjson.loads(body)
        except orjson.JSONDecodeError:
            try:
                msg = json.JSONDecoder().raw_decode(body.lstrip())[0]
            except ValueError:
                continue
        if not isinstance(msg,dict):
            continue
        if kind=='MatchGameRoomStateChangedEvent':
            room = msg.get('matchGameRoomStateChangedEvent',{}).get('gameRoomInfo',{})
            cfg = room.get('gameRoomConfig',{})
            for player in cfg.get('reservedPlayers',[]):
                if raw.get('playerId') and player.get('userId')==raw['playerId'] and cfg.get('matchId'):
                    teams[cfg['matchId']].add((player.get('systemSeatId'),player.get('teamId')))
        else:
            for event in msg.get('greToClientEvent',{}).get('greToClientMessages',[]):
                if not isinstance(event,dict):
                    continue
                info = (event.get('gameStateMessage') or {}).get('gameInfo') or {}
                if info.get('stage')!='GameStage_GameOver':
                    continue
                m,n = info.get('matchID'),info.get('gameNumber')
                if not m or not isinstance(n,int) or n<1:
                    continue
                endings.setdefault((m,n),block)
                results = [r for r in info.get('results',[]) if r.get('scope')=='MatchScope_Game']
                # Arena accumulates prior game results. Use the current result
                # only if its ordinal agrees with the explicit terminal game.
                if len(results)==n:
                    r = results[-1]
                    terminal[m,n].add((r.get('result'),r.get('winningTeamId'),r.get('reason')))
    return teams,terminal,endings,clients


def outcome(team, outcomes):
    if len(outcomes)!=1:
        return UNKNOWN, 'conflicting_results' if outcomes else 'missing_game_result'
    kind,win,reason = next(iter(outcomes))
    if reason=='ResultReason_Timeout':
        return UNKNOWN,'timeout'
    if kind=='ResultType_Draw' and reason in ('ResultReason_Game','ResultReason_Loop'):
        return 0,'draw'
    if kind=='ResultType_WinLoss' and win in (1,2) and reason in ('ResultReason_Game','ResultReason_Concede'):
        return (1 if win==team else -1),('concession' if reason=='ResultReason_Concede' else 'game')
    return UNKNOWN,'other_result'


def extract(rec):
    i,name,digest,at,size,n,match_ids = rec
    packed = (ROOT/'raw'/name).read_bytes()
    require(hashlib.sha256(packed).hexdigest()==digest, f'raw digest {i}')
    raw = orjson.loads(gzip.decompress(packed))
    teams,results,endings,clients = parse(raw)
    with ARCHIVE.open('rb') as fp:
        fp.seek(at)
        a = orjson.loads(gzip.decompress(fp.read(size)))
    responses = a['responses']
    require(a['schema']=='arena-native-replays-v2' and a['replay_id']==name.removesuffix('.json.gz')
            and len(responses)==n and tuple(a['match_ids'])==match_ids, f'archive order {i}')
    stats = Counter(captures=1,responses=n)
    games = {(r['match_id'],r['game_number']) for r in responses if r['match_id'] and r['game_number']}
    games.update(endings)
    labels = {}
    for m,g in games:
        roster = teams.get(m,set())
        seat,team = next(iter(roster)) if len(roster)==1 else (0,0)
        if m not in match_ids or seat not in (1,2) or team not in (1,2):
            score,reason = UNKNOWN,'roster'
        else:
            score,reason = outcome(team,results[m,g])
        labels[m,g] = seat,team,score
        stats['games']+=1
        stats['game_'+reason]+=1
        if score!=UNKNOWN:
            stats['known_games']+=1
            stats['wins' if score==1 else 'losses' if score==-1 else 'draws']+=1
    aligned = clients==[r['block_index'] for r in responses]
    if not aligned:
        stats['block_mismatch_captures']+=1
    score = np.full(n,UNKNOWN,np.int8)
    game = np.zeros(n,np.uint16)
    seat = np.zeros(n,np.uint8)
    for j,r in enumerate(responses):
        require(r['index']==j, f'native index {i}/{j}')
        key = r['match_id'],r['game_number']
        game[j],seat[j] = key[1] or 0,r['seat'] or 0
        player,team,label = labels.get(key,(None,None,UNKNOWN))
        obs = a['observations'][r['observation']]
        info = obs.get('gameInfo') or {}
        if not aligned or label==UNKNOWN:
            stats['missing_terminal_or_alignment']+=1
        elif player!=r['seat'] or player!=obs.get('recordingSeat') or team not in {
            p.get('teamId') for p in obs.get('players',[]) if p.get('systemSeatNumber')==player}:
            stats['missing_seat']+=1
        elif info.get('gameNumber')!=key[1] or r['block_index']>=endings[key] or info.get('stage')=='GameStage_GameOver':
            stats['unmatched_or_terminal_state']+=1
        elif r['administrative'] or r['server_rejected'] or r['server_rewound'] or not r['quality']['state_id_matches']:
            stats['ineligible_reply']+=1
        else:
            score[j] = label
            stats['assigned']+=1
    return score,game,seat,stats


def audit_policy(offsets,split):
    """Prove the v6 response keys fit the archive and report mapped action coverage."""
    labels = np.empty(int(offsets[-1]),np.int8)
    for i in range(0,len(split),WIDTH):
        with np.load(OUT/f'chunk-{i//WIDTH:05}.npz',allow_pickle=False) as z:
            labels[offsets[i]:offsets[min(len(split),i+WIDTH)]] = z['score']
    metrics = {name:Counter() for name in FOLDS.values()}
    data = orjson.loads((PACK/'dataset.json').read_bytes())
    for shard in data['shards']:
        def read(name):
            fn = name+'.npy'
            path = PACK/shard['path']/fn
            require(sha(path)==shard['files'][fn]['sha256'],f'shard changed {fn}')
            return np.load(path,allow_pickle=False)
        cap,reply,weight = map(read,['capture','response','sample_weight'])
        require(len(cap)==len(reply)==len(weight)==shard['samples'] and cap.min()>=0 and cap.max()<len(split)
                and reply.min()>=0 and np.all(reply < offsets[cap+1]-offsets[cap]),'invalid response key')
        folds = split[cap]
        require(np.all((folds==0)==(shard['partition']=='training')), 'incorrect BC split')
        known = labels[offsets[cap]+reply] != UNKNOWN
        for fold,name in FOLDS.items():
            selected = folds==fold
            good = known & selected
            m = metrics[name]
            m['examples']+=int(selected.sum())
            m['assigned']+=int(good.sum())
            m['weight']+=float(weight[selected].sum(dtype=np.float64))
            m['assigned_weight']+=float(weight[good].sum(dtype=np.float64))
    require(metrics['training']['examples']==9533366 and sum(m['examples'] for m in metrics.values())==11949270,
            'packed decision count')
    return metrics


def run():
    begin = time.time()
    require(OUT.is_dir() and OUT.resolve()==Path(os.environ['RESULTS']).resolve(), 'unexpected destination')
    print('Verifying dataset and archive hashes',flush=True)
    blocks,split,offsets,files = inventory()
    identity = dict(version=1,source=sha(__file__),inputs=INPUT,raw=RAW,files=files,width=WIDTH,
                    unknown=UNKNOWN,captures=len(blocks),responses=int(offsets[-1]))
    manifest = OUT/'manifest.json'
    if manifest.exists():
        require(orjson.loads(manifest.read_bytes())==identity,'changed extractor or inputs')
    else:
        put(manifest,identity)
    sums = {name:Counter() for name in FOLDS.values()}
    chunks = []
    workers = 12
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for start in range(0,len(blocks),WIDTH):
            end = min(start+WIDTH,len(blocks))
            path = OUT/f'chunk-{start//WIDTH:05}.npz'
            receipt = path.with_suffix('.json')
            if receipt.is_file():
                info = orjson.loads(receipt.read_bytes())
                require(info['start']==start and info['end']==end and info['manifest']==sha(manifest)
                        and info['sha256']==sha(path),f'damaged chunk {start}')
            else:
                stats = {name:Counter() for name in FOLDS.values()}
                rows = list(pool.map(extract,blocks[start:end],chunksize=4))
                for fold,(_,_,_,items) in zip(split[start:end],rows,strict=True):
                    stats[FOLDS[int(fold)]].update(items)
                arrays = {name:np.concatenate([r[j] for r in rows]) for j,name in enumerate(('score','game','seat'))}
                require(len(arrays['score'])==offsets[end]-offsets[start],'unaligned response count')
                tmp = path.with_suffix('.pending')
                with tmp.open('wb') as fp:
                    np.savez(fp,**arrays)
                tmp.replace(path)
                info = dict(start=start,end=end,counts=stats,manifest=sha(manifest),sha256=sha(path))
                put(receipt,info)
            chunks.append(sha(receipt))
            for name in sums:
                sums[name].update(info['counts'][name])
            progress = dict(captures=end,chunks=len(chunks),seconds=time.time()-begin,counts=sums)
            print('Verified',end,'captures',int(progress['seconds']),'s',sum(x['assigned'] for x in sums.values()),
                  'mapped responses',flush=True)
            put(OUT/'progress.json',progress)
    print('Verifying all v6 decision keys',flush=True)
    bc = audit_policy(offsets,split)
    final = dict(manifest=sha(manifest),chunks=chunks,counts=sums,policy=bc,workers=workers,seconds=time.time()-begin)
    put(OUT/'finished.json',final)
    print('Verified full outcome archive',sums,bc,flush=True)


if __name__=='__main__':
    run()
