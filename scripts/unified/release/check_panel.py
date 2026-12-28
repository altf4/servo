"""Verify the frozen round 125 versus Control evidence without running either player.

Usage: python3 -B check_panel.py WORKSPACE_ROOT
Print one release metadata object on success. Confidence bounds come from both
pinned analyses. The published player's bytes must be checked separately against
the round-125 receipt when packaging.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


STUDY = 'servo-unified-vs-control-20261228'
CONTROL = 'belief-search-unified-2026-12-25'
CHECKSUMS = '00f1444381dc6bbd545f63c42f1f84692358650ac589431aed3875b05d9d440a'
GAMES, DEALS = 20000, 5000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hashes(path):
    return {name: digest for digest, name in (s.split('  ', 1) for s in path.read_text().splitlines())}


def verify_files(folder, expected):
    for name, digest in expected.items():
        check(sha(folder/name) == digest, f'hash mismatch for {folder/name}')


def training(study, audit, seeds, p, final):
    """Follow all immutable learner links, including the unused reserve seeds."""
    root = study.parent/'servo-unified-rl-100k-20261227'
    il = study.parent/'servo-unified-architecture-20261226/imitation'
    status = read(study/'raytracer.json')
    check(status['service'] == 'success' and status['status']['phase'] == 'completed'
          and status['status']['next'] == 126, 'incomplete training')
    key = audit['exact_seed_audit']
    receipts = key['receipt_sha256']
    parent = root/'imitation/complete.json'
    prev, link = read(parent), sha(parent)
    cfg = read(root/'receipts/round-000/complete.json')['config']
    check(not cfg['smoke'] and cfg['branch'] == 'C' and cfg['rounds'] == 125
          and cfg['seed'] == 42 and link == cfg['imitation']['C/round-00/complete.json'],
          'unexpected training configuration')
    verify_files(il, cfg['imitation'])
    epoch = read(il/'C/epoch-10/complete.json')
    check(epoch['epoch'] == 10 and epoch['digest'] == prev['digest']
          and epoch['lock'] == cfg['imitation']['lock.json'], 'unmatched imitation checkpoint')
    totals = Counter()
    seen = set()
    for i in range(126):
        name = f'round-{i:03d}'
        path = root/'receipts'/name/'complete.json'
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        check(digest == receipts[name], f'changed {name} receipt')
        row = json.loads(raw)
        d, player = row['input'], row['player']
        check(row['round'] == player['round'] == i and row['arm'] == player['arm'] == 'C'
              and row['config'] == cfg and row['parent'] == link and row['parent_digest'] == prev['digest']
              and row['parent_manifest'] == prev['player']['manifest'], f'disconnected {name}')
        batch = set(d['seeds'])
        check(len(batch) == len(d['seeds']) == (500 if i == 0 else 750 if i <= 5 else 3000)
              and batch.isdisjoint(seen) and batch.isdisjoint(seeds), f'seed overlap in {name}')
        seen.update(batch)
        if i == 0:
            check(d['search']['attempts'] == 0 and len(row['update']['epochs']) == 4, 'unexpected warmup')
            totals['warmup_accepted'] = d['accepted']
        else:
            epochs = row['update']['epochs']
            check(row['initial_optimizer'] == prev['optimizer'] and len(epochs) == 2
                  and all(e['policy']['samples'] == d['decisions'] and e['kl']['accepted'] for e in epochs)
                  and (d['accepted'], d['fitting'], d['development'], d['holdout']) == (1000, 800, 100, 100),
                  f'incomplete PPO update in {name}')
            totals.update(rounds=1, games=d['fitting'], decisions=d['decisions'], ppo_starts=d['starts'],
                          excluded=d['development']+d['holdout'])
        if i in (0, 125):
            for filename, value in [('complete.json', digest), ('state.pt', row['checkpoint']),
                                    ('model/assets/manifest.json', player['manifest']),
                                    ('model/outcome-v1/sampled.json', player['value'])]:
                check(status['files'][f'training/{name}/{filename}'] == value, f'{name}/{filename}')
        prev, link = row, digest
    summary = read(study/'training-audit.json')
    check(all(summary[k] == v for k, v in totals.items())
          and totals['games'] == status['status']['training_games'] == 100000, 'training totals')
    check(player['manifest'] == p['model_manifest'] == summary['manifest'] == final['assets/manifest.json']
          and player['value'] == p['sampled'] == final['outcome-v1/sampled.json']
          and all(final['assets/'+k] == v for k, v in player['files'].items()), 'wrong final player')
    old = study.parent/'servo-r41-vs-baseline-v2-20261227/schedule.json'
    prior = {x['seed'] for x in read(old)}
    check(sha(old) == sha(study.parent/'servo-r50-vs-baseline-v2-20261227/schedule.json')
          == key['prior_schedule_sha256'] and prior.isdisjoint(seeds) and len(prior) == key['prior_deals']
          and len(seen) == key['ppo_seeds'] + key['warmup_seeds']
          and key['ppo_rounds'] == totals['rounds'] and len(receipts) == 126
          and key['ppo_overlap'] == key['prior_overlap'] == key['warmup_overlap'] == 0, 'seed audit')
    return dict(totals, receipt_sha256=link, checkpoint_sha256=row['checkpoint'])


def identities(root, study, p, audit, sums):
    """Check the immutable Control folder, independent of the current control alias."""
    control = root/'replays/numpy/base-models'/CONTROL
    verified = read(study/'verified.json')
    chosen = read(study/'selection.json')
    opp = p['control_opponent']
    protocol = read(control/'evaluation-protocol.json')
    check(chosen['name'] == opp['release'] == p['opponent'] == CONTROL
          and p == dict(read(study/'common.json'), arm='control', opponent=CONTROL)
          and p['candidate'] == 'unified C round 125' and p['schema'] == 259
          and p['games'] == GAMES and p['deals'] == DEALS, 'panel identity')
    verify_files(control, verified['control']['inputs'])
    verify_files(control, chosen['files'])
    check(read(control/'assets/manifest.json') == opp['player']
          and sha(control/'assets/manifest.json') == p['control_manifest'] != p['model_manifest']
          and sha(control/'base-model.json') == p['control_base']
          and sha(control/'outcome-v1/sampled.json') == p['control_sampled'] == opp['values']['sampled.json']
          and sha(control/'evaluation-protocol.json') == opp['evaluation_protocol_sha256'], 'Control binding')
    check(protocol['config']['player'] == p['settings'] == opp['settings']
          and protocol['config']['seconds'] == p['seconds'] and protocol['selection'] == p['mode'] == 'search'
          and protocol['temperature'] == p['temperature'] == .5
          and p['catalog'] == protocol['catalog'] == sha(control/'family-decks.json')
          == audit['catalog_inputs']['family-decks.json'], 'inconsistent search configuration')
    payload = hashes(study/'wave-01/payload.sha256')
    check(p['binary'] == payload['./bin/belief-search'] == sha(study/'build-01/belief-search')
          and p['schedule'] == payload['./schedule.json'] == sums['schedule.json'] == audit['schedule_sha256']
          and p['seed'] == audit['seed'], 'worker binary or schedule')
    for role in ('control', 'final'):
        evidence = verified[role]
        check(evidence['equal_on_synthetic_inputs'] and evidence['runner'] == p['binary']
              and all(payload[f'./{role}/{k}'] == v for k, v in evidence['inputs'].items()), role+' payload')
    catalog = read(control/'family-decks.json')
    variants = {(f['id'], v['id']) for f in catalog['families'] for v in f['variants']}
    check(len(variants) == audit['catalog_lists'], 'invalid deck catalog')
    return variants, verified['final']['inputs']


def assignments(plans, variants, audit):
    check(len(plans) == GAMES, 'schedule size')
    seeds, pairs, archetypes = set(), set(), Counter()
    for i, d in enumerate(plans):
        first = plans[4*(i//4)]
        check((d['index'], d['block_id'], d['learner_seat'], d['starting_player'])
              == (i, i//4, i%2, f'P{i//2%2}')
              and all(d[k] == first[k] for k in ('seed', 'decks', 'deck_variants')), f'bad start {i}')
        if i % 4 == 0:
            pair = frozenset(zip(d['decks'], d['deck_variants'], strict=True))
            check(len(pair) == 2 and pair <= variants, f'unknown or repeated deck at {i}')
            pairs.add(pair)
            archetypes[' vs '.join(sorted(deck.partition(' / ')[0] for deck, _ in pair))] += 1
            seeds.add(d['seed'])
    check(len(seeds) == len(pairs) == DEALS and archetypes == audit['deals_by_archetype_pair'],
          'unbalanced or repeated deals')
    return seeds


def workers(study, sums):
    """Bind every unwrapped row to its allocated and sealed worker log."""
    merged = read(study/'consolidation.json')
    check(merged['games'] == GAMES and merged['sha256']['control'] == sums['control/games.jsonl'],
          'consolidation digest')
    rows = {}
    for part in merged['logs']:
        path = study/part['wave']/part['host']
        jobs = set(read(path/'jobs.json'))
        done = read(path/'done.json')
        h = hashlib.sha256()
        with (path/'games.jsonl').open('rb') as stream:
            for line in stream:
                h.update(line)
                key, _, game = line.partition(b',')
                i = int(key[1:])
                check(key.startswith(b'[') and game.endswith(b']\n') and i in jobs and i not in rows,
                      f'bad worker row {i}')
                rows[i] = hashlib.sha256(game[:-2]+b'\n').digest()
        check(part['sealed'] and not part['truncated_bytes'] and done['rows'] == part['rows'] == len(jobs)
              and h.hexdigest() == done['sha256'] == part['sha256'], 'worker receipt')
    check(len(rows) == GAMES, 'incomplete worker logs')
    return rows


def outcomes(study, plans, rows, report):
    counts, reasons, attempts, completed, changes = (Counter() for _ in range(5))
    with (study/'control/games.jsonl').open('rb') as raw, (study/'control/games.csv').open(newline='') as fp:
        for i, (d, line, row) in enumerate(zip(plans, raw, csv.DictReader(fp), strict=True)):
            check(hashlib.sha256(line).digest() == rows[i], f'unmatched worker row {i}')
            g = json.loads(line)
            y, why = g['outcome'], g.get('reason') or ''
            check(g['index'] == i and y in ('win','loss','draw','unfinished')
                  and bool(why) == (y == 'unfinished') and not g['v2_calls'], f'invalid outcome {i}')
            counts[y] += 1
            if why:
                reasons[why] += 1
            s = d['learner_seat']
            expected = dict(index=i, block_id=d['block_id'], seed=d['seed'], seat=f'P{s}',
                            starter=d['starting_player'], play_draw='play' if s == i//2%2 else 'draw',
                            self_deck=d['decks'][s], opponent_deck=d['decks'][1-s],
                            self_variant=d['deck_variants'][s], opponent_variant=d['deck_variants'][1-s],
                            outcome=y, reason=why, turns=g['actor']['turns'], steps=g['actor']['steps'])
            trace = g['player']['attempts']
            for name, a, c, x in [('search', len(trace), sum(t.get('failure') is None for t in trace),
                                   sum(t['changed'] for t in trace)),
                                  ('opponent_search', g['opponent_attempts'], g['opponent_completed'],
                                   g.get('opponent_changes', 0))]:
                check(0 <= x <= c <= a, f'invalid search counters {i}')
                attempts[name] += a
                completed[name] += c
                changes[name] += x
                if name == 'search':
                    expected.update(attempts=a, completed=c, changed=x, fallbacks=a-c)
                else:
                    expected.update(opponent_attempts=a, opponent_completed=c, opponent_changes=x,
                                    opponent_fallbacks=a-c)
            check(all(row[k] == str(v) for k, v in expected.items()), f'CSV mismatch at {i}')
    for name in ('search', 'opponent_search'):
        a = report[name]
        check(a['attempts'] == attempts[name] and a['completed'] == completed[name]
              and a['changed'] == changes[name] > 0, name+' totals')
    w, l, d, u = (counts[k] for k in ('win', 'loss', 'draw', 'unfinished'))
    return dict(games=GAMES, wins=w, losses=l, draws=d, unfinished=u, reasons=dict(reasons),
                score=(2*w+d+u)/(2*GAMES), unfinished_as_losses=(2*w+d)/(2*GAMES), win_rate=w/GAMES)


def verify(root):
    study = root/'outputs'/STUDY
    check(sha(study/'SHA256SUMS') == CHECKSUMS, 'unexpected study digest')
    sums = hashes(study/'SHA256SUMS')
    verify_files(study, sums)
    verify_files(study/'build-01', hashes(study/'build-01/SHA256SUMS'))
    p, audit = read(study/'control/protocol.json'), read(study/'schedule-audit.json')
    variants, final = identities(root, study, p, audit, sums)
    plans = read(study/'schedule.json')
    seeds = assignments(plans, variants, audit)
    trained = training(study, audit, seeds, p, final)
    a, b = read(study/'control/analysis.json'), read(study/'strength.json')
    check(a['protocol'] == p and a['games_csv_sha256'] == sums['control/games.csv']
          and a['bootstrap'] == b['bootstrap'] and a['bootstrap']['unit'] == 'four-game deal',
          'analysis binding')
    for result in (a, b):
        check(all(sums[k if k == 'schedule.json' else 'control/'+k] == v
                  for k, v in result['inputs'].items()), 'analysis inputs')
    totals = outcomes(study, plans, workers(study, sums), a)
    check(totals == b['results'] and all(a['results'][k] == v for k, v in totals.items()),
          'unmatched results')
    for metric in ('score', 'unfinished_as_losses'):
        ci = a['intervals'][metric]
        check(.5 < ci['low'] <= ci['estimate'] == totals[metric] <= ci['high']
              and [ci['low'], ci['high']] == b['intervals_95pct'][metric], metric+' win not established')
    check(a['score_and_95pct'] == [totals['score'], *b['intervals_95pct']['score']], 'headline')
    proof = {k: sums[k] for k in ('schedule.json', 'control/protocol.json', 'control/analysis.json',
                                  'control/games.csv', 'control/games.jsonl', 'strength.json')}
    proof['SHA256SUMS'] = CHECKSUMS
    return dict(study=STUDY, candidate=p['candidate'], opponent=CONTROL, model_manifest=p['model_manifest'],
                sampled=p['sampled'], control_manifest=p['control_manifest'], catalog=p['catalog'],
                deals=DEALS, **totals, score_and_95pct=a['score_and_95pct'], training=trained,
                seed_audit={k: v for k, v in audit['exact_seed_audit'].items() if k != 'receipt_sha256'},
                sha256=proof)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(verify(parser.parse_args().root), separators=(',', ':'), sort_keys=True, allow_nan=False))
