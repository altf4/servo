"""Read one or more merged native audit directories. Print one JSON line per round.

Only naturally finished games have per-seat planner receipts. A failed planner
attempt uses a fallback move and does not by itself mean the game failed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def games(rows):
    reasons = Counter(r['error'] for r in rows if 'error' in r)
    failed = sum(reasons.values())
    accepted = sum(r['accepted'] for r in rows)
    return dict(starts=len(rows), finished=len(rows)-failed, accepted=accepted,
                failed=failed, reasons=dict(reasons),
                failed_pairs=len({r['block'] for r in rows if 'error' in r}),
                discarded_finished=len(rows)-failed-accepted)


def planner(rows):
    totals = Counter()
    errors = Counter()
    affected = Counter()
    seats = [Counter(), Counter()]
    fallback_games = 0
    for r in rows:
        causes = set()
        check(len(r['seats']) == 2, 'missing player receipt')
        for seat, s in zip(seats, r['seats']):
            failed = sum(s['errors'].values())
            check(0 <= s['overrides'] <= s['completed'] and
                  s['attempts'] == s['completed'] + failed, 'inconsistent planner counts')
            seat.update(attempts=s['attempts'], completed=s['completed'],
                        overrides=s['overrides'], failed=failed)
            errors.update(s['errors'])
            causes.update(s['errors'])
        affected.update(causes)
        fallback_games += bool(causes)
    for s in seats:
        totals.update(s)
    return dict(games=len(rows), **totals, errors=dict(errors),
                games_with_errors=fallback_games, games_by_error=dict(affected), seats=seats)


def audit(root):
    files = ('batch.json', 'summary.json', 'protocol.json', 'starts.jsonl', 'schedule.json')
    seal = json.loads((root/'merged.json').read_bytes())
    data = {f:(root/f).read_bytes() for f in files}
    digests = {f:hashlib.sha256(b).hexdigest() for f,b in data.items()}
    check(digests == seal['files'], 'changed aggregate receipts')
    batch, summary, proto = (json.loads(data[f]) for f in files[:3])
    rows = [json.loads(r) for r in data['starts.jsonl'].splitlines()]
    starts = {r['index']:r for r in rows}
    natural = [r for r in rows if 'error' not in r]
    accepted = [r for r in natural if r['accepted']]
    target = proto['target']
    ppo = proto['mode'] == 'ppo'
    check(proto['mode'] in ('warmup','ppo') and batch['round'] == proto['round']
          and all(proto[k] == seal[k] for k in ('round','domain','mode','target'))
          and summary['starts_sha256'] == digests['starts.jsonl']
          and proto['schedule'] == digests['schedule.json'], 'wrong protocol or digest')
    check(len(starts) == len(rows) and all(i in starts for i in range(target))
          and batch['games'] == accepted, 'missing start or admission mismatch')
    replacements = Counter()
    missing = Counter()
    for i, r in starts.items():
        other = starts[i ^ 1]
        check(r['block'] == i//2 and r['split'] == i//2%10 and
              r['shard'] == other['shard'] and r['seed'] == other['seed'],
              'invalid pair')
        expected = 'error' not in r and (not ppo or 'error' not in other)
        check(r['accepted'] is expected, 'incorrect admission')
        if not i % 2:
            key = (r['shard'], r['split'])
            if i >= target:
                replacements[key] += 1
            if ppo and not expected:
                missing[key] += 1
    check(replacements == missing, 'wrong reserve usage')
    total, search = games(rows), planner(natural)
    check(all(total[k] == summary[k] for k in ('starts','finished','accepted','reasons'))
          and all(search[k] == summary[k] for k in ('attempts','completed','overrides'))
          and [s['attempts'] for s in search['seats']] == summary['per_seat'],
          'summary mismatch')
    return dict(round=proto['round'], mode=proto['mode'], domain=proto['domain'],
                manifest=seal['manifest'], target=target, total=total,
                primary=games([r for r in rows if r['index'] < target]),
                replacements=games([r for r in rows if r['index'] >= target]),
                shards=[games([r for r in rows if r['shard'] == i])
                        for i in range(seal['shards'])],
                planner_finished=search, planner_accepted=planner(accepted),
                planner_fitting=planner([r for r in accepted if r['split'] < 8]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path, nargs='+')
    for path in parser.parse_args().audit:
        print(json.dumps(audit(path), sort_keys=True))
