"""Recompute the baseline benchmark from its schedule and individual games."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

OPPONENTS = dict(defense="smoke", combat="defense", mana="combat",
                 tactics="mana", combined="smoke")
OUTCOMES = ("win", "loss", "draw", "unfinished")
CROSSES = {(0, 0), (0, 1), (1, 0), (1, 1)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def score_interval(points):
    """Reproduce the runner's SplitMix64 resampling in half-point units."""
    mask = (1 << 64) - 1
    state = 42
    n = len(points)
    samples = []
    for _ in range(5000):
        total = 0
        for _ in range(n):
            state = (state + 0x9e3779b97f4a7c15) & mask
            z = ((state ^ (state >> 30)) * 0xbf58476d1ce4e5b9) & mask
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
            total += points[((z ^ (z >> 31)) * n) >> 64]
        samples.append(total)
    samples.sort()
    return [x / (8 * n) for x in (sum(points), samples[125], samples[4874])]


def summarize(stage, stats, deals, rows):
    blocks = [dict() for _ in deals]
    totals, reasons = Counter(), Counter()
    archetypes = defaultdict(Counter)
    for row in rows:
        i, seat, starter = row["pair"], row["candidate_seat"], row["starter"]
        key = (seat, starter)
        where = f"{stage} pair {i} seat {seat} starter {starter}"
        check(all(type(x) is int for x in (i, seat, starter)) and
              0 <= i < len(deals) and key in CROSSES, f"{where} invalid assignment")
        check(key not in blocks[i], f"{where} duplicate game")
        outcome, reason = row["outcome"], row["reason"]
        check(outcome in OUTCOMES, f"{where} invalid outcome")
        if outcome == "unfinished":
            check(isinstance(reason, str) and reason, f"{where} missing failure reason")
            reasons[reason] += 1
        else:
            check(reason is None, f"{where} reason on a completed game")
        blocks[i][key] = outcome
        totals[outcome] += 1
        family = deals[i]["decks"][seat]["family"]
        archetypes[family.split(" / ")[0]][outcome] += 1

    points, complete = [], []
    for i, block in enumerate(blocks):
        check(block.keys() == CROSSES, f"{stage} pair {i} missing {CROSSES - block.keys()}")
        counts = Counter(block.values())
        points.append(4 + counts["win"] - counts["loss"])
        if not counts["unfinished"]:
            complete.append(points[-1])

    w, l, d, u = (totals[k] for k in OUTCOMES)
    finished = w + l + d
    scores = score_interval(points)
    expected = dict(
        opponent=OPPONENTS[stage], games=len(rows), wins=w, losses=l, draws=d, unfinished=u,
        reasons=dict(reasons), steps=sum(r["steps"] for r in rows),
        guard_passes=sum(r["guard_passes"] for r in rows),
        archetype_w_l_d_unfinished={k: [v[x] for x in OUTCOMES] for k, v in archetypes.items()},
        score_and_95pct=scores, score_if_unfinished_lost=(w + d / 2) / len(rows),
        finished_score=(w + d / 2) / finished if finished else None,
    )
    for key, value in expected.items():
        check(stats[key] == value, f"{stage} {key} expected {value}, got {stats[key]}")

    n = len(complete)
    score = f"{sum(complete) / (8 * n):.2%}" if n else "n/a"
    ahead, tied = sum(p > 4 for p in complete), complete.count(4)
    return (f"{stage} vs {OPPONENTS[stage]}  W/L/D/U {w}/{l}/{d}/{u}  "
            f"all {scores[0]:.2%}  complete deals {n}/{len(deals)}  "
            f"score {score}  ahead/tied/behind {ahead}/{tied}/{n - ahead - tied}")


def audit(folder):
    result = json.loads((folder / "result.json").read_text())
    deals = json.loads((folder / "schedule.json").read_text())
    check(deals and len(deals) == result["pairs"], "schedule size mismatch")
    lists = {}
    for i, deal in enumerate(deals):
        check(len(deal["decks"]) == 2, f"pair {i} needs two decks")
        for deck in deal["decks"]:
            key = (deck["family"], deck["variant"])
            check(lists.setdefault(key, deck["cards"]) == deck["cards"], f"changed list {key}")
    if result["coverage"] is not None:
        coverage = result["coverage"]
        check(len(lists) == coverage["selected_lists"], "selected list count mismatch")
        check(len({f for f, _ in lists}) == coverage["selected_families"], "family count mismatch")
    stages = {stage: [] for stage in OPPONENTS if stage in result}
    check(stages, "no stage results found")
    with (folder / "games.jsonl").open() as games:
        for line, text in enumerate(games, 1):
            row = json.loads(text)
            check(row["stage"] in stages, f"games.jsonl line {line} has an unreported stage")
            stages[row["stage"]].append(row)
    return [summarize(stage, result[stage], deals, rows) for stage, rows in stages.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        print(*audit(parser.parse_args().folder), sep="\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")
