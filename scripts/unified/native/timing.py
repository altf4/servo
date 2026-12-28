"""Audit a held-out, instrumented round robin and report exact CPU samples."""
import argparse
from array import array
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze

METRICS = ("policy_encode", "actor", "belief_read", "deck_predict", "world_draw",
           "value_encode", "value", "search")


def summarize(samples, rows):
    data = np.frombuffer(samples, dtype=np.uint64)
    calls = len(data)
    if not calls or rows < calls or not data.sum():
        raise ValueError("empty or invalid CPU samples")
    q50, q95 = np.quantile(data, (.50, .95), method="inverted_cdf") / 1000
    total = int(data.sum())
    return dict(calls=calls, rows=rows, cpu_ns=total, mean_call_us=total / (1000 * calls),
                mean_row_us=total / (1000 * rows), p50_call_us=float(q50), p95_call_us=float(q95))


def run(args):
    ref = analyze.reference(args.control)
    seen, schedules = analyze.training_seeds(args.training_schedule, ref[0])
    excluded = len(seen)
    models, runtime = {}, {}
    audit, _ = analyze.panel(args.panel, args.deals, "search", ref, args, seen, models, runtime)
    if "timing.rs" not in runtime["source"]:
        raise ValueError("wrong binary, expected an instrumented profile")
    samples = defaultdict(lambda: array("Q"))
    rows, missing, games = Counter(), Counter(), Counter()
    hashes = {}
    for pair in analyze.PAIRS:
        path = args.panel / pair / "games.jsonl"
        if not path.exists():
            path = path.with_suffix(".jsonl.gz")
        hashes[pair] = audit["pairs"][pair]["games_sha256"]
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
            for line in f:
                game = json.loads(line)
                searches = len(game["player"]["attempts"]), game["opponent_attempts"]
                for arm, counts, n in zip(pair, game["cpu"], searches, strict=True):
                    games[arm] += 1
                    if not counts:
                        if game["outcome"] != "unfinished":
                            raise ValueError("missing CPU samples")
                        missing[arm] += 1
                        continue
                    if counts.get("search", {}).get("rows", 0) != n:
                        raise ValueError("incorrect search attribution")
                    for k, v in counts.items():
                        if k not in METRICS or not 0 < len(v["ns"]) <= v["rows"]:
                            raise ValueError(f"invalid sample {k}")
                        rows[arm, k] += v["rows"]
                        samples[arm, k].extend(v["ns"])
    arms = {arm: {k: summarize(samples[arm, k], rows[arm, k]) for k in METRICS} for arm in "ABC"}
    return dict(arms=arms, scheduled_games=dict(games), missing_games=dict(missing), round=args.round,
                models=models, binary=runtime["binary"], workers=args.workers, deals=args.deals,
                games_sha256=hashes, control=analyze.RELEASE, settings=ref[2]["settings"],
                sources_sha256=hashlib.sha256(runtime["source"].encode()).hexdigest(),
                schedule_seed=audit["schedule_seed"], schedule_sha256=audit["schedule_sha256"],
                excluded_training_deals=excluded, training_schedules=schedules,
                timing="Linux thread CPU time. Quantiles use nearest rank over nonempty calls. "
                       "A call can include multiple inputs. Search includes all nested work and timer overhead.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--training-schedule", type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--control", type=Path, default=analyze.DEFAULT_CONTROL)
    args = parser.parse_args()
    result = run(args)
    with args.report.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
