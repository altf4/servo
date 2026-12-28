"""Audit closed unified-round-robin panels and chart first-named player scores.

Run locally after transferring MATCH/{search,policy} with all three subpanels.
Supply --training-schedule for each preserved schedule or training directory.
Only full four-game deals enter bootstrap draws. No game is discarded from
the primary result, including games interrupted by the worker watchdog.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from relationship_gameplay.analyze import (  # noqa: E402
    Catalog, REPS, SCORE, bootstrap, check, indices, load, sha,
)

RELEASE = "belief-search-unified-2026-12-25"
BASE_SHA = "320fab65726e94082aa0325061d492a4bbcfd23699b405ecc263614c96c34dc6"
DEFAULT_CONTROL = HERE.parents[2] / "replays/numpy/base-models" / RELEASE
PAIRS = ("CB", "CA", "BA")
MODES = ("search", "policy")


def reference(control):
    check(sha(control / "base-model.json") == BASE_SHA, "Control registry digest")
    files = load(control / "base-model.json")["files"]
    for name in ("control.json", "family-decks.json", "verify/mirror/protocol.json"):
        check(sha(control / name) == files[name], f"altered Control input {name}")
    profile = load(control / "verify/mirror/protocol.json")["opponent"]
    check(profile["release"] == RELEASE and profile["settings"] == load(control / "control.json")["player"],
          "release profile mismatch")
    return Catalog(control / "family-decks.json"), files, profile


def training_seeds(paths, catalog):
    used, schedules = set(), set()
    for path in paths:
        files = list(path.rglob("schedule.json")) if path.is_dir() else [path]
        check(files, f"no schedules in {path}")
        for file in files:
            proto = load(file.with_name("protocol.json"))
            code = sha(file)
            check(proto["mode"] in ("warmup", "ppo") and code == proto["schedule"],
                  f"bad training schedule {file}")
            # Arm-specific PPO runs intentionally repeat scheduled starts.
            if code not in schedules:
                seeds = catalog.verify(load(file), proto["schedule_seed"], training=True)
                check(not used.intersection(seeds), f"overlapping training schedules {file}")
                used.update(seeds)
                schedules.add(code)
    return used, sorted(schedules)


def identity(name, entry, rnd, files, models):
    raw = entry["model"]
    rl, actual = raw["rl"], raw["files"]
    check(rl["round"] == rnd and rl["branch"] == name and rl["initialization"] == "scratch"
          and rl["parent"] is None and raw["shared_leaf"], f"wrong checkpoint for {name}")
    for key in ("tables.json", "encoder.json", "semantics.json"):
        check(actual[key] == files["assets/" + key], f"{name} changed {key}")
    check(("graph.json" in actual) == (name != "A"), f"{name} graph mode")
    check(actual["weights.f32"] != files["assets/weights.f32"] and
          entry["values"]["sampled.json"] != files["outcome-v1/sampled.json"], "Control weights")
    ref = dict(manifest=entry["manifest_sha256"], files=actual, values=entry["values"])
    check(models.setdefault(name, ref) == ref, f"{name} checkpoint changed between comparisons")


def game_data(path, n, mode, native):
    raw = path / "games.jsonl"
    if not raw.exists():
        raw = path / "games.jsonl.gz"
    totals, errors, work, sources = Counter(), Counter(), Counter(), Counter()
    scores = np.full(n, np.nan)
    finished = np.zeros(n, dtype=bool)
    times = np.zeros(n, dtype=np.int64)
    checksum = hashlib.sha256()
    with (gzip.open(raw, "rb") if raw.suffix == ".gz" else raw.open("rb")) as fp:
        for line in fp:
            checksum.update(line)
            row = json.loads(line)
            i, y = row["index"], row["outcome"]
            check(0 <= i < n and np.isnan(scores[i]), f"invalid or duplicate index {path} {i}")
            check(y in SCORE and (y == "unfinished") == (row["reason"] is not None), "outcome mismatch")
            scores[i] = SCORE[y]
            finished[i] = y != "unfinished"
            times[i] = row["us"]
            totals[y] += 1
            if row["reason"] is not None:
                errors[row["reason"]] += 1
            check(times[i] > 0 or y == "unfinished", "missing duration")
            p = row["player"]
            delta = sum(int(r["changed"]) for r in p["attempts"])
            check(delta == p["changed"], "wrong override count")
            totals["changed"] += p["changed"]
            totals["nonforced"] += p["nonforced"]
            totals["attempts"] += len(p["attempts"])
            check(0 <= row["opponent_completed"] <= row["opponent_attempts"], "opponent search counts")
            totals["opponent_attempts"] += row["opponent_attempts"]
            totals["opponent_completed"] += row["opponent_completed"]
            totals["opponent_changed"] += row.get("opponent_changes") or 0
            check("opponent_changes" in row or not finished[i], "missing opponent counters")
            for attempt in p["attempts"]:
                if attempt.get("failure") is None:
                    totals["completed"] += 1
                else:
                    sources[attempt["failure"]] += 1
                work["elapsed_us"] += attempt["elapsed_us"]
                work["setup_us"] += attempt["setup_us"]
                for key in ("actor_us", "codec_us", "score_us", "lines", "evaluated", "valued"):
                    work[key] += (attempt.get("work") or {}).get(key, 0)
    check(checksum.hexdigest() == native["games_sha256"], f"game checksum {path}")
    check(np.isfinite(scores).all(), "missing starts")
    check(all(totals[k] == native["results"][key] for k, key in zip(
        SCORE, ("wins", "losses", "draws", "unfinished"), strict=True)), "outcome totals")
    check(native["unfinished"] == errors and native["search"]["fallbacks"] == sources, "error totals")
    check(all(native["search"][k] == totals[k] for k in ("attempts", "completed", "changed"))
          and all(native[k] == totals[k] for k in ("opponent_attempts", "opponent_completed", "nonforced"))
          and all(native["work_completed"].get(k, 0) == v for k, v in work.items()), "search totals")
    if mode == "search":
        check(min(totals["completed"], totals["opponent_completed"], work["evaluated"], work["valued"]) > 0,
              "missing search activity")
    else:
        check(not any(totals[k] for k in ("attempts", "opponent_attempts", "changed", "opponent_changed")),
              "search activity in policy panel")
    elapsed = times[times > 0]
    check(elapsed.size > 0 and native["game_us"]["n"] == elapsed.size and
          math.isclose(native["game_us"]["mean"], elapsed.mean()), "duration mismatch")
    for key, idx in {"play": [0, 3], "draw": [1, 2], "seat_0": [0, 2], "seat_1": [1, 3]}.items():
        check(native["seat_and_starter"][key]["score"] == scores.reshape(-1, 4)[:, idx].mean(),
              f"score by starter or seat {key}")
    report = {
        "counts": dict(totals), "unfinished": dict(errors), "results": native["results"],
        "game_wall_us": native["game_us"], "peak_child_kib": native["peak_kib_max_child"],
        "missing_game_durations": int(n - elapsed.size), "search": native["search"],
        "search_latency_us": native["latency_us"], "first_player_search_work": dict(work),
        "seat_and_starter": native["seat_and_starter"],
        "first_player_fallback_rate": (1 - totals["completed"] / totals["attempts"]
                                       if totals["attempts"] else None),
        "opponent_fallback_rate": (1 - totals["opponent_completed"] / totals["opponent_attempts"]
                                    if totals["opponent_attempts"] else None),
        "rollout_actor_wall_us_per_eval": (work["actor_us"] / work["evaluated"]
                                            if work["evaluated"] else None),
        "games_sha256": checksum.hexdigest(), "protocol_sha256": native["protocol_sha256"],
        "result_sha256": sha(path / "result.json"),
    }
    return scores.reshape(-1, 4), finished.reshape(-1, 4), times.reshape(-1, 4), report


def paired_speed(times):
    """Compare game wall time against common opponent B over fully timed deals."""
    c, a = times["CB"], times["BA"]
    valid = (c > 0).all(axis=1) & (a > 0).all(axis=1)
    c, a = c[valid].sum(axis=1), a[valid].sum(axis=1)
    if not len(c):
        return None
    rng = np.random.default_rng(42)
    draws = []
    for i in range(0, REPS, 64):
        idx = indices(rng, len(c), min(64, REPS - i))
        draws.extend(a[idx].sum(axis=1) / c[idx].sum(axis=1))
    draws.sort()
    point = float(a.sum() / c.sum())
    return dict(deals=len(c), ratio_and_95pct=[point, float(draws[125]), float(draws[4874])],
                point_at_least_95pct=point >= 0.95,
                interpretation="C vs B relative to A vs B, reciprocal mean game duration. Includes both players, "
                               "game length and concurrent scheduling. Not isolated model throughput.")


def panel(path, expected, mode, ref, args, used, models, runtime):
    catalog, files, profile = ref
    end = load(path / "complete.json")
    n = end["deals"] * 4
    check(end["deals"] == expected and end["games"] == n * len(PAIRS), "incomplete panel")
    elapsed = end["elapsed_seconds"]
    check(elapsed > 0 and math.isclose(end["games_per_hour"], end["games"] * 3600 / elapsed),
          "panel time mismatch")
    by_pair, finished, times, pairs, receipts = {}, {}, {}, {}, {}
    identity_keys = ("schedule", "schedule_seed", "catalog", "workers", "binary", "source")
    schedule = None
    for name in PAIRS:
        folder = path / name
        proto = load(folder / "protocol.json")
        native = load(folder / "result.json")
        check(sha(folder / "protocol.json") == native["protocol_sha256"]
              and sha(folder / "schedule.json") == proto["schedule"], f"protocol digest {name}")
        check(proto["round_robin"] and proto["pair"] == name and proto["mode"] == mode
              and proto["selection"] == "sampled" and proto["temperature"] == 0.5
              and proto["workers"] == args.workers and proto["deals"] == end["deals"]
              and proto["pinned_profile"] == profile and proto["catalog"] == files["family-decks.json"]
              and proto["seconds"] == (480 if mode == "search" else 180)
              and proto["both_seats"] == dict(profile["settings"], mode=mode),
              f"wrong match settings {mode} {name}")
        for k in ("source", "binary"):
            check(runtime.setdefault(k, proto[k]) == proto[k], f"{k} changed")
        for k in identity_keys:
            check(receipts.setdefault(k, proto[k]) == proto[k], f"unmatched {k}")
        for label, arm in zip(("player", "opponent"), name, strict=True):
            identity(arm, proto[label], args.round, files, models)
        if schedule is None:
            schedule = load(folder / "schedule.json")
            check(len(schedule) == n, "wrong scheduled game count")
            seeds = catalog.verify(schedule, proto["schedule_seed"])
            check(not seeds.intersection(used), "training or other panel overlaps evaluation")
            used.update(seeds)
        score, ok, duration, report = game_data(folder, n, mode, native)
        by_pair[name], finished[name], times[name] = score.mean(1), ok, duration
        check(native["results"]["games"] == n and native["deals"] == end["deals"]
              and native["elapsed_seconds"] == elapsed, "match receipt mismatch")
        report["native"] = native
        pairs[name] = report
    items = [by_pair[k] for k in PAIRS]
    common = np.logical_and.reduce([finished[k].all(1) for k in PAIRS])
    intervals = bootstrap(items)
    all_complete = bootstrap([x[common] for x in items])
    for i, name in enumerate(PAIRS):
        pair = pairs[name]
        native = pair.pop("native")
        score = by_pair[name]
        closed = finished[name].all(1)
        unresolved = 1 - finished[name].mean(1)
        full, = bootstrap([score[closed]])
        worst, best = bootstrap([score - 0.5 * unresolved, score + 0.5 * unresolved])
        check(intervals[i] == native["score_and_95pct"] == end["scores"][name]
              and native["results"]["score"] == intervals[i][0]
              and native["all_natural_deals"] == int(closed.sum())
              and native["all_natural_block_score_and_95pct"] == full
              and native["unfinished_as_losses_and_95pct"] == worst
              and native["unfinished_as_wins_and_95pct"] == best,
              f"unreconciled deal bootstrap for {mode}/{name}")
        pair.update(score_and_95pct=intervals[i], complete_deals=int(closed.sum()),
                    complete_score_and_95pct=full, all_pairs_complete_score_and_95pct=all_complete[i],
                    unfinished_as_losses_and_95pct=worst, unfinished_as_wins_and_95pct=best,
                    deals_above_even_below=[int(f(score, .5).sum()) for f in (np.greater, np.equal, np.less)])
    rows = [(mode, i, schedule[4*i]["seed"], *[z for name in PAIRS for z in
             [by_pair[name][i], int(finished[name][i].sum()), int(times[name][i].sum())]])
            for i in range(end["deals"])]
    report = dict(deals=end["deals"], games=end["games"], seconds=elapsed,
                  games_per_hour=end["games_per_hour"], all_pairs_complete_deals=int(common.sum()),
                  schedule_seed=receipts["schedule_seed"], schedule_sha256=receipts["schedule"],
                  complete_sha256=sha(path / "complete.json"), pairs=pairs,
                  relative_speed_proxy=paired_speed(times))
    return report, rows


def run(args):
    ref = reference(args.control)
    used, schedules = training_seeds(args.training_schedule, ref[0])
    prior_count = len(used)
    models, runtime, panels, rows = {}, {}, {}, []
    for mode in MODES:
        panels[mode], records = panel(args.match / mode, getattr(args, mode + "_deals"),
                                      mode, ref, args, used, models, runtime)
        rows.extend(records)
    search = panels["search"]["pairs"]
    primary = search["CB"]["score_and_95pct"]
    rule = ("supports sharing" if primary[1] > .5 else
            "supports separate encoders" if primary[2] < .5 else "inconclusive")
    result = dict(arm_order="First named arm scores", round=args.round, workers=args.workers,
                  bootstrap=dict(draws=REPS, seed=42, unit="four-game deal", confidence=0.95,
                                 training_seeds=1, adjusted_for_multiple_comparisons=False),
                  primary=dict(comparison="CB", mode="search", score_and_95pct=primary, decision=rule,
                               c_vs_a_at_least_52pct=search["CA"]["score_and_95pct"][0] >= .52),
                  training_schedules=schedules, excluded_training_deals=prior_count,
                  training_overlap_checked=bool(schedules),
                  models=models, binary=runtime["binary"],
                  sources_sha256=hashlib.sha256(runtime["source"].encode()).hexdigest(),
                  control_release=RELEASE, panels=panels)
    return result, rows


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    vals = np.array([[report["panels"][mode]["pairs"][k]["score_and_95pct"] for k in PAIRS]
                     for mode in MODES])
    fig = plt.figure(figsize=(11, 5.5), facecolor="white")
    ax = fig.add_axes([.30, .22, .44, .58])
    fig.text(.05, .917, "Does the shared encoder play stronger games?", size=19, weight="bold", color="#172b3b")
    fig.text(.05, .854, "Each score is for the first player named. A score of 50% is even.",
             size=11, color="#465c6f")
    bound = min(.5, max(.04, math.ceil((abs(vals - .5).max() + .006) * 50) / 50))
    ax.set_xlim(.5 - bound, .5 + bound)
    ax.set_ylim(-.50, 2.55)
    ax.set_xticks(np.linspace(.5 - bound, .5 + bound, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color="#e1e8ec")
    ax.axvline(.5, color="#668295", ls="--", lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#4b6375", labelsize=10)
    ax.set_yticks([])
    for y, label in enumerate(("B vs A   Separate vs current", "C vs A   Shared vs current",
                                "C vs B   Shared vs separate")):
        ax.text(-.05, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                size=10.5, weight="bold" if y==2 else "normal", color="#172b3b")
    for j, (mode, label, color, marker) in enumerate((
            ("search", "Full search", "#086d67", "o"), ("policy", "Policy only", "#8c4aaf", "D"))):
        offset = .14 if j == 0 else -.14
        panel = report["panels"][mode]
        for i, (p, lo, hi) in enumerate(vals[j]):
            y = 2 - i + offset
            ax.plot([lo, hi], [y, y], color=color, lw=2.5, solid_capstyle="round")
            ax.plot([p], [y], color=color, marker=marker, ms=7 if not j else 6, ls="none")
            ax.text(1.04, y, f"{p:.2%}   [{lo:.2%}, {hi:.2%}]", color=color, size=10.5,
                    transform=ax.get_yaxis_transform(), va="center")
        fig.text(.05 + j * .38, .113, f"{label}   ·   {panel['deals']:,} deals per match",
                 color=color, size=11, weight="bold")
    fig.text(.05, .051, "95% intervals resample whole deals. Draws and unfinished games count as half. One training seed.",
             size=10, color="#465c6f")
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("match", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--control", type=Path, default=DEFAULT_CONTROL)
    ap.add_argument("--round", type=int, default=5)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--policy-deals", type=int, default=2500)
    ap.add_argument("--search-deals", type=int, default=1000)
    ap.add_argument("--training-schedule", type=Path, action="append", default=[])
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    report, rows = run(args)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "deals.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "deal", "seed"] + [
            f"{name}_{key}" for name in PAIRS for key in ("score", "finished", "reported_wall_us")])
        writer.writerows(rows)
    if not args.no_plot:
        plot(report, args.output / "strength.png")
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["primary"]))


if __name__ == "__main__":
    main()
