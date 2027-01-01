"""Reconstruct scores and paired differences independently of the match executable.

An independent unit is a whole deal, across all arms and both seats and starters.
Only reads a panel with the binary's final completion receipt.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

RELEASE = "belief-search-rl-100k-2026-12-18"
CONTROL = Path(__file__).resolve().parents[3] / "replays/numpy/base-models" / RELEASE
PROTOCOL = "a6b980795dafc21985824a65489c99f6af62008aea87bd9df002ad1318d7d257"
SCORE = {"win": 1.0, "loss": 0.0, "draw": 0.5, "unfinished": 0.5}
MASK = 2**64 - 1
REPS = 5000


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stream(root, label):
    """Reconstruct the schedule from the root seed, independent of its JSON."""
    x = (root + 0x9E3779B97F4A7C15 * (label + 1)) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def index(gen, n):
    product = int(gen.bit_generator.random_raw()) * n
    while product & MASK < (1 << 64) % n:
        product = int(gen.bit_generator.random_raw()) * n
    return product >> 64


class Catalog:
    def __init__(self, path):
        self.families = load(path)["families"]
        self.total = sum(f["weight"] for f in self.families)

    def draw(self, seed):
        gen = np.random.default_rng(seed)
        ticket = index(gen, self.total)
        for f in self.families:
            if ticket < f["weight"]:
                variants = f["variants"]
                return f["id"], variants[index(gen, len(variants))]["id"]
            ticket -= f["weight"]
        raise ValueError("deck sample")

    def verify(self, schedule, root, training=False):
        width = 2 if training else 4
        check(len(schedule) and len(schedule) % width == 0, "partial deal")
        seen = set()
        for i in range(0, len(schedule), width):
            block = i // width
            seed = stream(root, block)
            check(seed not in seen, "repeated seed")
            seen.add(seed)
            decks = [self.draw(stream(seed, 0x6465636B + k)) for k in (0, 1)]
            families, variants = map(list, zip(*decks))
            for slot, d in enumerate(schedule[i : i + width]):
                check(
                    d["seed"] == seed and d["index"] == i + slot and d["block_id"] == block,
                    "wrong schedule index or seed",
                )
                check(d["decks"] == families and d["deck_variants"] == variants, "deck mismatch")
                check(
                    d["learner_seat"] == (0 if training else slot % 2)
                    and d["starting_player"] == "P" + str(slot if training else slot // 2),
                    "seat or starter mismatch",
                )
        return seen


def indices(gen, blocks, rows):
    """Match the native RNG's high 64 bits of a 64 by small integer product."""
    raw = gen.bit_generator.random_raw((rows, blocks))
    lower = (raw & 0xFFFFFFFF) * blocks
    high = (raw >> 32) * blocks + (lower >> 32)
    # With <=20000 deals, the probability of even one rejection is tiny.
    # Refuse an inexact bootstrap if one occurs.
    remainder = ((high & 0xFFFFFFFF) << 32) | (lower & 0xFFFFFFFF)
    check(not (remainder < ((1 << 64) % blocks)).any(), "rare rejection in bootstrap")
    return (high >> 32).astype(np.int32)


def bootstrap(vectors):
    """Report paired block intervals for one or more equal-length deal vectors."""
    data = np.array(vectors, dtype=np.float64)
    check(data.ndim == 2 and np.isfinite(data).all(), "invalid deals")
    n = data.shape[1]
    if n == 0:
        return [None] * len(vectors)
    gen = np.random.default_rng(42)
    samples = np.empty((len(vectors), REPS))
    for lo in range(0, REPS, 64):
        hi = min(lo + 64, REPS)
        idx = indices(gen, n, hi - lo)
        for k, col in enumerate(data):
            samples[k, lo:hi] = col[idx].mean(axis=1)
    samples.sort(axis=1)
    return np.column_stack((data.mean(axis=1), samples[:, 125], samples[:, 4874])).tolist()


def panel_data(path, names, expected_seed, used_seeds, weights, verify_mirror=False):
    end = load(path / "complete.json")
    check(
        sha(path / "games.jsonl") == end["games_sha256"]
        and sha(path / "schedule.json") == end["schedule"],
        "sealed panel changed",
    )
    protocol = load(path / "protocol.json")
    cfg = protocol["plan"]
    player = protocol["opponent"]
    mode = cfg["mode"]
    check(mode in ("policy", "search") and len(set(names)) == len(names), "mode or labels")
    check(protocol["selection"] == "sampled" and protocol["temperature"] == 0.5, "selector")
    check(
        player["release"] == RELEASE
        and player["evaluation_protocol_sha256"] == PROTOCOL
        and sha(CONTROL / "evaluation-protocol.json") == PROTOCOL,
        "opponent",
    )
    ref = load(CONTROL / "evaluation-protocol.json")
    check(
        player["player"] == ref["player"]
        and player["values"] == ref["values"]
        and player["settings"] == ref["config"]["player"],
        "Control network or settings",
    )
    check(
        protocol["both_seats"] == (player["settings"] | {"mode": mode})
        and protocol["seconds"] == (480 if mode == "search" else 180),
        "asymmetric budget",
    )
    check(protocol["catalog"] == sha(CONTROL / "family-decks.json"), "deck catalog")
    check(cfg["schedule_seed"] == expected_seed and cfg["workers"] == 48, "seed or workers")
    check(len(names) == end["arms"] == len(cfg["models"]) == len(protocol["models"]), "arm count")
    for name, model in zip(names, protocol["models"]):
        check(model["values"] == player["values"], "value network changed")
        frozen = player["player"]["files"]
        files = model["actor"]["files"]
        check(
            set(files) == set(frozen)
            and all(
                files[k] == v for k, v in frozen.items() if k not in ("tables.json", "weights.f32")
            ),
            "frozen model changed",
        )
        check(files["weights.f32"] == weights[name], "actor checksum for " + name)
    schedule = load(path / "schedule.json")
    proposed = load(path / "scheduled.json")
    n = len(schedule)
    check(len(proposed) == 4 * cfg["max_deals"] and proposed[:n] == schedule, "schedule prefix")
    check(n == 4 * end["deals"] and n * len(names) == end["games"], "game count")
    check(
        end["closed_unix"] >= cfg["last_new_deal_unix"] or len(schedule) == len(proposed),
        "stopped before time and count limits",
    )
    check(protocol["started_unix"] <= cfg["last_new_deal_unix"], "start time")
    seeds = Catalog(CONTROL / "family-decks.json").verify(schedule, expected_seed)
    check(not used_seeds.intersection(seeds), "overlap with training or another panel")
    used_seeds.update(seeds)
    del proposed
    shape = len(names), n
    seen = np.zeros(shape, dtype=bool)
    scores = np.zeros(shape)
    resolved = np.zeros(shape, dtype=bool)
    transcript = np.zeros(shape, dtype=np.uint64)
    draws = np.zeros(shape, dtype=np.uint64)
    totals = [Counter() for _ in names]
    reasons = [Counter() for _ in names]
    mirrored = {}
    if verify_mirror:
        with (CONTROL / "verify/mirror/games.jsonl").open() as src:
            mirrored = {g["index"]: g for g in map(json.loads, src)}
        check(
            n == len(mirrored) == 8 and schedule == load(CONTROL / "verify/mirror/schedule.json"),
            "missing reference game",
        )
    with (path / "games.jsonl").open() as f:
        for arm, game in map(json.loads, f):
            i = game["index"]
            check(
                0 <= i < n and 0 <= arm < len(names) and not seen[arm, i],
                "duplicate or unknown slot",
            )
            seen[arm, i] = True
            outcome = game["outcome"]
            check(
                outcome in SCORE and (outcome == "unfinished") == (game["reason"] is not None),
                "reason or score",
            )
            scores[arm, i] = SCORE[outcome]
            resolved[arm, i] = outcome != "unfinished"
            if game["reason"] is not None:
                reasons[arm][game["reason"]] += 1
            transcript[arm, i] = game["transcript"]
            draws[arm, i] = game["future_draws"] or 0
            if verify_mirror:
                ref = mirrored[i]
                check(
                    all(
                        game[k] == ref[k]
                        for k in (
                            "transcript",
                            "future_draws",
                            "outcome",
                            "actor",
                            "opponent_changes",
                            "reason",
                        )
                    )
                    and game["player"]["changed"] == ref["player"]["changed"],
                    "archived replay mismatch",
                )
            p = game["player"]
            s = totals[arm]
            s[outcome] += 1
            s["nonforced"] += p["nonforced"]
            s["attempts"] += len(p["attempts"])
            s["completed"] += sum(a.get("failure") is None for a in p["attempts"])
            s["overrides"] += p["changed"]
            # A child killed by the watchdog has no partial search counters.
            opp = game.get("opponent_changes")
            check(opp is not None or outcome == "unfinished", "missing opponent statistics")
            s["opponent_overrides"] += opp or 0
            s["opponent_reported"] += int(opp is not None)
            s["duration_us"] += game["us"]
    check(seen.all(), "missing game")
    means = scores.reshape(len(names), -1, 4).mean(axis=2)
    pairs = [(0, k) for k in range(1, len(names))]
    vectors = [*means] + [means[a] - means[b] for a, b in pairs]
    intervals = bootstrap(vectors)
    result = {
        "mode": mode,
        "arms": {},
        "paired": {},
        "deals": end["deals"],
        "games": end["games"],
        "seconds": end["seconds"],
        "schedule_seed": expected_seed,
        "binary": protocol["binary"],
        "game_sha256": end["games_sha256"],
        "schedule_sha256": end["schedule"],
        "deal_count_per_arm": end["deals"],
        "start": protocol["started_unix"],
        "end": end["closed_unix"],
    }
    for k, label in enumerate(names):
        native = load(path / f"arm-{k}.json")
        s = totals[k]
        check(
            native["score_and_95pct"] == intervals[k] == end["scores"][k], "bootstrap disagreement"
        )
        check(
            native["results"]["score"] == intervals[k][0]
            and native["results"]["games"] == n
            and all(
                native["results"][key] == s[out]
                for key, out in zip(("wins", "losses", "draws", "unfinished"), SCORE)
            ),
            "outcome totals",
        )
        check(dict(reasons[k]) == native["unfinished"], "missing unfinished games")
        check(
            s["nonforced"] == native["nonforced"]
            and s["overrides"] == native["search"]["changed"]
            and all(s[key] == native["search"][key] for key in ("attempts", "completed")),
            "search totals",
        )
        active = ("attempts", "completed", "overrides", "opponent_overrides")
        check(all((s[key] > 0) == (mode == "search") for key in active), "search activity")
        for side, ix in (
            ("seat_0", (0, 2)),
            ("seat_1", (1, 3)),
            ("play", (0, 3)),
            ("draw", (1, 2)),
        ):
            observed = scores[k].reshape(-1, 4)[:, ix].mean()
            check(observed == native["seat_and_starter"][side]["score"], "seat results")
        result["arms"][label] = {
            key: native[key]
            for key in (
                "results",
                "score_and_95pct",
                "seat_and_starter",
                "natural_score_and_95pct",
                "unfinished",
                "unfinished_as_losses_and_95pct",
                "unfinished_as_wins_and_95pct",
                "all_natural_deals",
                "all_natural_block_score_and_95pct",
                "game_us",
                "changes_by_kind",
                "open_attacks",
                "search",
                "fraction_changed",
            )
        }
        result["arms"][label]["totals"] = dict(s)
    for j, (a, b) in enumerate(pairs):
        both = resolved[a] & resolved[b]
        delta = scores[a] - scores[b]
        paired = delta.reshape(-1, 4).mean(axis=1)
        complete = both.reshape(-1, 4).all(axis=1)
        margin = 0.5 * (np.count_nonzero(~resolved[a]) + np.count_nonzero(~resolved[b])) / n
        changed = (transcript[a] != transcript[b]) & both
        key = names[a] + " minus " + names[b]
        result["paired"][key] = {
            "score_difference_and_95pct": intervals[len(names) + j],
            "complete_deals": int(complete.sum()),
            "complete_deals_difference_and_95pct": bootstrap([paired[complete]])[0],
            "unfinished_extreme_point_estimates": [
                float(delta.mean() - margin),
                float(delta.mean() + margin),
            ],
            "both_finished": int(both.sum()),
            "transcript_diff_both_finished": int(changed.sum()),
            "draw_stream_diff_both_finished": int(((draws[a] != draws[b]) & both).sum()),
            "outcomes_diff_both_finished": int(((delta != 0) & both).sum()),
            "better_equal_worse_games": [
                int((delta > 0).sum()),
                int((delta == 0).sum()),
                int((delta < 0).sum()),
            ],
            "better_equal_worse_deals": [
                int((paired > 0).sum()),
                int((paired == 0).sum()),
                int((paired < 0).sum()),
            ],
        }
    return result


def analyze(study, modes):
    from audit_training import audit

    cfg = load(study / "protocol.json")
    experiment = cfg["experiment"]
    train = study.parent / experiment["training"]
    training, used = audit(train)
    check(
        cfg["training"] == load(train / "protocol.json")
        and cfg["selected"] == load(train / "finished.json"),
        "checkpoint changes",
    )
    results = {"training": training, "panels": {}, "deadline_unix": cfg["deadline_unix"]}
    control_hash = sha(CONTROL / "assets/weights.f32")
    mirror = CONTROL / "verify/mirror"
    check(cfg["control_mirror_sha256"] == sha(mirror / "games.jsonl"), "archived mirror")
    refseed = load(mirror / "protocol.json")["config"]["schedule_seed"]
    panel_data(
        study / "mirror",
        ("left", "right"),
        refseed,
        used,
        {"left": control_hash, "right": control_hash},
        True,
    )
    rnd = cfg["selected"]["round"]
    weights = {}
    for key, proof in cfg["checkpoints"].items():
        src = train / ("C-125" if key == "C_initial" else f"{key}-{rnd}/model")
        check(
            sha(src / "receipt.json") == proof["receipt"]
            and sha(src / "ppo.bin") == proof["ppo"]
            and sha(src / "assets/weights.f32") == proof["weights"],
            "selected actor",
        )
        weights[key] = proof["weights"]
    if "policy" in modes:
        off = load(study / "C_off.json")
        check(off["rl"]["from"] == weights["C"], "ablation source")
        raw = (train / f"C-{rnd}/model/assets/weights.f32").read_bytes()
        prefix = 4 * 1_711_906
        weights["C_off"] = hashlib.sha256(raw[:prefix] + raw[prefix + 512 :]).hexdigest()
        check(weights["C_off"] == off["files"]["weights.f32"], "ablation parameters")
    for mode in modes:
        p = experiment[mode]
        folder = study / mode
        local = load(folder / "protocol.json")
        check(
            local["binary"] == cfg["binary"]
            and local["source"] == (study / "paired.sha256").read_text(),
            "player or sources",
        )
        check(
            local["plan"] == load(study / (mode + ".json"))
            and local["plan"]["mode"] == mode
            and local["plan"]["max_deals"] == p["max_deals"]
            and local["plan"]["last_new_deal_unix"]
            == cfg["deadline_unix"] - p["stop_admitting_seconds_before_deadline"],
            "admission rule",
        )
        expected = cfg["training"]["plan"][
            "evaluation_seed" if mode == "search" else "actor_only_seed"
        ]
        check(
            p["seed"] == expected
            and p["models"]
            == (["C", "A"] if mode == "search" else ["C", "A", "C_off", "C_initial"]),
            "panel selection",
        )
        results["panels"][mode] = panel_data(folder, p["models"], expected, used, weights)
        check(results["panels"][mode]["end"] <= cfg["deadline_unix"], "time limit")
        if "policy" in modes:
            check(
                sha(folder / "complete.json") == load(study / "finished.json")[mode]
                and (study / "exit").read_text().strip() == "0",
                "experiment incomplete",
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", type=Path, help="The match folder under raw, beside the training folder"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    data = analyze(args.study, ("search",) if args.search_only else ("search", "policy"))
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    for mode, result in data["panels"].items():
        print(mode, result["games"], "games", result["deals"], "deals")
        for label, arm in result["arms"].items():
            print(label, arm["results"], arm["score_and_95pct"])
        for key, delta in result["paired"].items():
            print(
                key,
                delta["score_difference_and_95pct"],
                delta["complete_deals_difference_and_95pct"],
            )
