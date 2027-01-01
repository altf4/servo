"""Compare A, B and C on the *same* split-9 warmup histories.

Run score_aux.py STUDY_ROOT OUT.json after main.holdout writes each arm's
evaluation/common directory. Never pool arm-specific PPO holdouts. Resample
whole deal seeds, including any surviving single games. Ratios are recomputed
after each draw so games with many positions keep their original weights.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from assets import check, load, sha, write


ARMS = "ABC"
PAIRS = ("CB", "CA", "BA")
DRAWS = 5000
COLUMNS = ["hand_overlap", "hand_copy_brier", "deck_overlap", "deck_copy_brier"]
LIMITS = {"visible.brier": .005, "complete.brier": .005, "reader.hand_copy_brier": .010,
          "reader.deck_copy_brier": .010, "conditional.hand_nll": .020}


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8")).hexdigest()


def value_scores(rows, games, metrics, baseline):
    check(rows.ndim == 2 and rows.shape[1] == 4 and np.isfinite(rows).all(), "invalid value rows")
    game, view, target, logit = rows.T
    check(np.isin(view, [0, 1]).all() and np.isin(target, [0, .5, 1]).all()
          and (game == game.astype(int)).all() and ((game >= 0) & (game < games)).all(),
          "invalid value labels")
    reports = {}
    for i, name in enumerate(("visible", "complete")):
        use = view == i
        index = game[use].astype(int)
        y, z = target[use], logit[use]
        check(len(y) > 0, "empty value view")
        p = 1 / (1 + np.exp(np.clip(-z, -100, 100)))
        n = np.bincount(index, minlength=games)
        base = baseline[i]
        brier, reference = (p-y)**2, (base-y)**2
        for key, v in dict(prediction=p, target=y, brier=brier, base_brier=reference,
                           minus_base_brier=brier-reference, cross_entropy=np.logaddexp(0., z)-z*y,
                           bias=p-y).items():
            metrics[name+"."+key] = np.bincount(index, v, minlength=games), n
        # Store signed errors per bin so ECE is recomputed after resampling.
        bins = np.minimum((p * 10).astype(int), 9)
        err = np.bincount(10*index+bins, p-y, minlength=10*games).reshape(games, 10)
        metrics[name+".ece"] = err, n
        calibration = []
        for j in range(10):
            k = bins == j
            calibration.append(dict(n=int(k.sum()), prediction=float(p[k].mean()) if k.any() else None,
                                    target=float(y[k].mean()) if k.any() else None))
        reports[name] = dict(positions=int(n.sum()), games=int(np.count_nonzero(n)),
                             baseline=base, calibration=calibration)
    return reports


def likelihood_scores(sums, positions, metrics):
    check(sums.shape == (len(positions), 8) and np.isfinite(sums).all(), "invalid likelihood rows")
    hands, families = sums[:, 6:8].T
    for vec in (positions, hands, families):
        check(((vec == vec.astype(int)) & (vec >= 0) & (vec <= positions)).all(),
              "invalid likelihood counts")
    check(positions.sum() > 0, "no public prefixes")
    for i, name in enumerate(("copy_ce", "count_brier", "family_ce", "slot_ce")):
        metrics["head."+name] = sums[:, i], families if i == 2 else positions
    metrics["conditional.hand_nll"] = sums[:, 4], hands
    metrics["conditional.uniform_nll"] = sums[:, 5], hands
    metrics["conditional.minus_uniform_nll"] = sums[:, 4]-sums[:, 5], hands
    return dict(positions=int(positions.sum()), hands=int(hands.sum()), families=int(families.sum()))


def native_scores(data, games):
    check(data["games"] == games and data["columns"] == COLUMNS and data["draws"] == 64,
          "wrong native evaluation protocol")
    check(len(data["rows"]) == data["samples"] == games-sum(data["excluded"].values())
          and data["samples"] > 0, "native sample count")
    turns = np.full(games, -1, dtype=int)
    raw = np.zeros((games, 2, 4))
    for row in data["rows"]:
        j = row["game"]
        check(0 <= j < games and turns[j] < 0 and row["turn"] >= 0, "invalid native game index")
        turns[j] = row["turn"]
        raw[j] = row["reader"], row["uniform"]
    check(np.isfinite(raw).all() and np.array_equal(raw[:, 0, 2:], raw[:, 1, 2:]),
          "native draws did not match sampled decks")
    for i, key in enumerate(("reader", "uniform")):
        check(np.allclose(raw[turns >= 0, i].mean(0), [data[key][k] for k in COLUMNS],
                          rtol=1e-10, atol=1e-12), "native summary mismatch")
    return turns, raw


def read_arm(path, baseline, common):
    ids = load(path/"game_ids.json")
    check(ids and all(isinstance(i, str) and i for i in ids), "missing deal ids")
    games = len(ids)
    paths = path/"reader/paths.json"
    schedule = load(paths)
    check(len(set(schedule)) == len(schedule) == games, "invalid native schedule")
    data = load(path/"reader/report.json")
    check(sha(paths) == data["schedule_sha256"], "changed native schedule")
    metrics = {}
    with np.load(path/"values.npz", allow_pickle=False) as file:
        rows = np.asarray(file["rows"], dtype=float)
    values = value_scores(rows, games, metrics, baseline)
    with np.load(path/"likelihood.npz", allow_pickle=False) as file:
        sums = np.asarray(file["by_game"], dtype=float)
        positions = file["positions"]
    check(positions.shape == (games,), "invalid prefix totals")
    likelihood = likelihood_scores(sums, positions, metrics)
    check(likelihood["positions"] == data["prefixes"], "native prefix count mismatch")
    for key, item in dict(ids=ids, schedule=schedule, targets=fingerprint(rows[:, :3]),
                          likelihood=fingerprint(np.c_[positions, sums[:, 6:8]])).items():
        check(common.setdefault(key, item) == item, f"mismatched {key} across arms")
    native = {k:data[k] for k in ("samples", "games", "prefixes", "excluded", "draws", "reader",
                                   "uniform", "faces", "manifest_sha256", "schedule_sha256")}
    native["coverage"] = data["samples"]/games
    face = native["faces"]
    face["minus_uniform_brier"] = (face["reader_brier"]-face["uniform_brier"] if face["slots"] else None)
    files = ["game_ids.json", "values.npz", "likelihood.npz", "reader/paths.json", "reader/report.json"]
    report = dict(values=values, likelihood=likelihood, native_all_supported=native,
                  inputs={key:sha(path/key) for key in files})
    return metrics, report, native_scores(data, games)


def interval(point, draws, deals):
    good = draws[np.isfinite(draws)]
    ci = None
    if deals > 1 and len(good):
        lo, hi = np.quantile(good, [.025, .975])
        ci = [float(lo), float(hi)]
    return dict(estimate=float(point) if np.isfinite(point) else None,
                ci95=ci, valid_draws=len(good), deals=deals)


def bootstrap(metrics, blocks, repeats):
    """Pairwise contrasts of ratios with identical, clustered resamples.

    Each metric has one additive numerator per game and one denominator.
    ECE uses ten additive bin residuals before taking absolute values.
    """
    n = int(blocks.max())+1
    matrix, columns = [], {}
    for arm in ARMS:
        for key, (num, den) in metrics[arm].items():
            start = len(matrix)
            matrix.append(den)
            matrix.extend(num.reshape(len(blocks), -1).T)
            columns[arm, key] = slice(start, len(matrix))
    totals = np.zeros((n, len(matrix)))
    np.add.at(totals, blocks, np.column_stack(matrix))
    sums = np.empty((repeats+1, len(matrix)))
    sums[0] = totals.sum(0)
    rng = np.random.default_rng(42)
    for start in range(1, repeats+1, 256):
        size = min(256, repeats+1-start)
        idx = rng.integers(n, size=(size, n)) + n*np.arange(size)[:, None]
        mult = np.bincount(idx.ravel(), minlength=size*n).reshape(size, n)
        sums[start:start+size] = mult @ totals

    results = {name:{} for name in (*ARMS, *PAIRS)}
    for key in metrics["A"]:
        means = {}
        for arm in ARMS:
            span = columns[arm, key]
            den, numerators = sums[:, span.start], sums[:, span.start+1:span.stop]
            num = np.abs(numerators).sum(1) if key.endswith(".ece") else numerators[:, 0]
            means[arm] = np.divide(num, den, where=den>0, out=np.full(len(num), np.nan))
            support = totals[:, span.start]
            if arm == "A":
                first = support
            else:
                check(np.array_equal(first, support), "changed metric denominators")
        for pair in PAIRS:
            means[pair] = means[pair[0]] - means[pair[1]]
        for name, scores in means.items():
            results[name][key] = interval(scores[0], scores[1:], int(np.count_nonzero(first)))
    return results


def summarize(root, baseline=(.5, .5), repeats=DRAWS):
    check(all(0 <= x <= 1 for x in baseline) and repeats > 0, "invalid baseline or bootstrap count")
    common, metrics, arms, native = {}, {}, {}, {}
    for arm in ARMS:
        metrics[arm], arms[arm], native[arm] = read_arm(
            Path(root)/arm/"evaluation/common", baseline, common)
    ids = common["ids"]
    _, blocks = np.unique(ids, return_inverse=True)
    blocks = blocks.ravel()
    turns = np.stack([native[a][0] for a in ARMS])
    ok = (turns >= 0).all(axis=0)
    check(ok.any() and (turns[:, ok] == turns[0, ok]).all(), "no common reader samples or mismatched turns")
    for arm, (turn, raw) in native.items():
        # Native means above use all samples. Only common supported games enter
        # paired contrasts. The two allocation methods sample identical decks.
        for i, key in enumerate(COLUMNS):
            metrics[arm]["reader."+key] = raw[:, 0, i]*ok, ok
            metrics[arm]["uniform."+key] = raw[:, 1, i]*ok, ok
            if i < 2:
                metrics[arm]["minus_uniform."+key] = (raw[:, 0, i]-raw[:, 1, i])*ok, ok
        metrics[arm]["reader.coverage"] = (turn >= 0), np.ones(len(ids))
    result = bootstrap(metrics, blocks, repeats)
    for arm in ARMS:
        arms[arm]["metrics"] = result[arm]
    flags = {}
    for pair in ("CA", "BA"):
        flags[pair] = {}
        for key, limit in LIMITS.items():
            value = result[pair][key]["estimate"]
            flags[pair][key] = dict(limit=limit, above_limit=value > limit if value is not None else None)
    return dict(games=len(ids), deals=int(blocks.max())+1, games_per_deal=dict(Counter(Counter(ids).values())),
                common_reader_games=int(ok.sum()), arms=arms,
                differences={k:result[k] for k in PAIRS}, flags=flags,
                bootstrap=dict(seed=42, draws=repeats, unit="deal seed", confidence=.95, training_seeds=1,
                               intervals="paired percentile", adjusted_for_multiple_comparisons=False),
                notes=[
                    "Each contrast subtracts the second arm from the first. Losses are lower-is-better.",
                    "Values use temperature-scaled logits. Calibration uses ten equal-width bins.",
                    "Conditional hand NLL is in nats given the supplied deck. Slot CE includes face-down slots.",
                    "Reader and uniform metrics use common supported games. Coverage uses all games.",
                    "Face-down Brier is aggregate-only. Per-deal intervals are unavailable for that subset.",
                    "An interval is omitted for a metric supported by fewer than two distinct deals.",
                ])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visible-base", type=float, default=.5, help="constant visible-view forecast")
    parser.add_argument("--complete-base", type=float, default=.5, help="constant complete-view forecast")
    args = parser.parse_args()
    write(args.output, summarize(args.root, (args.visible_base, args.complete_base)))
