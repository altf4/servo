"""Paired evaluation on the untouched human imitation test fold.

Call human_analysis.py ROOT REPORT.json with ROOT/{A,B,C}/evaluation/test.npz
and ROOT/{A,B,C}/evaluation/reader/{groups,report}.json. Only aggregates and
hashes are exported. Both observers and every game in one connected match form
one bootstrap unit, preserving their original loss weights.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from assets import check, load, sha, write
from score_aux import ARMS, COLUMNS, DRAWS, PAIRS, bootstrap, likelihood_scores, native_scores


def read_arm(folder):
    file = folder/"test.npz"
    with np.load(file, allow_pickle=False) as data:
        groups = data["groups"]
        x = np.asarray(data["by_group"], dtype=np.float64)
    check(groups.ndim == 1 and len(groups) and np.issubdtype(groups.dtype, np.integer)
          and (groups >= 0).all() and (groups[1:] > groups[:-1]).all(), "invalid connected groups")
    check(x.shape == (len(groups), 17) and np.isfinite(x).all(), "invalid grouped human totals")
    n, weight, loss, top1, value_n, brier, base, nll, prefixes = x[:, :9].T
    for count in (n, value_n, prefixes):
        check((count >= 0).all() and np.array_equal(count, count.astype(np.int64)) and count.sum() > 0,
              "missing human test counts")
    check(weight.sum() > 0 and (weight >= 0).all() and (weight <= n+1e-5).all()
          and (top1 >= 0).all() and (top1 <= weight+1e-5).all(), "invalid response weights")
    scores = {
        "policy.cross_entropy": (loss, weight),
        "policy.top1": (top1, weight),
        "value.brier": (brier, value_n),
        "value.base_brier": (base, value_n),
        "value.minus_base_brier": (brier-base, value_n),
        "value.cross_entropy": (nll, value_n),
    }
    support = likelihood_scores(x[:, 9:], prefixes, scores)
    support.update(decisions=int(n.sum()), decision_weight=float(weight.sum()),
                   value_positions=int(value_n.sum()))
    directory = folder/"reader"
    panel = np.asarray(load(directory/"groups.json"))
    check(panel.ndim == 1 and np.issubdtype(panel.dtype, np.integer) and
          len(np.unique(panel)) == len(panel) and np.isin(panel, groups[prefixes > 0]).all(),
          "invalid test reader panel")
    inputs = {"test.npz":sha(file), "reader/report.json":sha(directory/"report.json"),
              "reader/groups.json":sha(directory/"groups.json")}
    data = load(directory/"report.json")
    check(data["prefixes"] == len(panel), "expected one sampled history per reader match")
    paths = directory/"paths.json"
    if paths.exists():
        inputs["reader/paths.json"] = sha(paths)
        check(data["schedule_sha256"] == inputs["reader/paths.json"], "changed reader paths")
        # Prefix filenames are stable even when per-arm scratch locations differ.
        names = [Path(name).stem for name in load(paths)]
        check([int(name.split("-")[0]) for name in names] == panel.tolist(), "wrong native file order")
    else:
        names = None
    turns, samples = native_scores(data, len(panel))
    native = {key:data[key] for key in ("games", "samples", "draws", "excluded", "reader", "uniform",
                                        "faces", "manifest_sha256", "schedule_sha256")}
    faces = native["faces"]
    if faces["slots"]:
        faces["minus_uniform_brier"] = faces["reader_brier"] - faces["uniform_brier"]
    arm = dict(support=support, inputs=inputs, native_all_supported=native)
    return groups, panel, names, scores, turns, samples, arm


def summarize(root, repeats=DRAWS):
    """Estimate C minus B, C minus A and B minus A on identical held-out labels."""
    metrics, turns, native, arms = {}, {}, {}, {}
    for a in ARMS:
        groups, panel, names, metrics[a], turns[a], native[a], arms[a] = read_arm(
            Path(root)/a/"evaluation")
        if a == "A":
            ids, sampled, filenames = groups, panel, names
        else:
            check(np.array_equal(ids, groups) and np.array_equal(sampled, panel) and names == filenames,
                  "arms used different groups or panels")
            check(arms[a]["support"] == arms["A"]["support"], "different human sample totals")
            check(np.allclose(metrics[a]["value.base_brier"][0], metrics["A"]["value.base_brier"][0],
                              rtol=1e-9, atol=1e-9), "different value baseline")
    ok = np.logical_and.reduce([v >= 0 for v in turns.values()])
    check(ok.any() and all(np.array_equal(t[ok], turns["A"][ok]) for t in turns.values()),
          "no common reader support or unmatched reader histories")
    where = np.searchsorted(ids, sampled)

    def aligned(values):
        result = np.zeros(len(ids), np.float64)
        result[where] = values
        return result

    supported = aligned(ok)
    for a in ARMS:
        for k, name in enumerate(COLUMNS):
            r = aligned(native[a][:, 0, k]*ok)
            u = aligned(native[a][:, 1, k]*ok)
            metrics[a]["reader."+name] = r, supported
            metrics[a]["uniform."+name] = u, supported
            if k < 2:
                metrics[a]["minus_uniform."+name] = r-u, supported
        metrics[a]["reader.coverage"] = aligned(turns[a] >= 0), aligned(np.ones(len(panel)))

    # Some ledgers have a zero row for a match without any eligible labels.
    # Such groups are outside the evaluation population.
    active = np.logical_or.reduce([den > 0 for _, den in metrics["A"].values()])
    for a in ARMS:
        metrics[a] = {key:(num[active], den[active]) for key, (num, den) in metrics[a].items()}
    result = bootstrap(metrics, np.arange(int(active.sum())), repeats)
    for row in result.values():
        for metric in row.values():
            metric["groups"] = metric.pop("deals")
    for a in ARMS:
        arms[a]["metrics"] = result[a]
    return dict(
        population="human imitation test", groups=int(active.sum()),
        excluded_empty_groups=int((~active).sum()), reader_panel_groups=len(sampled),
        common_reader_groups=int(ok.sum()), arms=arms,
        differences={pair:result[pair] for pair in PAIRS},
        primary=dict(metric="policy.cross_entropy", contrast="CB", units="nats",
                     lower_is_better=True, **result["CB"]["policy.cross_entropy"]),
        bootstrap=dict(seed=42, draws=repeats, confidence=.95, intervals="paired percentile",
                       unit="connected match group", training_seeds=1,
                       adjusted_for_multiple_comparisons=False),
        notes=[
            "Contrasts subtract the second arm from the first. Negative losses favor the first arm.",
            "Policy CE and top-1 use response weights. Each bootstrap draw recomputes the weighted means.",
            "The value baseline uses a constant forecast estimated from training labels only.",
            "Head metrics use all eligible prefixes. Conditional hand NLL uses the supplied deck.",
            "Reader and uniform scores use common supported sampled matches. Coverage uses the entire panel.",
            "Only aggregate face-down scores are available, so these have no group intervals.",
            "Intervals describe held-out match variation for one training seed. Metrics beyond the primary contrast are exploratory.",
            "Missing intervals indicate fewer than two contributing groups. Zero-denominator resamples are excluded.",
        ])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, summarize(args.root))
