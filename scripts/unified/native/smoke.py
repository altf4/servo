"""Exercise the actual CLI on disposable, untrained CPU fixtures only."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assets import Assets, blank_value, load, sha, write
import pack

stage, binary, control, output, *reference = sys.argv[1:]
tmp = Path(os.environ["TMPDIR"])
assert tmp.resolve() == Path.cwd() and tmp.name.startswith("servo-unified-smoke.")
rng = np.random.default_rng(7642)
base = Assets(control)


def random(shape):
    return rng.normal(0, .033, shape).astype("<f4")


def models():
    tensors = {k: random(shape) if k.startswith(("actor.", "identity."))
               else np.full(shape, float(k == "scale"), "<f4")
               for k, (_, shape) in base.tables.items() if k != "traits"}
    tensors["identity.identity.0"][0] = 0
    tensors["identity.node.0"][48:] = 0
    if stage != "warmup":
        # Exercise the same distributions and zero biases as the scratch actor.
        for k, x in tensors.items():
            if k == "identity.identity.0":
                x[1:] = rng.normal(0., .02, x[1:].shape)
            elif k.startswith(("actor.", "identity.")):
                if k.endswith(".1") or k == "identity.output_layer.0":
                    x.fill(0)
                elif k.endswith("_embedding.0"):
                    x[:] = rng.uniform(-.05, .05, x.shape)
                elif k == "actor.score.0":
                    x[:] = rng.normal(0., .01, x.shape)
                else:
                    limit = math.sqrt(6 / sum(x.shape))
                    x[:] = rng.uniform(-limit, limit, x.shape)
        tensors["identity.node.0"][48:] = 0
    base.export("A", tensors, blank_value("shared"), "A", 0, [[0., 0.]] * 6)
    if stage == "warmup":
        return
    def dense(n):
        return dict(kernel=random((n, 32)).tolist(), bias=random(32).tolist())
    def actor(k):
        return dict(kernel=tensors[f"actor.{k}_projection.0"].tolist(),
                    bias=tensors[f"actor.{k}_projection.1"].tolist())
    core = dict(node=actor("node"), message=actor("message"), global_layer=actor("global"),
                relation=tensors["actor.relation_embedding.0"][0].tolist())
    graph = dict(version=1, reader_players=[dense(27), dense(27)], reader_object=dense(78),
                 zone=random((3, 32)).tolist(), value_player=dense(72), value_object=dense(40),
                 value_scorer=dense(160), out=random(32).tolist())
    for arm in "BC":
        core_for_arm = core if arm == "B" else None
        config = dict(graph, arm=arm, reader_core=core_for_arm, value_core=core_for_arm)
        base.export(arm, tensors, blank_value("shared"), arm, 0, [[0., 0.]] * 6, config)


def run(*args):
    return subprocess.check_call([binary, "rl", *map(str, args)])


def read_ppo(path, g):
    b = gzip.decompress(path.read_bytes())
    assert b[:8] == b"BSPPO002" and struct.unpack_from("<iI", b, 8) == (g["reward"], g["decisions"])
    pos = 16
    decisions = {}
    for i in range(g["decisions"]):
        seat, flags, rev, value, length = struct.unpack_from("<IIQfI", b, pos)
        assert seat in (0, 1) and -1 <= value <= 1 and rev not in decisions
        decisions[rev] = (seat, value)
        pos += 24
        audit = json.loads(b[pos:pos+length])
        assert bool(flags & 1) == (audit["proposal"] != audit["selected"])
        pos += length
        n, = struct.unpack_from("<I", b, pos)
        pos += 4
        assert n > 0
        for _ in range(n):
            choice, size = struct.unpack_from("<II", b, pos)
            pos += 8
            prob = struct.unpack_from(f"<{size}d", b, pos)
            assert 0 <= choice < size and prob[choice] > 0 and abs(sum(prob) - 1) < 1e-9
            pos += size * 8
            for _ in range(19):
                count, = struct.unpack_from("<I", b, pos)
                pos += 4 + count * 4
    assert pos == len(b)
    return decisions


def views(b, g, decisions):
    pos = 0
    keys = set()
    for i in range(g["visible_rows"] + g["leaf_rows"]):
        seat, full, rev = struct.unpack_from("<IIQ", b, pos)
        assert seat in (0, 1) and full == int(i >= g["visible_rows"])
        assert (seat, full, rev) not in keys
        keys.add((seat, full, rev))
        if not full and decisions is not None:
            assert decisions[rev][0] == seat
        pos += 16
        vals = struct.unpack_from("<288f", b, pos)
        assert all(map(math.isfinite, vals))
        if full:
            assert not any(vals[136:144] + vals[280:288])
        pos += 288 * 4
        n = sum(struct.unpack_from("<6H", b, pos))
        pos += 12
        assert all(0 < k < 18268 for k in struct.unpack_from(f"<{n}H", b, pos))
        pos += 2 * n
    assert pos == len(b) and max(g["visible_rows"], g["leaf_rows"]) <= 72


def batch(mode, arm, folder, workers):
    domain = 763621 if stage == "warmup" else 26261299
    run("unified-batch", control, arm, folder, mode, workers, 20, 1, domain)
    path = Path(folder)
    warm = mode == "warmup"
    meta, schedule, summary, data = [load(path / (key + ".json"))
                                     for key in ("protocol", "schedule", "summary", "batch")]
    assert meta["binary"] == sha(binary) and meta["schedule"] == sha(path / "schedule.json")
    assert summary["starts_sha256"] == sha(path / "starts.jsonl")
    starts = list(map(json.loads, (path / "starts.jsonl").read_text().splitlines()))
    assert [g for g in starts if g["accepted"]] == data["games"]
    assert len({g["index"] for g in starts}) == len(starts) == summary["starts"]
    assert not warm or len(starts) == len(schedule) == 20
    assert warm or summary["split_counts"] == [2] * 10
    assert (summary["attempts"] == 0) == warm
    assert min(summary["belief_rows"]) > 0
    for g in data["games"]:
        d = schedule[g["index"]]
        assert d["seed"] == g["seed"] and g["block"] == d["block_id"] and g["split"] == g["block"] % 10
        assert len(g["history"]) == 2 and all(x["broken"] != "history_gap" for x in g["history"])
        file = Path(g["path"]).with_suffix
        for ext, digest in g["sha256"].items():
            assert sha(file("." + ext)) == digest and file("." + ext).stat().st_size == g["sizes"][ext]
        samples = load(file(".belief"))["samples"]
        indices = [i for i, rev in enumerate(g["belief_revisions"]) if rev is not None]
        assert len(samples) == len(indices)
        for i, sample in zip(indices, samples):
            n = len(sample["events"])
            assert n > 0 and n % 37 == 0 and n // 37 <= g["history"][i // 5]["events"]
            assert len(sample["hand"]) == sample["events"][-32]
        assert file(".ppo").exists() != warm
        decisions = None if warm else read_ppo(file(".ppo"), g)
        views(file(".views").read_bytes(), g, decisions)
    report = pack.pack(path)
    assert report == pack.validate(path)
    assert report["rows"] == summary["visible_rows"] + summary["leaf_rows"]
    return summary, [(g["index"], g.get("transcript"), g.get("probe"), g.get("sha256"))
                     for g in starts]


def panel(mode, n=2):
    run("unified-round-robin", control, "A", "B", "C", mode, mode, 2, n, 763625 + (mode == "search"))
    scores = {}
    for arm in ("CB", "CA", "BA"):
        root = Path(mode) / arm
        schedule = load(root / "schedule.json")
        rows = sorted(map(json.loads, (root / "games.jsonl").read_text().splitlines()), key=lambda g: g["index"])
        report = load(root / "result.json")
        assert len(rows) == len(schedule) == n * 4
        assert [r["index"] for r in rows] == list(range(n * 4))
        assert report["games_sha256"] == sha(root / "games.jsonl")
        assert bool(report["opponent_completed"]) == bool(report["search"]["completed"]) == (mode == "search")
        assert all(len({(x["learner_seat"], x["starting_player"]) for x in schedule[i:i+4]}) == 4
                   for i in range(0, len(schedule), 4))
        traces = [(g["index"], g["outcome"], g["reason"], g["transcript"], g["future_draws"]) for g in rows]
        scores[arm] = dict(report["results"], traces=hashlib.sha256(json.dumps(traces).encode()).hexdigest())
    return scores


models()
summary, first = batch("warmup", "A", "one", 2)
result = dict(stage=stage, binary=sha(binary), synthetic=True, warmup=summary)
if stage == "warmup":
    again, second = batch("warmup", "A", "two", 1)
    assert first == second
    result["worker_invariance"] = True
elif stage == "profile":
    result["search"] = panel("search")
    previous = load(reference[0])
    assert previous["stage"] == "player" and previous["search"] == result["search"]
    assert previous["binary"] != result["binary"]
    result["reference"] = previous["binary"]
    report = Path(output) / "synthetic-timing.json"
    subprocess.check_call([sys.executable, "-B", str(Path(__file__).with_name("timing.py")),
                           "search", report, "--control", control, "--round", "0", "--workers", "2",
                           "--deals", "2", "--training-schedule", "one"])
    result["timing"] = sha(report)
else:
    fixture = dict(values=rng.normal(0., .4, (4,384)).tolist(),
                   reader=[dict(events=[[0] * 37], board=[[4, 2, 1, 1, 2]], size=60, exposed=[4])])
    write("fixture.json", fixture)
    b, c = [json.loads(subprocess.check_output([binary, "unified-probe", arm, "fixture.json"])) for arm in "BC"]
    assert b == c and any(abs(y) > 1e-7 for y in b["visible"])
    result["identical_initial_probes"] = True
    result["policy"] = panel("policy")
    result["ppo"], _ = batch("ppo", "C", "ppo", 2)
    result["search"] = panel("search")
    subprocess.check_call([sys.executable, "-B", str(Path(__file__).resolve().parents[1] / "analyze.py"),
                           ".", "analysis", "--control", control, "--round", "0", "--workers", "2",
                           "--search-deals", "2", "--policy-deals", "2", "--training-schedule", "one",
                           "--training-schedule", "ppo", "--no-plot"])
    result["analysis"] = "verified"
write(Path(output) / "proof.json", result)
print("All native checks passed.")
