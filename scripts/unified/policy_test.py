"""Local checks against an archived packed shard and recorded Rust policy draws.

Run under a private TMPDIR. Only the JSON evidence is retained. Legacy traces
receive artificial known baselines for the GAE check and never enter training.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np
import torch

import policy

WORKSPACE = Path(__file__).resolve().parents[3]
BASE = WORKSPACE / "replays/numpy/base-models/belief-search-unified-2026-12-25/assets"
PACK = WORKSPACE / "replays/numpy/etb-removal-v1/packed/training-00003"
TAPES = WORKSPACE / "outputs/servo-c-gameplay-20261224/raw/pilot-2/calibration/records"


def signed_fixture(path, target):
    data = path.read_bytes()
    while data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    assert data[:8] == b"BSPPO001"
    reward, decisions = struct.unpack_from("<iI", data, 8)
    out = bytearray(b"BSPPO002" + data[8:16])
    rows = []
    pos = 16
    for i in range(decisions):
        seat, flags, revision, length = struct.unpack_from("<IIQI", data, pos)
        baseline = ((i % 13) - 6) / 8.
        rows.append((seat, baseline))
        out.extend(data[pos:pos+16])
        out.extend(struct.pack("<f", baseline))
        start = pos + 16
        pos += 20 + length
        factors, = struct.unpack_from("<I", data, pos)
        pos += 4
        for k in range(factors):
            choice, size = struct.unpack_from("<II", data, pos)
            pos += 8 + 8 * size
            for j in range(19):
                n, = struct.unpack_from("<I", data, pos)
                pos += 4 + n * 4
        out.extend(data[start:pos])
    assert pos == len(data)
    target.write_bytes(gzip.compress(bytes(out), compresslevel=1))
    old = [float(reward), float(-reward)]
    carry = [0., 0.]
    adv = []
    for seat, v in reversed(rows):
        carry[seat] = old[seat] - v + 0.95 * carry[seat]
        old[seat] = v
        adv.append(carry[seat])
    return adv[::-1]


def human(tables):
    arrays = {file.stem: np.load(file, allow_pickle=False) for file in PACK.glob("*.npy")}
    n = len(arrays["sample_weight"])
    p = {}
    policy.init_policy(p, tables, "cpu")
    assert torch.count_nonzero(p[policy.IDENTITY][0]) == 0 and p[policy.IDENTITY].shape == (18268, 16)
    assert torch.count_nonzero(p["identity.node.0"][48:]) == 0
    with policy._shard(arrays) as s:
        b = policy.Batch(s, np.random.default_rng(42).permutation(n), "cpu")
        init = policy.verify_human(p, b)
        loss, stats = policy.bc_loss(p, b)
        original = policy.bc_metrics(stats)
        ref = []
        cursor = 0
        scores = policy.logits(p, b).detach().numpy().astype(np.float64)
        for j in b.ids.astype(int):
            lo, hi = arrays["action_splits"][j:j+2]
            mask = arrays["positive"][lo:hi]
            v = np.exp(scores[cursor:cursor+hi-lo])
            cursor += hi-lo
            ref.append(-np.log(v[mask].sum() / v.sum()))
        expected = np.average(ref, weights=arrays["sample_weight"][b.ids])
        assert cursor == len(scores) and abs(loss.item() - expected) < 1e-6
        opt = torch.optim.Adam(list(p.values()), lr=3e-4)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            policy.bc_loss(p, b)[0].backward()
            torch.nn.utils.clip_grad_norm_(list(p.values()), 1., error_if_nonfinite=True)
            opt.step()
        assert policy.bc_loss(p, b)[0] < loss
        assert torch.count_nonzero(p[policy.IDENTITY][0]) == 0
        assert torch.count_nonzero(p[policy.IDENTITY].grad) > 0
        assert torch.count_nonzero(p["identity.node.0"][48:]) == 0
        return dict(source=str(PACK.relative_to(WORKSPACE)), initial=init, metrics=original,
                    reference_ce=expected, after_two_updates=policy.verify_human(p, b))


def replay(tables, scratch):
    files, adv = [], []
    for i in (0, 1, 2, 110):  # tape 110 includes a ten-factor strategic choice
        files.append(scratch / f"{i}.ppo.gz")
        adv.extend(signed_fixture(TAPES / files[-1].name, files[-1]))
    expected = (np.array(adv) - np.mean(adv)) / np.std(adv)
    # Existing weights are used only for the recording parity test.
    v = np.fromfile(BASE / "weights.f32", "<f4", count=1711906)
    p = {}
    for k in policy.POLICY_KEYS:
        off, shape = tables[k]
        x = torch.from_numpy(v[off:off+int(np.prod(shape))].reshape(shape))
        if k == policy.IDENTITY:
            x = torch.cat((x, torch.zeros(4, 16)))
        p[k] = torch.nn.Parameter(x)
    with policy.PPO(files) as data:
        report = dict(stats=data.stats, replay=data.verify(p), before=data.check(p))
        assert report["before"]["accepted"]
        batches = list(data.batches(1, "cpu"))
        actual = np.empty(len(expected))
        assert data.stats["factors"] > data.n
        for b in batches:
            actual[b.ids] = b.advantage.cpu().numpy()
            chosen = np.zeros(b.n, dtype=np.float64)
            np.add.at(chosen, b.factor_decision.numpy(), b.old_log.numpy()[b.selected.numpy()])
            assert np.allclose(chosen, b.chosen(b.old_log).numpy(), atol=1e-6)
        error = abs(actual - expected).max()
        assert error < 1e-5
        report["gae_max_abs_error"] = error
        loss, stats = data.loss(p, max(batches, key=lambda b: b.factors - b.n))
        loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in p.values())
        assert torch.count_nonzero(p["identity.node.0"].grad[48:]) == 0
        assert torch.count_nonzero(p[policy.IDENTITY].grad[18264:]) == 0
        report["ppo_batch"] = policy.ppo_metrics(stats)
        with torch.no_grad():
            p["actor.score.0"].neg_()
            p["identity.output_layer.0"].neg_()
        report["forced_drift"] = data.check(p)
        assert not report["forced_drift"]["accepted"]
        try:
            data.verify(p)
        except ValueError as e:
            assert "differs from native replay" in str(e)
            report["rejected_changed_actor"] = True
        else:
            raise AssertionError("wrong actor accepted")
        return report


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    tables = json.loads((BASE / "tables.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="policy-fixture.", dir=os.environ["TMPDIR"]) as tmp:
        result = dict(torch=torch.__version__, bc=human(tables), ppo=replay(tables, Path(tmp)))
    assert not Path(tmp).exists()
    result["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__), Path(policy.__file__), Path(os.environ["LIBPOLICY"]))}
    result["cleanup"] = True
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(output)
    Path(sys.argv[1]).write_text(output)


if __name__ == "__main__":
    main()
