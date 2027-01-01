"""CPU smoke checks for fresh belief initialization and graph isolation."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from belief import Dataset, Reader, HistoryInputs
from calibrate import probe_row
from policy import init_policy
from trunk import init_graph


def check(release):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    reader = Reader(release, "cpu")
    scratch = Path(os.environ["TMPDIR"])
    game = scratch / "sample.belief"
    # A real training-catalogue list with artificial public observations.
    main = list(next(iter(reader.families)))
    event = [0] * 37
    event[0], event[5], event[7], event[27] = 2, 3, len(main) - 5, main[0]
    a = dict(events=event, board=[[main[0], 12, 0, 1, 4], [main[1], 3, 1, 2, 1]],
             shown=main[:1], known_hand=main[1:2], known_library=[[0, main[5]]],
             faces=[[2,0,None,False]], hidden=main[4:5], main=main, hand=main[1:4])
    b = dict(a, events=event * 4, board=[])
    alt = sorted([main[1], main[6], main[7]])
    c = dict(a, hand=alt)
    game.write_text(json.dumps(dict(samples=[a,b,c],excluded={"none":1})))
    cache = scratch / "cache"
    ds = Dataset([game], cache=cache)
    recovered = Dataset([game], cache=cache)
    assert recovered.raw_sha256 == ds.raw_sha256 and recovered.excluded == {"none":1}
    assert sorted(np.concatenate(list(ds.batches(2,42)))) == [0,1,2]
    recovered.close()
    trained = {}
    for arm in "ABC":
        p = {}
        init_policy(p, reader.tables, "cpu")
        init_graph(p, arm, "cpu")
        reader.init(p, arm)
        assert ("belief.3" in p) == (arm == "A")
        rows = ds.batch(range(3))
        loss, stats = reader.loss(p, arm, rows, train=False)
        assert all(v.isfinite().all() and not v.requires_grad for v in stats.values())
        probes = [probe_row(row) for row in reader.last_batch]
        assert probes[0] == probes[2] == dict(events=[event], board=a["board"],
                                              size=len(main), exposed=main[:1])
        assert probes[1]["events"] == [event] * 4 and probes[1]["board"] == []
        assert not reader.last_z.requires_grad
        torch.testing.assert_close(reader.last_z[0], reader.last_z[2], rtol=0, atol=1e-5)
        trained[arm] = (loss.detach().clone(), reader.last_z.clone())
        loss.backward()
        assert p["identity.identity.0"].grad.abs().sum() > 0
        assert p["identity.identity.0"].grad[0].abs().sum() == 0
        assert all(v.grad is not None and torch.isfinite(v.grad).all()
                   for k,v in p.items() if k.startswith("belief."))
        for task in ("actor", "reader.trunk", "value.trunk"):
            key = task + ".node_projection.0"
            if key not in p:
                continue
            active = (arm=="C" and task=="actor") or (arm=="B" and task=="reader.trunk")
            assert (p[key].grad is not None) == active, (arm,key)
            if active:
                assert p[key].grad.abs().sum() > 0
        exported=reader.export(p, arm)
        assert set(exported)=={k for k,(off,_) in reader.tables.items() if off>=1711906}
        assert not np.any(exported["cards"][0])
        assert np.any(exported["node.0"]) == (arm=="A")
        assert reader.evaluate(p, arm, ds, 2)["positions"]==3
        assert reader.evaluate(p, arm, ds, 1, limit=1)["positions"]==1
        p2 = {k: v.detach().clone().requires_grad_(True) for k,v in p.items()}
        torch.manual_seed(42)
        loss2, _ = reader.loss(p2, arm, rows, train=True, seed=42)
        assert np.isfinite(float(loss2.detach()))
        loss2.backward()
        # The worker sees each row exactly once, preserves the shuffle for a
        # noncontiguous update schedule, and leaves the dropout RNG alone.
        steps=[0, 3]
        cpu=HistoryInputs(reader,arm,ds,2,steps,43,817)
        state=torch.random.get_rng_state()
        batches=list(cpu.loader())
        assert torch.equal(state,torch.random.get_rng_state())
        for b,step,idx in zip(batches,steps,ds.batches(2,817),strict=True):
            ref=reader.prepare(ds.batch(idx),shuffle_seed=4300000+step)
            torch.testing.assert_close(b,ref,rtol=0,atol=0)
            torch.manual_seed(7)
            expected=reader.loss(p,arm,ds.batch(idx),seed=4300000+step)[0]
            torch.manual_seed(7)
            actual=reader.prepared_loss(p,arm,b)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        print(arm, float(loss.detach()), float(loss2.detach()))
    torch.testing.assert_close(trained["B"],trained["C"],atol=0,rtol=0)
    ds.close()
    print("All belief checks passed.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
