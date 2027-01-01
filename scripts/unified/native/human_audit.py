"""Reconcile sealed human value rows with their original response and split keys."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while b := stream.read(2 ** 20):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def audit(root):
    idx = read(root / "index.json")
    check(idx["mode"] == "all" and idx["captures"] == 150047 and idx["max_priorities"] == 16 and
          idx["full_hand_rows"] == 0 and idx["batches"] == [f"batch-{k:02d}" for k in range(1,148)],
          "incomplete index")
    labels = root.parent / "labels"
    source = idx["sources"]
    check(sha(labels / "manifest.json") == source["labels"], "wrong outcome manifest")
    check(sha(root / f"human-{source['extractor']}.py") == source["extractor"], "wrong projection source")
    manifest = read(labels / "manifest.json")
    splits, offsets, groups = [
        np.load(labels / (k+".npy"), allow_pickle=False) for k in ("split","offsets","group")]
    for k in ("split","offsets","group"):
        check(sha(labels / (k+".npy")) == manifest["files"][k], f"changed {k}")
    check(np.array_equal(splits, splits[groups]) and source["split"] == manifest["files"]["split"],
          "split disagreement")
    captures, rows, games, total_n = 0, 0, 0, 0
    coverage = Counter()
    summary = {k:Counter() for k in (0,8,9)}
    group_sets = {k:set() for k in summary}
    max_cards = 0
    for i, name in enumerate(idx["batches"]):
        batch = root / name
        seal = batch / "packed.json"
        check(sha(seal) == idx["digests"][name], f"unsealed batch {name}")
        item = read(seal)
        meta = labels / f"chunk-{i:05d}.json"
        chunk = read(meta)
        end = min(captures+1024,150047)
        check(item["sources"] == dict(source,label_sha=sha(meta)) and chunk["manifest"] == source["labels"]
              and sha(meta.with_suffix(".npz")) == chunk["sha256"] and
              captures == item["start"] == chunk["start"] and end == item["end"] == chunk["end"],
              f"misaligned source {name}")
        arrays = {}
        for key in ("info","x","counts","ids"):
            file = batch/"packed"/(key+".npy")
            check(sha(file) == item["digests"][key], f"altered {key} in {name}")
            arrays[key] = np.load(file, allow_pickle=False)
        x, info, counts, ids = (arrays[k] for k in ("x","info","counts","ids"))
        n = len(info)
        check(n == item["rows"] and x.shape == (n,2,144) and info.shape == (n,6)
              and counts.shape == (n,6) and ids.shape == (int(counts.sum()),)
              and (x.dtype,info.dtype,counts.dtype,ids.dtype) == (np.float32,np.int64,np.uint16,np.uint16),
              f"bad layout {name}")
        cap, reply, seat, full, fold, reward = info.T
        check(cap.min() >= captures and cap.max() < end and reply.min() >= 0 and
              (reply < offsets[cap+1]-offsets[cap]).all(), f"invalid capture/reply {name}")
        pos = offsets[cap] + reply - offsets[captures]
        check(len(np.unique(pos)) == n and np.array_equal(splits[cap],fold), f"duplicate key or split {name}")
        with np.load(meta.with_suffix(".npz"),allow_pickle=False) as z:
            check(np.array_equal(z["score"][pos],reward) and np.array_equal(z["seat"][pos],seat+1)
                  and np.isin(reward,(-1,0,1)).all() and np.isin(seat,(0,1)).all()
                  and (z["game"][pos] > 0).all(), f"bad labels {name}")
        check(not full.any() and not counts[:,5].any() and not x[:,1,112:136].any()
              and np.array_equal(x[:,1,136], x[:,1,1] > 0) and not x[:,0,136].any()
              and not x[:,:,137:].any(), f"masked hand or prompt {name}")
        check(np.isfinite(x).all() and x.min() >= -100 and x.max() <= 250
              and np.all(x[:,:,32] == [1,0]) and (x[:,:,31].sum(1) == 1).all()
              and (x[:,:,43:57].sum(2) == 1).all() and 0 < ids.min() <= ids.max() < 18264,
              f"feature domain {name}")
        train = x[fold == 0].astype(np.float64)
        check(2*len(train) == item["n"] and np.array_equal(item["ss"],np.square(train).sum((0,1))),
              f"training scale {name}")
        for code,stats in summary.items():
            mask = fold == code
            score = reward[mask]
            stats.update(rows=len(score), wins=int((score==1).sum()), losses=int((score==-1).sum()),
                         draws=int((score==0).sum()), captures=len(np.unique(cap[mask])),
                         games=item["coverage"][f"games_split_{code}"])
            group_sets[code].update(groups[cap[mask]].tolist())
        captures,rows,games = end,rows+n,games+item["games"]
        total_n += item["n"]
        max_cards = max(max_cards,int(counts.sum(1).max()))
        coverage.update(item["coverage"])
    check(captures == idx["captures"] and rows == idx["rows"] and games == idx["games"]
          and coverage == Counter(idx["coverage"]), "inconsistent totals")
    check(not any(a & b for i,a in group_sets.items() for j,b in group_sets.items() if i < j),
          "cross-fold match")
    return dict(index_sha256=sha(root/"index.json"), batches=len(idx["batches"]),
                sources=source, captures=captures, games=games, rows=rows, training_seats=total_n,
                max_cards=max_cards, verified=True, coverage=dict(coverage),
                splits={k:dict(stats,groups=len(group_sets[k])) for k,stats in summary.items()})


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True,allow_nan=False,indent=2))
