"""Write a complete standalone native player, preserving only fixed feature metadata."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil

import numpy as np

RELEASE = "belief-search-unified-2026-12-25"
BASE_SHA = "320fab65726e94082aa0325061d492a4bbcfd23699b405ecc263614c96c34dc6"
DATA_SHA = "2a77781cbb5b683adc25ee409e5bae6c57f6ec704efde12c02e20ae30a24c0e5"
PREFIX = 1711906


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(f):
    with Path(f).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load(f):
    return json.loads(Path(f).read_bytes())


def write(f, data):
    path = Path(f)
    tmp = path.with_suffix(path.suffix + ".new")
    with tmp.open("w") as fp:
        json.dump(data, fp, separators=(",", ":"), allow_nan=False)
        fp.write("\n")
    tmp.replace(path)


class Assets:
    def __init__(self, release):
        self.base = Path(release)
        check(sha(self.base/"base-model.json") == BASE_SHA, "pin release schema")
        manifest = load(self.base/"base-model.json")
        for name in ("encoder.json", "semantics.json", "tables.json", "bank.json", "weights.f32"):
            check(sha(self.base/"assets"/name) == manifest["files"]["assets/"+name], name)
        self.tables = load(self.base/"assets/tables.json")
        self.static = load(self.base/"assets/bank.json")
        self.static.pop("corrections")  # remove learned calibration even in warmup
        # The last table is 253 static card traits per name. Never read pretrained parameters.
        off, shape = self.tables["traits"]
        check(shape == [5088, 253], "unexpected static features")
        self.traits = np.fromfile(self.base/"assets/weights.f32", "<f4", math.prod(shape), offset=4*off).reshape(shape)

    def export(self, out, weights, sampled, arm, rnd, corrections, graph=None):
        path = Path(out)
        dest = path/"assets"
        dest.mkdir(parents=True)
        for name in ["encoder.json", "semantics.json", "tables.json"]:
            shutil.copyfile(self.base/"assets"/name, dest/name)
        write(dest/"bank.json", dict(self.static, corrections=corrections))
        tensors = dict(weights)
        tensors["traits"] = self.traits
        check(tensors.keys() == self.tables.keys(), str(tensors.keys() ^ self.tables.keys()))
        with (dest/"weights.f32").open("xb") as fp:
            for name, (at, shape) in sorted(self.tables.items(), key=lambda kv:kv[1][0]):
                x = np.asarray(tensors[name], dtype="<f4", order="C")
                check(fp.tell() == 4*at and list(x.shape) == shape and np.isfinite(x).all(),
                      f"tensor {name}: {x.shape} expected {shape}")
                fp.write(x.tobytes())
        if graph is not None:
            write(dest/"graph.json", graph)
        files = {f.name:sha(f) for f in sorted(dest.iterdir())}
        write(dest/"manifest.json", dict(files=files, version=1, shared_leaf=True,
              rl=dict(branch=arm, round=rnd, initialization="scratch", parent=None, version=1)))
        values = path/"outcome-v1"
        values.mkdir()
        # Legacy diagnostic modes aren't part of this protocol. They have no trained weights.
        write(values/"visible.json", blank_value("visible"))
        write(values/"board.json", blank_value("board"))
        write(values/"sampled.json", sampled)
        receipt = dict(arm=arm, round=rnd, files=files, value=sha(values/"sampled.json"),
                       manifest=sha(dest/"manifest.json"), schema=BASE_SHA)
        write(path/"receipt.json",receipt)
        return receipt

    def generator(self, folder, out):
        source = Path(folder)
        proof = load(source/"finished.json")
        check((source/"exit").read_text().strip()=="0" and proof["epoch"]==2 and
              proof["dataset_sha256"]==DATA_SHA and proof["training_only"] and
              proof["initialization"]=="fresh_random" and
              sha(source/"actor.f32")==proof["actor_sha256"] and
              sha(source/"tables.json")==proof["tables_sha256"], "unverified generator")
        actor = np.fromfile(source/"actor.f32","<f4")
        lookup = load(source/"tables.json")
        return self.export_generator(out, actor, lookup)

    def export_generator(self, out, actor, lookup):
        """Assemble the policy-only native package from a flat v6 actor."""
        check(actor.shape == (PREFIX,), "unexpected generator")
        weights = {}
        for k, (at, shape) in self.tables.items():
            if at < PREFIX:
                check(lookup[k]==[at,shape], "different actor layout")
                weights[k] = actor[at:at+math.prod(shape)].reshape(shape)
            elif k != "traits":
                # Unused reader placeholders. The collector only tracks events.
                weights[k] = np.full(shape, float(k=="scale"), "<f4")
        return self.export(out,weights,blank_value("shared"),"generator",0,[[0.,0.]]*6)


def blank_value(kind):
    n = {"board":7,"visible":184,"shared":192}[kind]
    return dict(kind=kind, version=2 if n==192 else 1, scale=[1.]*max(n,184), temperature=1.,
                params=dict(weights=[[0.]*32]*(2*n),bias=[0.]*32,out=[0.]*32,intercept=0.))
