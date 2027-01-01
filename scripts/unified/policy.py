"""A trainable v6 policy for fresh imitation and conditional-proposal PPO.

This module consumes labels only in the loss. All three arms use the same
forward pass. Training checkpoints are ordinary dictionaries of tensors.
libpolicy.so supplies batch packing, the signed GAE calculation and the
collector's exact Rust actor. No engine or existing checkpoint is loaded.
"""
from __future__ import annotations

import ctypes as ct
import functools
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

DATASET_SHA = "2a77781cbb5b683adc25ee409e5bae6c57f6ec704efde12c02e20ae30a24c0e5"
READY_SHA = "aa6f59b73f05984093dbcc5ecd4c81d1470971d418affce2526b85f8377e6f70"
FINGERPRINT = "e045ce35ae41651784e1b104fdcdafd42b880d94a6d204e9a804f5a3edf464de"
IDENTITY = "identity.identity.0"
POLICY_KEYS = (
    "actor.node_embedding.0", "actor.local_embedding.0", "actor.context_embedding.0",
    "actor.relation_embedding.0", "actor.node_projection.0", "actor.node_projection.1",
    "actor.message_projection.0", "actor.message_projection.1", "actor.global_projection.0",
    "actor.global_projection.1", "actor.hidden.0", "actor.hidden.1", "actor.score.0",
    "actor.score.1", IDENTITY, "identity.node.0", "identity.node.1", "identity.hidden.0",
    "identity.hidden.1", "identity.output_layer.0", "identity.output_layer.1",
)


def init_policy(p, tables, device, seed=42):
    """Use v6 initialization distributions. Keep descriptor rows and pad zero."""
    if set(p).intersection(POLICY_KEYS):
        raise ValueError("policy already initialized")
    for key in POLICY_KEYS:
        shape = tuple(tables[key][1])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:8], "little"))
        x = torch.empty((18268, 16) if key == IDENTITY else shape, dtype=torch.float32)
        if key == IDENTITY:
            if shape != (18264, 16):
                raise ValueError("wrong v6 card vocabulary")
            x.normal_(0., 0.02, generator=gen)
            x[0].zero_()
        elif key.endswith(".1") or key == "identity.output_layer.0":
            x.zero_()
        elif key.endswith("_embedding.0"):
            x.uniform_(-0.05, 0.05, generator=gen)
        elif key == "actor.score.0":
            x.normal_(0., 0.01, generator=gen)
        else:
            torch.nn.init.xavier_uniform_(x, generator=gen)
            if key == "identity.node.0":
                x[48:].zero_()
        p[key] = torch.nn.Parameter(x.to(device))


def _sum(n, idx, x):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, idx, x)


def _cat(*xs):
    return torch.cat(xs, dim=1)


def _affine(p, k, x):
    return torch.addmm(p[k + ".1"], x, p[k + ".0"])


def logits(p, b):
    """One disjoint union of policy graphs. Scores are unscaled and unpadded."""
    node = b.bag(p["actor.node_embedding.0"], 0)
    initial = _affine(p, "actor.node_projection", node).relu()
    msg = _cat(initial.index_select(0, b.edge_a), initial.index_select(0, b.edge_b),
               p["actor.relation_embedding.0"].index_select(0, b.relation))
    h = initial + _sum(b.nodes, b.edge_a, _affine(p, "actor.message_projection", msg).relu())
    context = b.bag(p["actor.context_embedding.0"], 2)
    g = _affine(p, "actor.global_projection", _cat(context, *b.pool(h, b.pool_node))).relu()
    ids = p[IDENTITY][:18264].index_select(0, b.card) * (b.card != 0)[:, None]
    descriptor = _cat(h.index_select(0, b.base), ids)
    emb = torch.addmm(p["identity.node.1"], descriptor, p["identity.node.0"][:48]).relu()
    emb = emb * b.present[:, None]
    global_ids = _cat(g, *b.pool(emb, b.pool_id), emb.index_select(0, b.context))
    local = b.bag(p["actor.local_embedding.0"], 1)
    refs = _sum(b.moves, b.ref_move, h.index_select(0, b.ref_node) * b.refs[:, None])
    roles = h.index_select(0, b.role).view(b.moves, 3, 32)
    ag = g.index_select(0, b.move_factor)
    x = _cat(local, ag, roles.flatten(1), (ag[:, None] * roles).flatten(1), refs)
    y = _cat(global_ids.index_select(0, b.move_factor),
             emb.index_select(0, b.slot).view(b.moves, 48), local)
    z = _affine(p, "actor.score", _affine(p, "actor.hidden", x).relu())
    r = _affine(p, "identity.output_layer", _affine(p, "identity.hidden", y).relu())
    return (z + r).flatten()


def bc_loss(p, batch):
    """Weighted negative log mass of ALL correct next selections per response."""
    b = batch
    x = logits(p, b)
    padded = b.pad(x)
    mask = b.pad(b.prior, fill=0).bool()
    losses = torch.logsumexp(padded, 1) - torch.logsumexp(padded.masked_fill(~mask, -torch.inf), 1)
    loss_sum = torch.dot(losses, b.weight)
    weight = b.weight.sum()
    with torch.no_grad():
        hit = mask.gather(1, padded.argmax(1, keepdim=True)).view(-1)
        stats = torch.stack((weight.new_full((), b.n), weight, loss_sum.detach(),
                             (b.weight * hit).sum())).double()
    return loss_sum / weight, stats


def _metrics(stats):
    values = stats.detach().cpu().tolist() if torch.is_tensor(stats) else list(stats)
    if not all(math.isfinite(float(v)) for v in values) or values[0] <= 0:
        raise ValueError(f"invalid aggregate metrics {values}")
    return values


def bc_metrics(stats):
    n, weight, ce, hits = _metrics(stats)
    return dict(samples=int(n), weight=float(weight), cross_entropy=float(ce / weight),
                top1_accuracy=float(hits / weight))


def ppo_metrics(stats):
    n, actor, entropy, clip, loss = _metrics(stats)
    return dict(samples=int(n), actor_loss=actor / n, entropy=entropy / n,
                clip_fraction=clip / n, loss=loss / n)


@functools.lru_cache(maxsize=1)
def _lib():
    lib = ct.CDLL(str(Path(os.getenv("LIBPOLICY", Path(__file__).with_name("libpolicy.so"))).resolve()))
    ptr, size, string = ct.c_void_p, ct.c_size_t, ct.c_char_p
    for k, args in {
            "v6_human": (ptr, ptr, ptr), "v6_ppo": (string, ptr, ptr),
            "v6_pack": (ptr, ptr, size, ptr),
            "v6_scores": (ptr, ptr, size, string, ptr, size, ct.c_bool, ptr, size),
            "v6_close": (ptr,)}.items():
        fn = getattr(lib, k)
        fn.argtypes = args
        fn.restype = None if k == "v6_close" else string
    return lib


def _check(error):
    if error:
        raise ValueError(error.decode(errors="replace"))


def _array(ptr, length, dtype):
    return np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(dtype)), shape=(length,))


class _Session:
    def __init__(self):
        self._lib = _lib()
        self.ptr = ct.c_void_p()

    def close(self):
        if getattr(self, "ptr", None):
            self._lib.v6_close(self.ptr)
            self.ptr = None

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# Must match the Rust Packed index and real array layout in policy_batch.rs.
_INDICES = ("n_col n_row n_map l_col l_row l_map c_col c_row c_map edge_a edge_b relation "
            "pool_node pool_id pool_factor card base context role slot ref_move ref_node "
            "move_factor factor_decision selected padded").split()
_REAL = "n_w l_w c_w refs inv present prior old_log advantage weight".split()


class Batch:
    def __init__(self, session, ids, device):
        self._s = session
        if not session.ptr:
            raise ValueError("closed policy session")
        self.ids = np.array(ids, dtype=np.uint64, copy=True, order="C").reshape(-1)
        self.n = len(self.ids)
        buf = (ct.c_void_p * 3)()
        _check(session._lib.v6_pack(session.ptr, self.ids.ctypes.data, self.n, buf))
        meta = _array(buf[0], 7 + len(_INDICES) + len(_REAL), ct.c_int64).tolist()
        self.nodes, self.moves, self.factors, self.width = meta[:4]
        self.unique = meta[4:7]
        for fields, ptr, lens, ctype, dtype in (
                (_INDICES, buf[1], meta[7:7+len(_INDICES)], ct.c_int32, torch.int64),
                (_REAL, buf[2], meta[7+len(_INDICES):], ct.c_float, torch.float32)):
            # Rust reuses this allocation when the next batch is requested.
            arr = _array(ptr, sum(lens), ctype).copy()
            t = torch.from_numpy(arr).to(device=device, dtype=dtype, non_blocking=True)
            self.__dict__.update(zip(fields, t.split(lens), strict=True))

    def bag(self, table, j):
        col, dest, weight, remap = (
            (self.n_col, self.n_row, self.n_w, self.n_map),
            (self.l_col, self.l_row, self.l_w, self.l_map),
            (self.c_col, self.c_row, self.c_w, self.c_map))[j]
        unique = _sum(self.unique[j], dest, table.index_select(0, col) * weight[:, None])
        return unique.index_select(0, remap)

    def pool(self, x, rows):
        summed = _sum(self.factors, self.pool_factor, x.index_select(0, rows))
        return summed * self.inv[:, None], summed * 0.125

    def pad(self, scores, fill=-torch.inf):
        return scores.new_full((self.factors * self.width,), fill).index_copy_(
            0, self.padded, scores).view(self.factors, self.width)

    def logp(self, scores):
        # Both real sampling and the PPO replay use temperature 0.5.
        return self.pad(scores * 2.).log_softmax(1).flatten().index_select(0, self.padded)

    def chosen(self, logp):
        return _sum(self.n, self.factor_decision, logp.index_select(0, self.selected))

    def reduce(self, values):
        return _sum(self.n, self.factor_decision, _sum(self.factors, self.move_factor, values))


class _Snapshot:
    """An owned contiguous CPU copy for the native collector's scalar path."""
    def __init__(self, p):
        layout, rows, off = {}, [], 0
        for key in POLICY_KEYS:
            x = p[key].detach()
            if key == IDENTITY:
                x = x[:18264]
            if x.dtype != torch.float32:
                raise TypeError(f"{key} must be float32")
            layout[key] = (off, list(x.shape))
            rows.append(x.reshape(-1))
            off += x.numel()
        self.layout = json.dumps(layout).encode()
        self.flat = torch.cat(rows).cpu().numpy()

    def score(self, b, verify=False):
        s = b._s
        if not s.ptr:
            raise ValueError("closed native policy replay")
        out = np.empty(b.moves, dtype=np.float32)
        _check(s._lib.v6_scores(s.ptr, b.ids.ctypes.data, b.n, self.layout, self.flat.ctypes.data,
                                self.flat.size, verify, out.ctypes.data, b.moves))
        return torch.from_numpy(out).to(device=b.card.device)


@torch.no_grad()
def verify_human(p, batch):
    b = batch
    if b.weight.numel() != b.n:
        raise ValueError("expected a human batch")
    a, ref = logits(p, b), _Snapshot(p).score(b)
    err = (a - ref).abs().max().item()
    prob = (b.logp(a).exp() - b.logp(ref).exp()).abs().max().item()
    if not (err <= 0.0002 and prob <= 0.00005):
        raise ValueError(f"native actor parity failure {err=} {prob=}")
    return dict(samples=b.n, options=b.moves, max_abs_logits=err, max_abs_probability=prob)


_HUMAN = ("node_splits action_splits edge_splits ref_splits identity_splits board roles edges "
          "refs ref_values identity_ids identity_base_nodes identity_roles identity_context "
          "positive sample_weight").split()
_HUMAN += [f"{name}_{col}" for name in ("nodes", "local", "context")
           for col in ("row_ids", "splits", "indices", "values")]


def _shard(arrays):
    """The bridge copies each validated shard into its own interned graph store."""
    source = []
    for key in _HUMAN:
        a = arrays[key]
        if key.endswith("_values") or key == "sample_weight":
            if a.dtype != np.float32:
                raise ValueError(f"{key} is not float32")
        elif a.dtype != np.int32 and not (key in ("board", "positive") and a.dtype == bool):
            raise ValueError(f"unexpected dtype {key} {a.dtype}")
        source.append(np.ascontiguousarray(a.view(np.int32) if a.dtype == np.float32 else a,
                                           dtype=np.int32))
    sizes = np.array([a.size for a in source], dtype=np.uintp)
    ptrs = np.array([a.ctypes.data for a in source], dtype=np.uintp)
    s = _Session()
    _check(s._lib.v6_human(ptrs.ctypes.data, sizes.ctypes.data, ct.byref(s.ptr)))
    return s


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Human:
    """Fixed, disjoint human folds. Verify the manifest and every consumed shard."""
    def __init__(self, dataset_path):
        path = Path(dataset_path).resolve()
        self.base = path.parent
        ready = path.with_name("training-readiness.json")
        if _sha(path) != DATASET_SHA or _sha(ready) != READY_SHA:
            raise ValueError("expected refreshed 150k v6 dataset and its training receipt")
        manifest = json.loads(path.read_bytes())
        receipt = json.loads(ready.read_bytes())
        if (not receipt["success"] or receipt["dataset_sha256"] != DATASET_SHA or
                manifest["encoder"]["fingerprint"] != FINGERPRINT or
                receipt["encoder_fingerprint"] != FINGERPRINT):
            raise ValueError("inconsistent v6 fingerprint")
        self.parts = {s: [] for s in ("training", "validation")}
        matches = {s: set() for s in self.parts}
        for shard in manifest["shards"]:
            k = shard["partition"]
            self.parts[k].append(shard)
            matches[k].update(shard["match_ids"])
        if (matches["training"] & matches["validation"] or len(matches["training"]) != 118754 or
                len(matches["validation"]) != 29984 or self.samples("training") != 9533366 or
                self.samples("validation") != 2415904):
            raise ValueError("unexpected training or validation partition")
        self.verified = {}

    def _load(self, shard):
        directory = (self.base / shard["path"]).resolve()
        if not directory.is_relative_to(self.base):
            raise ValueError("invalid shard path")
        for name, meta in shard["files"].items():
            path = directory / name
            if Path(name).name != name or path.is_symlink():
                raise ValueError("invalid shard array")
            st = path.stat()
            state = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)
            if self.verified.get(path) != state:
                if _sha(path) != meta["sha256"]:
                    raise ValueError(f"bad shard sha256 {path}")
                self.verified[path] = state
        if any(key + ".npy" not in shard["files"] for key in _HUMAN):
            raise ValueError("missing v6 arrays")
        arrays = {k: np.load(directory / (k + ".npy"), allow_pickle=False, mmap_mode="r")
                  for k in _HUMAN}
        if len(arrays["sample_weight"]) != shard["samples"]:
            raise ValueError("bad shard cardinality")
        return _shard(arrays)

    def samples(self, partition, max_shards=None):
        return sum(s["samples"] for s in self.parts[partition][:max_shards])

    def steps(self, partition, batch_size=256, max_shards=None):
        return sum(math.ceil(s["samples"] / batch_size) for s in self.parts[partition][:max_shards])

    def batches(self, partition, epoch, device, batch_size=256, max_shards=None):
        # An independent reproducible schedule for any epoch, including a restart.
        rng = np.random.default_rng([42, epoch]) if partition == "training" else None
        shards = self.parts[partition][:max_shards]
        for j in rng.permutation(len(shards)) if rng else range(len(shards)):
            s = shards[j]
            src = self._load(s)
            ids = rng.permutation(s["samples"]) if rng else np.arange(s["samples"])
            for k in range(0, len(ids), batch_size):
                yield Batch(src, ids[k:k+batch_size], device)


class PPO(_Session):
    """A single, explicitly training-only list of complete BSPPO002 files."""
    def __init__(self, paths):
        super().__init__()
        paths = [str(Path(p).resolve(strict=True)) for p in paths]
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("empty or duplicate game paths")
        stats = np.zeros(8, dtype=np.float64)
        _check(self._lib.v6_ppo(json.dumps(paths).encode(), stats.ctypes.data, ct.byref(self.ptr)))
        self.n = int(stats[1])
        self.stats = dict(games=int(stats[0]), decisions=self.n, factors=int(stats[2]),
                          options=int(stats[3]), mean_advantage=float(stats[4]),
                          sd_advantage=float(stats[5]), batch_bytes=int(stats[6]), overrides=int(stats[7]))
        self.verified = False

    def batches(self, epoch, device, batch_size=512):
        order = (np.arange(self.n) if epoch is None else
                 np.random.default_rng([42, epoch, 0x50504f]).permutation(self.n))
        for start in range(0, self.n, batch_size):
            yield Batch(self, order[start:start+batch_size], device)

    @torch.no_grad()
    def verify(self, p):
        # First replay each option natively, then bound GPU deviations in log space.
        self.verified = False
        native = _Snapshot(p)
        parity = []
        count = 0
        for b in self.batches(None, p[IDENTITY].device):
            ref = b.logp(native.score(b, verify=True))
            approx = b.logp(logits(p, b))
            parity.append(torch.stack(((ref.exp() - b.prior).abs().max(),
                                       (b.chosen(ref) - b.chosen(b.old_log)).abs().max(),
                                       (b.chosen(approx) - b.chosen(b.old_log)).abs().max(),
                                       (ref - approx).abs().max())))
            count += b.moves
        values = torch.stack(parity).amax(0).cpu().tolist()
        if count != self.stats["options"] or not all(v <= limit for v, limit in
                                                   zip(values, (2e-5, 1e-3, 1e-3, 1e-3))):
            raise ValueError(f"proposal parity failure {count=} {values=}")
        self.verified = True
        return dict(cpu_bit_exact_options=count, max_abs_probability=values[0],
                    max_abs_logp=values[1], raw_gpu_abs_chosen_log=values[2], raw_gpu_abs_all_log=values[3])

    def loss(self, p, b):
        if not self.verified or b._s is not self:
            raise ValueError("PPO requires verified on-policy data")
        scores = logits(p, b)
        # Native logits supply the forward pass, GPU autograd the derivative.
        deployed = _Snapshot(p).score(b)
        logp = b.logp(deployed + (scores - scores.detach()))
        ratio = (b.chosen(logp) - b.chosen(b.old_log)).exp()
        actor = -torch.minimum(ratio * b.advantage, ratio.clamp(0.8, 1.2) * b.advantage).sum()
        entropy = b.reduce(-logp * logp.exp()).sum()
        total = actor - 0.01 * entropy
        with torch.no_grad():
            clipped = ((ratio - 1).abs() > 0.2).sum()
            stats = torch.stack((actor.new_full((), b.n), actor.detach(), entropy.detach(),
                                 clipped, total.detach())).double()
        return total / b.n, stats

    @torch.no_grad()
    def check(self, p):
        native = _Snapshot(p)
        rows = []
        for b in self.batches(None, p[IDENTITY].device):
            lp = b.logp(native.score(b))
            rows.append(b.reduce((b.old_log - lp) * b.prior))
        kl = torch.cat(rows)
        mean, maximum = torch.stack((kl.mean(), kl.max())).cpu().tolist()
        if not (math.isfinite(mean) and math.isfinite(maximum)):
            raise ValueError("nonfinite deployed KL")
        return dict(mean_kl=mean, max_kl=maximum, accepted=mean <= 0.02 and maximum <= 0.5)
