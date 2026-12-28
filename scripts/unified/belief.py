"""Scratch belief heads for Servo's paired multi-task study.

Reader needs the static catalogue and vocabulary only. The historical reader.py
supplies tensor operations, batch construction and the native loss. Its checkpoint
constructor, transfer routines and cached activations are deliberately never used.
The Rust panel in belief_scores.rs evaluates *sampled* hands and decks. The Python
metrics measure head outputs and decoder likelihood conditional on a supplied deck.
"""
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import zlib

import numpy as np
import torch
from torch.nn import functional as F

try:
    import belief_reference as ref
except ModuleNotFoundError as error:
    if error.name != "belief_reference":
        raise
    path = Path(__file__).resolve().parents[1] / "shared_cards/reader.py"
    spec = importlib.util.spec_from_file_location("belief_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

# The 27 fixed denominators are the literal SCALE in the archived belief/schema.py.
# The copy prior is the empirical training-only log odds, computed by
# recognition/space.py from (#games with >=k copies + .25)/(#fit games + .5).
# Digests were checked against the standalone fit/space.npz and traits.npy.
STATIC = {
    "traits": "4ff45cae7e1d24a16d3c31fffba550e767b4bca278c5daa1024b5b6d17cea044",
    "prior": "c0bf895aafb450b6d059655841c5be75ab212f64e5b3fae859385bd7efeb7c6f",
    "scale": "5cfdba8733b4462dfc741aca9d1a531a5c00d3cfa0d4d7e97628c831ce452c53",
    "reader_map": "c5e487fe2939749a2bafd4da8559afdfaf327ee6c64b086ba31f3d4c0bc9b19f",
}
# Other trainable layer shapes come from the native tensor layout, never a checkpoint.
INTERNAL = {
    0: (17, 32), 1: (253, 32), 2: (32,), 11: (64, 16),
    26: (64, 64), 27: (64,), 28: (64, 128), 29: (128,), 30: (128, 96), 31: (96,),
    32: (64, 96), 33: (96,), 34: (96, 64), 35: (64,), 36: (64,), 37: (64,),
    43: (64, 1), 44: (1,),
}
NORM_SCALE = {9, 14, 24, 36, 53, 59}
GRU_BIAS = {18, 21}
LEGACY_NODE = {3, 4, 5, 6}


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Dataset:
    """One split, one .belief path per game. Never concatenate raw Python histories.

    Pass a different cache directory per split to share across arm processes.
    Cached rows are independently compressed int32 event streams and JSON labels.
    With a directory, only the offset index and active batch stay resident.
    With cache=None, compressed records stay in memory for small PPO batches.
    The caller supplies files in canonical schedule order.
    """

    def __init__(self, paths, cache=None):
        paths = list(map(Path, paths))
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("empty or duplicate belief schedule")
        self.games = len(paths)
        self._records = []
        self._file = None
        self.excluded = Counter()
        self.cache = None if cache is None else Path(cache)
        if self.cache is not None and (self.cache / "complete.json").is_file():
            receipt = json.loads((self.cache / "complete.json").read_bytes())
            digest = hashlib.sha256()
            for path in paths:
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            if (digest.hexdigest() != receipt["raw_sha256"] or
                    _sha(self.cache / "rows.bin") != receipt["packed_sha256"] or
                    _sha(self.cache / "index.npy") != receipt["index_sha256"]):
                raise ValueError("changed belief data or cache")
            self.excluded.update(receipt["excluded"])
            self.raw_sha256 = digest.hexdigest()
            self.index = np.load(self.cache / "index.npy", allow_pickle=False)
        elif self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
            with (self.cache / "rows.bin").open("xb") as output:
                self._pack(paths, output)
            with (self.cache / "index.npy").open("xb") as f:
                np.save(f, self.index, allow_pickle=False)
            receipt = dict(version=1, raw_sha256=self.raw_sha256, games=self.games,
                           packed_sha256=_sha(self.cache / "rows.bin"),
                           index_sha256=_sha(self.cache / "index.npy"), excluded=self.excluded)
            with (self.cache / "complete.json").open("x") as f:
                json.dump(receipt, f, sort_keys=True)
        else:
            self._pack(paths, None)
        if self.cache is not None:
            self._file = (self.cache / "rows.bin").open("rb")
        self.lengths = self.index[:, 2]
        self.packed_bytes = int(self.index[:, 1].sum())

    def _pack(self, paths, output):
        digest = hashlib.sha256()
        index = []
        offset = 0
        for path in paths:
            raw = path.read_bytes()
            digest.update(hashlib.sha256(raw).digest())
            data = json.loads(raw)
            self.excluded.update(data["excluded"])
            for row in data["samples"]:
                seq = np.asarray(row.pop("events"), dtype="<i4").reshape(-1, 37)
                if not 1 <= len(seq) <= 1024:
                    raise ValueError(f"invalid belief history in {path}")
                # Store the numeric stream directly to avoid parsing it again every epoch.
                payload = seq.tobytes() + json.dumps(row, separators=(",", ":")).encode()
                compressed = zlib.compress(payload, level=1)
                index.append((offset, len(compressed), len(seq)))
                if output is None:
                    self._records.append(compressed)
                else:
                    output.write(compressed)
                offset += len(compressed)
        if not index:
            raise ValueError("no recorded belief samples")
        self.index = np.asarray(index, dtype=np.int64)
        self.raw_sha256 = digest.hexdigest()

    def close(self):
        if self._file is not None:
            self._file.close()

    def __len__(self):
        return len(self.index)

    def batch(self, indices):
        rows = []
        for i in indices:
            offset, n, length = map(int, self.index[i])
            compressed = (self._records[i] if self._file is None else
                          os.pread(self._file.fileno(), n, offset))
            record = zlib.decompress(compressed)
            row = json.loads(record[length * 37 * 4:])
            row["events"] = np.frombuffer(record, dtype="<i4", count=length * 37)
            rows.append(row)
        return rows

    def batches(self, size, seed=None):
        """Shuffle length-matched batches. Each prefix is visited once."""
        if size < 1:
            raise ValueError("positive belief batch size required")
        rng = np.random.default_rng(seed) if seed is not None else None
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        order = order[np.argsort(self.lengths[order], kind="stable")]
        starts = np.arange(0, len(order), size)
        if rng is not None:
            rng.shuffle(starts)
        for start in starts:
            yield order[start:start + size]


class InputPacker(ref.Reader):
    """The reference packing routines need only these static lookup tables."""
    def __init__(self, reader, arm):
        self.device = torch.device("cpu")
        self._arm = arm
        self.families = reader.families
        self.offsets = reader.offsets

    def prepare(self, rows, shuffle_seed=None):
        for row in rows:
            offsets = [item[0] for item in row["known_library"]]
            if len(offsets) != len(set(offsets)) or any(
                    not 0 <= x < row["events"][-30] for x in offsets):
                raise ValueError("invalid known library position")
        b = super().prepare(rows, shuffle_seed)
        self.last_batch = rows
        if self._arm != "A":
            counts = np.array([len(r["board"]) for r in rows])
            width = max(1, int(counts.max()))
            mask = np.arange(width)[None, :] < counts[:, None]
            owners = np.zeros(mask.shape, dtype=np.int64)
            owners[mask] = [item[1] in (2, 4, 6, 7, 12) for r in rows for item in r["board"]]
            indices = np.full(mask.shape, b["obj"].numel(), dtype=np.int64)
            indices[mask] = np.arange(b["obj"].numel())
            b["padded_rows"] = torch.as_tensor(indices.ravel(), device=self.device)
            b["mask_board"] = torch.as_tensor(mask, device=self.device, dtype=torch.float32)
            b["side_board"] = torch.as_tensor(owners, device=self.device)
        return b


class Reader(InputPacker):
    def __init__(self, release, device="cuda"):
        self.path = Path(release) / "assets"
        self.device = torch.device(device)
        self.tables = json.loads((self.path / "tables.json").read_bytes())
        # Do not read any neural weights or derived embeddings from the release.
        for name in ("traits", "scale", "prior"):
            at, shape = self.tables[name]
            arr = np.fromfile(self.path / "weights.f32", "<f4", math.prod(shape), offset=4 * at)
            if hashlib.sha256(arr.tobytes()).hexdigest() != STATIC[name]:
                raise ValueError(f"wrong static input {name}")
            setattr(self, name, torch.tensor(arr.reshape(shape), device=device))
        with np.load(Path(release) / "training/candidate/shared.npz", allow_pickle=False) as archive:
            mapping = archive["reader_map"]
        if hashlib.sha256(mapping.tobytes()).hexdigest() != STATIC["reader_map"]:
            raise ValueError("reader vocabulary mismatch")
        self.mapping = torch.as_tensor(mapping.astype(np.int64), device=device)
        self.bank = json.loads((self.path / "bank.json").read_bytes())
        self.bank.pop("corrections", None)
        self.offsets = np.cumsum([0, *self.bank["caps"]]).tolist()
        if len(self.offsets) != 5089 or self.offsets[-1] != 10711:
            raise ValueError("unexpected copy coordinates")
        self.families = {
            tuple(sorted(k for k, count in deck for _ in range(count))): tag
            for deck, tag in zip(self.bank["decks"], self.bank["tags"], strict=True)
        }
        self.shapes = dict(INTERNAL)
        for key, start, count in ref.LAYERS:
            for j in range(count):
                self.shapes[start + j] = tuple(self.tables[f"{key}.{j}"][1])
        if set(self.shapes) != set(range(65)):
            raise ValueError("incomplete reader layout")
        self.last_z = None
        self.last_batch = None

    def init(self, p, arm, seed=42):
        """Install fresh layer parameters in the shared dictionary. Do not reset the card table."""
        if arm not in ("A", "B", "C") or tuple(p["identity.identity.0"].shape) != (18268, 16):
            raise ValueError("invalid arm or identity shape")
        for i in range(65):
            if i in LEGACY_NODE and arm != "A":
                continue
            key = f"belief.{i}"
            if key in p:
                raise ValueError("reader already initialized")
            shape = self.shapes[i]
            x = torch.zeros(shape, dtype=torch.float32)
            if i in NORM_SCALE:
                x.fill_(1)
            elif len(shape) == 2 and i not in GRU_BIAS:
                draw = hashlib.sha256(f"{seed}:{key}".encode()).digest()
                rng = torch.Generator().manual_seed(int.from_bytes(draw[:8], "little"))
                # Last projection row is the bias term.
                torch.nn.init.xavier_uniform_(x[:-1] if i == 0 else x, generator=rng)
            p[key] = torch.nn.Parameter(x.to(self.device))

    def _bind(self, p, arm):
        self._p, self._arm = p, arm
        self.w = [torch.zeros(self.shapes[i], device=self.device)
                  if arm != "A" and i in LEGACY_NODE else p[f"belief.{i}"] for i in range(65)]
        cards = p["identity.identity.0"].index_select(0, self.mapping)
        # Reference cards() zeroes padding after both affine maps, including their biases.
        return cards @ self.w[0][:-1] + self.w[0][-1]

    def _encode(self, b, c, train):
        if self._arm == "A":
            z, history = super()._encode(b, c, train)
        else:
            z, history = self._graph_encode(b, c, train)
        self.last_z = z.detach()
        return z, history

    def _graph_encode(self, b, c, train):
        """The graph supplies the 64-wide board summary in B and C."""
        from trunk import reader_board
        cat, gather, gru, pool = ref._cat, ref._gather, ref._gru, ref._pool
        n, t = b["events"].shape[:2]
        numeric = b["events"].reshape(-1, 27) / self.scale
        direct = numeric.index_select(0, b["last"])
        ec = gather(c @ self.w[11], b["cards"]).view(-1, 160)
        e = self._normalized(cat(numeric, ec), 12).view(n, t, 128)
        hist = gru(gru(e, self.w[16:19]), self.w[19:22]).reshape(-1, 192)
        obj = cat(c.index_select(0, b["obj"]), b["features"])
        width = b["mask_board"].shape[1]
        pad = torch.cat([obj, obj.new_zeros((1, 78))])
        dense = pad.index_select(0, b["padded_rows"]).view(n, width, 78)
        valid = b["mask_board"]
        side = b["side_board"]
        board = reader_board(self._p, self._arm, dense, direct, valid, side)
        board = self._normalized(cat(direct, board), 7)
        joined = self._normalized(cat(board, direct, hist.index_select(0, b["last"])), 22)
        table = cat(c[:, :32] * 3, c[:, 32:].tanh() * 0.35)
        clock = F.silu(self._affine(b["timing"], 45))
        tokens = cat(gather(table, b["recent"]), clock)
        visible = (b["recent"] >= 4).unsqueeze(2).float()
        tokens = F.silu(self._affine(tokens, 47)) * visible
        avg = tokens.sum(1) * visible.sum(1).clamp_min(1).rsqrt()
        weighted = (tokens * (2 * b["timing"][:, :, 7:]).exp()).sum(1)
        side = F.silu(self._affine(cat(direct, b["extras"]), 49))
        features = cat(F.dropout(joined, 0.1, train) * 0.25, side, avg,
                       tokens.max(1).values, weighted, pool(table, b["shown"]),
                       pool(table, b["ours"]), c.new_zeros((n, 128)))
        h = self._norm(self._affine(features, 51), 53)
        y = self._affine(F.dropout(F.silu(self._affine(h, 55)), 0.14, train), 57)
        return F.dropout(self._norm(h + y, 59), 0.14, train), hist

    def _objective(self, p, arm, rows, seed, train):
        identity = self._bind(p, arm)
        b = self.prepare(rows, shuffle_seed=int(seed) if train and seed is not None else None)
        out = self.forward(b, identity, train=train)
        loss, per_row = ref.objective(out, b)
        return loss, per_row.detach()

    def prepared_loss(self, p, arm, batch):
        identity = self._bind(p, arm)
        out = self.forward(batch, identity, train=True)
        return ref.objective(out, batch)[0]

    def loss(self, p, arm, rows, seed=None, train=True):
        loss, values = self._objective(p, arm, rows, seed, train)
        s = values.sum(0)
        metric = dict(zip(ref.METRICS, s / len(rows)))
        metric.update(hands=s[6], family_count=s[7], hand_nll=s[4] / s[6].clamp_min(1),
                      uniform_nll=s[5] / s[6].clamp_min(1), family_ce=s[2] / s[7].clamp_min(1))
        return loss, metric

    @torch.no_grad()
    def evaluate(self, p, arm, dataset, batch_size=128, limit=None, seed=42):
        """Compute count-weighted denominators across all batches, or a fixed random subset."""
        ids = np.arange(len(dataset))
        if limit is not None and limit < len(ids):
            if limit < 1:
                raise ValueError("positive evaluation limit required")
            ids = np.random.default_rng(seed).choice(ids, size=limit, replace=False)
        ids = ids[np.argsort(dataset.lengths[ids], kind="stable")]
        total = torch.zeros(8, device=self.device, dtype=torch.float64)
        for start in range(0, len(ids), batch_size):
            rows = dataset.batch(ids[start:start + batch_size])
            _, m = self._objective(p, arm, rows, None, False)
            total += m.sum(0, dtype=torch.float64)
        s = total.cpu().numpy()
        if not np.isfinite(s).all():
            raise ValueError("nonfinite belief validation")
        n = len(ids)
        return dict(positions=n, available_positions=len(dataset), games=dataset.games,
                    excluded=dict(dataset.excluded), copy_ce=float(s[0]/n), count_brier=float(s[1]/n),
                    family_ce=float(s[2]/s[7]) if s[7] else None, family_known=int(s[7]),
                    slot_ce=float(s[3]/n), hands=int(s[6]),
                    hand_nll=float(s[4]/s[6]) if s[6] else None,
                    uniform_nll=float(s[5]/s[6]) if s[6] else None,
                    loss=float((s[0]+0.65*s[1]+0.28*s[2]+s[3])/n + 0.65*s[4]/max(1.,s[6])))

    @torch.no_grad()
    def export(self, p, arm):
        """Recompute the complete inference tables from this snapshot's weights."""
        tensors = super().export(self._bind(p, arm))
        tensors.update(prior=self.prior, scale=self.scale, traits=self.traits)
        result = {}
        for key, tensor in tensors.items():
            arr = tensor.detach().cpu().numpy().astype("<f4", copy=True)
            if list(arr.shape) != self.tables[key][1] or not np.isfinite(arr).all():
                raise ValueError(f"invalid exported reader tensor {key}")
            result[key] = arr
        return result


class HistoryInputs(torch.utils.data.IterableDataset):
    """Pack only CPU inputs, in order, ahead of the CUDA training process."""

    def __init__(self, reader, arm, dataset, size, steps, seed, shuffle):
        self.data = dataset
        self.size, self.steps = size, sorted(steps)
        self.seed, self.shuffle = seed, shuffle
        self.packer = InputPacker(reader, arm)

    def __iter__(self):
        batches = self.data.batches(self.size, self.shuffle)
        for step in self.steps:
            rows = self.data.batch(next(batches))
            yield self.packer.prepare(rows, shuffle_seed=self.seed*100000+step)

    def loader(self):
        # One Linux worker shares the read-only memory maps. Give DataLoader
        # its own generator to leave every dropout draw unchanged.
        return torch.utils.data.DataLoader(
            self, batch_size=None, num_workers=1, multiprocessing_context="fork",
            generator=torch.Generator().manual_seed(self.seed), prefetch_factor=2,
            pin_memory=True, timeout=120)
