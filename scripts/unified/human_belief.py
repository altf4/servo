"""Memory-map the original 150,047 human captures in the Servo reader layout.

The human pack contains labels, redacted feature rows and integer offsets, no
neural activations. The frozen capture split is common to all heads. Groups
in the original holdout use the historical belief-eval-v1 dev/test split.

The integer layouts follow the archived belief-20261216 pack.py, data.py and
timeline.py. A is the player being predicted. At a boundary the public board
uses A-owned physical cards in roles 1, 3, 5 and 8 (including changes of control).
The pack discarded uncertain hand/library reveals. It did allow unlabelled hidden
objects, so we explicitly remove incomplete inventories before making Prefixes.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from assets import check, load, sha


BC = "2a77781cbb5b683adc25ee409e5bae6c57f6ec704efde12c02e20ae30a24c0e5"
PACK = "df6b9028f4faf3890c274947d1cdeda05a3cf31a1345f7cb3df60c33dc3951bd"
GROUPS = "13738e825237aa8ed33d00fabe7c699e15d7e86a86042409153aad0a5dac5cfd"
SPLITS = ("train", "dev", "test")
OWNED = np.array([False, True, False, True, False, True, False, False, True, False, False])


def capture_folds(native):
    """Return split and first capture index of each connected component."""
    groups = native/"capture_groups.jsonl.gz"
    check(sha(groups) == GROUPS, "capture group ledger changed")
    original = np.load(native/"capture_partitions.npy", allow_pickle=False)
    check(original.shape == (150047,) and np.bincount(original).tolist() == [119810, 30237],
          "unexpected human split")
    fold = np.empty(len(original), np.uint8)
    first = np.empty(len(original), np.int32)
    seen = {}
    with gzip.open(groups, "rb") as stream:
        for i, (line, val) in enumerate(zip(stream, original, strict=True)):
            row = json.loads(line)
            key = row["group"]
            check(row["capture"] == i and row["partition"] == ("validation" if val else "training"),
                  "capture ledger disagrees with BC")
            split = 1+(hashlib.sha256(("belief-eval-v1/"+key).encode()).digest()[0] & 1) if val else 0
            first[i], fold[i] = seen.setdefault(key, (i, split))
            check(fold[i] == split, "connected match overlaps train and holdout")
    return fold, first


def starts(lengths, total):
    result = np.empty(len(lengths)+1, dtype=np.int32)
    result[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=result[1:])
    check(result[-1] == total and np.all(lengths >= 0), "incorrect packed offsets")
    return result


class Corpus:
    def __init__(self, bench):
        self.path = Path(bench)/"belief-20261216/pack"
        original = Path(bench)/"imitation-expanded-20261214"
        native = original/"native"
        policy = original/"rustmage-ed9af17267/feature-refresh/staged-corrected/dataset.json"
        check(sha(policy) == BC and sha(self.path/"packed.json") == PACK, "unexpected human data")
        bc = load(policy)
        meta = load(self.path/"packed.json")
        check(bc["captures"] == meta["captures"] == 150047 and
              sha(native/"capture_partitions.npy") == bc["split_sha256"] == meta["split_sha256"] and
              sha(native/"captures.jsonl.gz") == bc["source_capture_ledger_sha256"] and
              sha(original/"raw-files.txt") == meta["raw"]["filenames_sha256"] and
              sha(self.path/"vocab.json") == meta["vocab_sha256"] and
              sha(self.path/"traits.npy") == load(self.path/"vocab.json")["traits_sha256"],
              "human pack provenance")
        del bc
        self.capture_split, self.capture_group = capture_folds(native)
        self.packed_bytes = 0
        for key, digest in meta["hashes"].items():
            file = self.path/(key+".npy")
            check(sha(file) == digest, "corrupt human array "+key)
            self.packed_bytes += file.stat().st_size
            setattr(self, key, np.load(file, mmap_mode="r", allow_pickle=False))
        # Each game stores capture, group, fold, game number, E, F, D.
        cap, group, fold, _, events, points, decks = self.games.T
        check(np.array_equal(group, self.capture_group[cap]) and
              np.array_equal(fold, self.capture_split[cap]) and
              not np.isin(cap, meta["excluded"]).any(), "wrong reader fold")
        self.event = starts(events, len(self.events))
        self.deck = starts(decks, len(self.decks))
        self.object = starts(self.points[:, 2], len(self.objects))
        self.slot = starts(self.points[:, 3], len(self.slots))
        self.game = np.repeat(np.arange(len(self.games), dtype=np.int32), points)
        check(len(self.game) == len(self.points), "wrong human prefix count")
        valid = self._valid()
        self.audit = dict(pack=PACK, policy=BC, partition=meta["split_sha256"],
                          group_ledger=GROUPS, captures=meta["captures"], duplicate_captures=meta["excluded"],
                          splits={})
        self._splits = {}
        for k, name in enumerate(SPLITS):
            mask = fold[self.game] == k
            ids = np.flatnonzero(mask & valid).astype(np.int32)
            self._splits[name] = ids
            source = meta["totals"][("train", "validation", "test")[k]]
            check(mask.sum() == source["retained_points"], "unexpected reader position count")
            active = np.unique(self.game[ids])
            self.audit["splits"][name] = dict(
                captures=int((self.capture_split == k).sum()), positions=len(ids),
                games=len(active), matches=len(np.unique(group[active])),
                incomplete_inventory=int(mask.sum())-len(ids),
                original_positions=source["retained_points"],
                hand_slots=int(self.points[ids, 1].sum()),
                hidden_slots=int(self.points[ids, 3].sum()-self.points[ids, 1].sum()))

    def _valid(self):
        # Count public A-owned copies and require every remaining face-down slot
        # to have a label. Never impute a slot's identity or reveal a later draw.
        sizes = np.add.reduceat(self.decks[:, 1], self.deck[:-1], dtype=np.int32)
        keep = np.zeros(len(self.game), dtype=bool)
        for start in range(0, len(keep), 65536):
            stop = min(start+65536, len(keep))
            g = self.game[start:stop]
            cut, hand, objects, slots, _ = self.points[start:stop].T
            check(np.all((cut >= 0) & (cut < self.games[g, 4])), "history crosses games")
            now = self.event[g]+cut
            check(np.array_equal(self.events[now, 5], hand), "wrong hand length")
            obj = self.objects[self.object[start]:self.object[stop]]
            visible = OWNED[obj[:, 1]] & (obj[:, 0] >= 4)
            offsets = self.object[start:stop]-self.object[start]
            shown = np.add.reduceat(np.r_[visible, False], offsets, dtype=np.int32)
            shown[objects == 0] = 0
            missing = sizes[g] - (shown + slots + self.events[now, 7])
            check((missing >= 0).all(), "invalid human inventory")
            keep[start:stop] = missing == 0
        return keep

    def split(self, name):
        return Dataset(self, name, self._splits[name])

    def prefix(self, f):
        g = self.game[f]
        cut, hand, _, _, _ = self.points[f]
        begin = int(self.event[g])
        # Copy just this prefix, with no reference to later rows in that game.
        events = self.events[begin:begin+int(cut)+1].astype(np.int32, copy=True, subok=False)
        board = self.objects[self.object[f]:self.object[f+1]].tolist()
        shown = sorted(card for card, role, *_ in board if card >= 4 and OWNED[role])
        # Only the loss and conditional decoder consume these private targets.
        deck = self.decks[self.deck[g]:self.deck[g+1]].tolist()
        main = sorted(card for card, n in deck for _ in range(n))
        labels = self.slots[self.slot[f]:self.slot[f+1]].tolist()
        cards = [card for card, kind, at in labels if kind == 1]
        faces = [[kind, at, None, False] for card, kind, at in labels if kind != 1]
        hidden = [card for card, kind, at in labels if kind != 1]
        check(len(cards) == hand and len(main) == len(shown)+len(labels)+int(events[-1, 7])
              and all(t in (2, 3) and 0 <= j <= cut for t, j, _, _ in faces),
              "invalid human prefix or future object origin")
        return dict(events=events.ravel(), board=board, shown=shown, known_hand=[], known_library=[],
                    faces=faces, main=main, hand=cards, hidden=hidden)


class Dataset:
    """Same batch API as belief.Dataset, without materializing per-prefix files."""
    def __init__(self, corpus, name, ids):
        self.corpus, self.name, self.ids = corpus, name, ids
        self.lengths = corpus.points[ids, 0]+1
        self.groups = corpus.games[corpus.game[ids], 1]
        self.panel_groups = []
        report = corpus.audit["splits"][name]
        self.games = report["games"]
        self.excluded = Counter(incomplete_inventory=report["incomplete_inventory"])
        self.packed_bytes = corpus.packed_bytes
        h = hashlib.sha256((PACK+name).encode())
        h.update(ids.astype("<i4", copy=False))
        self.raw_sha256 = h.hexdigest()

    def __len__(self):
        return len(self.ids)

    def batch(self, indices):
        return [self.corpus.prefix(f) for f in self.ids[indices]]

    def batches(self, size, seed=None):
        check(size > 0, "positive reader batch size required")
        rng = np.random.default_rng(seed) if seed is not None else None
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        order = order[np.argsort(self.lengths[order], kind="stable")]
        begin = np.arange(0, len(order), size)
        if rng is not None:
            rng.shuffle(begin)
        for i in begin:
            yield order[i:i+size]

    def panel(self, dest, limit, seed=42, offset=0):
        """Materialize one eligible hand per connected holdout match.

        The same seed and nonoverlapping offsets give disjoint development
        calibration and validation panels. Names identify group and frame.
        After success, panel_groups contains integer group IDs in file order.
        """
        check(self.name in ("dev", "test") and limit > 0 and offset >= 0, "held-out panels only")
        c = self.corpus
        ids = self.ids[c.points[self.ids, 1] > 0]
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        group, first = np.unique(c.games[c.game[ids], 1], return_index=True)
        check(offset+limit <= len(group), "insufficient distinct human matches")
        chosen = rng.permutation(len(group))[offset:offset+limit]
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in chosen:
            f = ids[first[i]]
            path = dest/f"{group[i]:06}-{f:07}.belief"
            row = c.prefix(f)
            row["events"] = row["events"].tolist()
            with path.open("x") as fp:
                json.dump(dict(samples=[row], excluded={}), fp, separators=(",", ":"))
            paths.append(path)
        self.panel_groups = group[chosen].tolist()
        return paths

    def close(self):
        # No separate file handles. This split shares the Corpus memory maps.
        pass
