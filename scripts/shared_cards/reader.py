"""Frozen joint reader and differentiable identity replacement for the card study.

Shapes, GRU gate order, masks and losses follow native/search-learner/src/belief*.rs.
The original identity is always the teacher. Pass a projected, reader-ordered
identity tensor for student calls. No parameter is trainable by default.
"""

import json
import math
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAYERS = (
    ('node', 3, 2), ('node_out', 5, 2), ('board', 7, 4), ('event', 12, 4),
    ('gru1', 16, 3), ('gru2', 19, 3), ('join', 22, 4), ('condition', 38, 2),
    ('slot', 40, 1), ('decode', 41, 2), ('clock', 45, 2), ('recent', 47, 2),
    ('side', 49, 2), ('mix', 51, 2), ('n1', 53, 2), ('expand', 55, 2),
    ('contract', 57, 2), ('n2', 59, 2), ('copy_head', 61, 2), ('family_head', 63, 2),
)
METRICS = ('copy_ce', 'count_brier', 'family_ce', 'slot_ce', 'hand_nll',
           'uniform_nll', 'non_empty', 'family_known')


def _mix(x):
    mask = (1 << 64) - 1
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def _cat(*tensors):
    return torch.cat(tensors, dim=-1)


def _gather(table, ids):
    return table.index_select(0, ids.reshape(-1)).view(*ids.shape, -1)


def _pool(table, ids):
    return _gather(table, ids).sum(1) * (ids >= 4).float().sum(1, keepdim=True).clamp_min(1).rsqrt()


def _gru(x, weights):
    # Keras has update, reset, new. LibTorch has reset, update, new.
    def permute(t):
        update, reset, new = t.chunk(3, 0)
        return torch.cat([reset, update, new])

    kernel, recurrent, bias = weights
    params = list(map(permute, (kernel.T, recurrent.T, bias[0], bias[1])))
    h = x.new_zeros((1, x.size(0), 192))
    # cuDNN requires its training mode for backward even with dropout off.
    training = torch.is_grad_enabled() and (x.requires_grad or any(t.requires_grad for t in params))
    return torch.gru(x, h, params, True, 1, 0.0, training, False, True)[0]


class Reader:
    def __init__(self, assets_dir, initial_npz, device='cuda'):
        self.device = torch.device(device)
        self.path = Path(assets_dir)
        self.tables = json.loads((self.path / 'tables.json').read_bytes())
        self.traits = self._table('traits')
        self.scale = self._table('scale')
        self.prior = self._table('prior')
        self.bank = json.loads((self.path / 'bank.json').read_bytes())
        self.offsets = np.cumsum([0, *self.bank['caps']]).tolist()
        if (len(self.offsets) != 5089 or self.offsets[-1] != 10711
                or len(self.bank['tags']) != len(self.bank['decks'])):
            raise ValueError('Incompatible reader catalogue')
        self.families = {
            tuple(sorted(k for k, count in deck for _ in range(count))): tag
            for deck, tag in zip(self.bank['decks'], self.bank['tags'])
        }
        # Only shapes come from the initial archive. All values come from READER01.
        with np.load(initial_npz, allow_pickle=False) as f:
            if len(f.files) != 65:
                raise ValueError('Unexpected reader layer count')
            shapes = [f[f'arr_{i}'].shape for i in range(65)]
        raw = (self.path / 'belief-state.ot').read_bytes()
        magic, self.round, self.step = struct.unpack_from('<8sQQ', raw)
        sizes = [math.prod(shape) for shape in shapes]
        if magic != b'READER01' or len(raw) != 24 + 12 * sum(sizes) or shapes[0] != (5088, 32):
            raise ValueError('Incompatible training checkpoint')
        flat = np.frombuffer(raw, '<f4', sum(sizes), 24)
        if not np.isfinite(flat).all():
            raise ValueError('Non-finite reader weights')
        self.w = [torch.tensor(arr.reshape(shape), device=self.device)
                  for arr, shape in zip(np.split(flat, np.cumsum(sizes)[:-1]), shapes)]

    def _table(self, key):
        offset, shape = self.tables[key]
        raw = np.fromfile(self.path / 'weights.f32', '<f4', math.prod(shape), offset=4 * offset)
        return torch.from_numpy(raw.reshape(shape)).to(self.device)

    def _affine(self, x, i):
        return x @ self.w[i] + self.w[i + 1]

    def _norm(self, x, i):
        return F.layer_norm(x, self.w[i].shape, self.w[i], self.w[i + 1], eps=0.001)

    def _normalized(self, x, i):
        return self._norm(F.silu(self._affine(x, i)), i + 2)

    def _keys(self, c):
        return self._norm(self._affine(F.silu(self._affine(c, 32)), 34), 36)

    def _lists(self, summary):
        x = self._affine(F.silu(self._affine(summary / 10, 28)), 30)
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-6).rsqrt()

    def cards(self, identity=None):
        if identity is None:
            identity = self.w[0]
        if identity.shape != (5088, 32):
            raise ValueError('Reader identity must be projected to 5088 x 32')
        c = _cat(identity, F.silu(self._affine(self.traits, 1)))
        return torch.cat((c.new_zeros((1, 64)), c[1:]))

    @torch.no_grad()
    def export(self, identity=None):
        """Rebuild the complete reader portion of the native inference tables."""
        tables = {f'{name}.{j}': self.w[start + j]
                  for name, start, length in LAYERS for j in range(length)}
        c = self.cards(identity)
        decks = self.bank['decks']
        lengths = np.array([len(deck) for deck in decks], dtype=np.int64)
        flat = np.array([pair for deck in decks for pair in deck], dtype=np.int64)
        ids = torch.as_tensor(flat[:, 0], device=self.device)
        counts = torch.as_tensor(flat[:, 1:], dtype=c.dtype, device=self.device)
        owners = torch.as_tensor(np.repeat(np.arange(len(decks)), lengths), device=self.device)
        rows = F.silu(self._affine(c, 26)).index_select(0, ids) * counts
        summary = c.new_zeros((len(decks), 64)).index_add_(0, owners, rows)
        tables.update(cards=c, event_cards=c @ self.w[11], card_keys=self._keys(c),
                      card_bias=self._affine(c, 43), list_keys=self._lists(summary))
        return tables

    @torch.no_grad()
    def verify(self):
        errors = {}
        for name, value in self.export().items():
            orig = self._table(name)
            if orig.shape != value.shape:
                raise ValueError(f'Reader export shape mismatch {name}')
            err = (orig - value).abs().max().item()
            if not math.isfinite(err) or err > 1e-4:
                raise ValueError(f'Reader export parity {name} maximum error {err}')
            errors[name] = err
        return errors

    def prepare(self, rows, shuffle_seed=None):
        """Pack a batch of Prefix dicts, kept separate from the trainable graph."""
        n = len(rows)
        t = max(len(r['events']) for r in rows) // 37
        m = 1 + max(len(r['hand']) + len(r['hidden']) for r in rows)
        d = max(len(r['main']) for r in rows)

        def zeros(*shape):
            return np.zeros(shape, np.float32)

        def ids(*shape):
            return np.zeros(shape, np.int64)

        b = dict(events=zeros(n, t, 27), cards=ids(n, t, 10), last=ids(n),
                 recent=ids(n, 32), timing=zeros(n, 32, 8), extras=zeros(n, 13),
                 shown=ids(n, 40), ours=ids(n, 16))
        obj, owner, features = [], [], []
        labels = dict(counts=zeros(n, d), ids=ids(n, d), previous=zeros(n, m, d),
                      avail=np.full((n, m, d), -1e8, np.float32), slot=ids(n, m),
                      weight=zeros(n, m), origin=ids(n, m), zone=zeros(n, m, 4),
                      amount=zeros(n, m, 1), special=zeros(n, m, 1), held=zeros(n, d),
                      gt=zeros(n, 10711), mask=np.ones((n, 10711), np.float32),
                      cls=ids(n), family=zeros(n))
        for i, r in enumerate(rows):
            seq = np.asarray(r['events'], dtype=np.int32).reshape(-1, 37)
            state = seq[-1]
            if (len(seq) > 1024 or np.any((seq[:, 27:] < 0) | (seq[:, 27:] >= 5088))
                    or len(r['board']) > 96 or len(r['hand']) + len(r['faces']) > 16):
                raise ValueError('Invalid prefix')
            b['last'][i] = i * t + len(seq) - 1
            b['cards'][i, :len(seq)] = seq[:, 27:]
            b['events'][i, :len(seq)] = seq[:, :27]
            visible = seq[:, 27:35:2]
            at, kind = np.nonzero(visible >= 4)
            if len(at):
                at, kind = at[-32:], kind[-32:]
                col = np.arange(32 - len(at), 32)
                turns = np.minimum(seq[at, 0], 127)
                b['recent'][i, col] = visible[at, kind]
                b['timing'][i, col, kind + 1] = 1
                b['timing'][i, col, 5] = (state[0] - turns) / 8
                b['timing'][i, col, 6] = turns / 8
                b['timing'][i, col, 7] = col.astype(np.float32) / 31 - 1
            own = []
            for key, kind, tap, power, tough in r['board']:
                if not 1 <= key < 5088 or not 1 <= kind <= 12:
                    raise ValueError('Invalid public object')
                if kind in (2, 4, 6, 7, 12) and key >= 4:
                    own.append(key)
                row = [0.] * 14
                if kind > 10:
                    row[0] = row[kind - 10] = 1
                else:
                    row[kind] = 1
                row[11:] = tap, power / 5, tough / 5
                features.append(row)
                owner.append(i)
                obj.append(key)
            for name, items in [('shown', r['shown']), ('ours', own)]:
                values = sorted(items, reverse=True)[:b[name].shape[1]]
                b[name][i, :len(values)] = values
            size = len(r['shown']) + len(r['faces']) + int(state[5]) + int(state[7])
            b['extras'][i, [0, 2, 5, 11]] = (size - 60) / 8, 1, 1, math.log1p(min(40, len(r['shown'])))
            if size != len(r['main']) or state[5] != len(r['hand']) or state[7] < 0:
                raise ValueError('Inconsistent public card counts')
            self._labels(r, labels, i, t, shuffle_seed)
        b.update(obj=np.array(obj, dtype=np.int64), owner=np.array(owner, dtype=np.int64),
                 features=np.asarray(features, dtype=np.float32).reshape(-1, 14))
        b.update(labels)
        return {name: torch.as_tensor(x, device=self.device) for name, x in b.items()}

    def _labels(self, r, b, i, t, seed):
        main = r['main']
        if main != sorted(main) or not 4 <= main[0] <= main[-1] < 5088:
            raise ValueError('Invalid main')
        tag = self.families.get(tuple(main), -1)
        if tag >= 0:
            b['cls'][i], b['family'][i] = tag, 1
        counts = Counter(main)
        col = {key: j for j, key in enumerate(counts)}
        for key, count in counts.items():
            b['ids'][i, col[key]] = key
            b['counts'][i, col[key]] = count
            start = self.offsets[key]
            b['gt'][i, start:min(start + count, self.offsets[key + 1])] = 1
        for key, count in Counter(r['shown']).items():
            start = self.offsets[key]
            b['mask'][i, start:min(start + count, self.offsets[key + 1])] = 0
        b['mask'][i] /= max(1, len(main) - len(r['shown']))
        hand = r['hand'].copy()
        for key in r['known_hand']:
            # Match Vec::swap_remove to retain the native teacher-forcing order.
            hand[hand.index(key)] = hand[-1]
            hand.pop()
        if seed is not None:
            for k in range(len(hand) - 1, 0, -1):
                j = _mix(seed ^ (i << 32) ^ k) % (k + 1)
                hand[j], hand[k] = hand[k], hand[j]
        for key in hand:
            b['held'][i, col[key]] += 1
        available = b['counts'][i].copy()
        known = np.zeros_like(available)
        for key in r['shown']:
            available[col[key]] -= 1
        for _, key in r['known_library']:
            available[col[key]] -= 1
        known_ids = r['known_hand'].copy()
        slots = []
        for (kind, at, key, disguise), hidden in zip(r['faces'], r['hidden'], strict=True):
            if not (kind in (2, 3) and 0 <= at < len(r['events']) // 37):
                raise ValueError('Invalid hidden object')
            if key is None:
                slots.append((kind, at, hidden, disguise))
            elif key == hidden:
                known_ids.append(key)
            else:
                raise ValueError('Known face inconsistent with hidden card')
        for key in known_ids:
            available[col[key]] -= 1
            known[col[key]] += 1
        slots.sort(key=lambda s: not s[3])
        slots.extend((1, 0, key, False) for key in hand)
        # Position zero is the first hand distribution without any teacher draws.
        for j in range(len(slots) + 1):
            b['previous'][i, j] = known
            np.log(available, out=b['avail'][i, j], where=available > 0)
            b['amount'][i, j, 0] = (len(known_ids) + max(0, j - 1)) / 7
            if not j:
                b['zone'][i, j, 1] = 1
                continue
            kind, at, key, _ = slots[j - 1]
            b['special'][i, j, 0] = kind > 1
            b['origin'][i, j] = i * t + at
            b['zone'][i, j, kind] = 1
            b['weight'][i, j] = (4 if kind > 1 else 1) / len(slots)
            b['slot'][i, j] = col[key]
            available[col[key]] -= 1
            known[col[key]] += 1
        if np.any(available < 0):
            raise ValueError('More copies than the registered inventory')

    def _encode(self, b, c, train):
        n, t = b['events'].shape[:2]
        numeric = b['events'].reshape(-1, 27) / self.scale
        direct = numeric.index_select(0, b['last'])
        ec = _gather(c @ self.w[11], b['cards']).view(-1, 160)
        e = self._normalized(_cat(numeric, ec), 12).view(n, t, 128)
        hist = _gru(_gru(e, self.w[16:19]), self.w[19:22]).reshape(-1, 192)
        nodes = _cat(c.index_select(0, b['obj']), b['features'])
        nodes = self._affine(F.silu(self._affine(nodes, 3)), 5)
        board = c.new_zeros((n, 64)).index_add(0, b['owner'], nodes) * 0.25
        board = self._normalized(_cat(direct, board), 7)
        joined = self._normalized(_cat(board, direct, hist.index_select(0, b['last'])), 22)
        table = _cat(c[:, :32] * 3, c[:, 32:].tanh() * 0.35)
        clock = F.silu(self._affine(b['timing'], 45))
        tokens = _cat(_gather(table, b['recent']), clock)
        visible = (b['recent'] >= 4).unsqueeze(2).float()
        tokens = F.silu(self._affine(tokens, 47)) * visible
        avg = tokens.sum(1) * visible.sum(1).clamp_min(1).rsqrt()
        weighted = (tokens * (2 * b['timing'][:, :, 7:]).exp()).sum(1)
        side = F.silu(self._affine(_cat(direct, b['extras']), 49))
        features = _cat(F.dropout(joined, 0.1, train) * 0.25, side, avg,
                        tokens.max(1).values, weighted, _pool(table, b['shown']),
                        _pool(table, b['ours']), c.new_zeros((n, 128)))
        h = self._norm(self._affine(features, 51), 53)
        y = self._affine(F.dropout(F.silu(self._affine(h, 55)), 0.14, train), 57)
        return F.dropout(self._norm(h + y, 59), 0.14, train), hist

    def forward(self, b, identity=None, train=False):
        c = self.cards(identity)
        z, hist = self._encode(b, c, train)
        copies = self._affine(z, 61) + self.prior
        family = self._affine(z, 63)
        # Only this conditional decoder gets the oracle deck and past draws.
        ids = b['ids']
        keys = _gather(self._keys(c), ids)
        bias = _gather(self._affine(c, 43), ids).transpose(1, 2)
        items = _gather(F.silu(self._affine(c, 26)), ids) * b['counts'].unsqueeze(2)
        ctx = self._affine(_cat(z, self._lists(items.sum(1))), 38).unsqueeze(1)
        prior = b['previous'].bmm(_gather(c, ids)) / 3
        past = _gather(hist, b['origin']) * b['special']
        inputs = _cat(b['zone'], prior, b['amount'], past)
        q = self._affine(F.silu(ctx + inputs @ self.w[40]), 41)
        hand = (b['avail'] + q.bmm(keys.transpose(1, 2)) / 8 + bias).log_softmax(-1)
        return dict(copies=copies, family=family, hand=hand)


def distill(student, teacher, b):
    """Equal weight for mean copy, family and valid conditional prediction KLs."""
    a, z = teacher['copies'].detach(), student['copies']
    copy_kl = ((a - z) * a.sigmoid() + F.softplus(z) - F.softplus(a)).mean()
    f = teacher['family'].detach().log_softmax(-1)
    family_kl = (f.exp() * (f - student['family'].log_softmax(-1))).sum(-1).mean()
    h = teacher['hand'].detach()
    valid = b['weight'] > 0
    valid[:, 0] = b['held'].sum(1) > 0
    hand_kl = ((h.exp() * (h - student['hand'])).sum(-1) * valid).sum() / valid.sum().clamp_min(1)
    return copy_kl + family_kl + hand_kl


def objective(out, b):
    """Native per-batch supervision and per-prefix metrics, in METRICS order."""
    copies, hand = out['copies'], out['hand']
    ce = ((F.softplus(copies) - copies * b['gt']) * b['mask']).sum(1)
    brier = ((copies.sigmoid() - b['gt']).square() * b['mask']).sum(1)
    # Match LibTorch's explicit gather to keep the CUDA backward deterministic.
    family = -out['family'].log_softmax(-1).gather(1, b['cls'][:, None]).squeeze(1) * b['family']
    slots = -(hand.gather(2, b['slot'].unsqueeze(-1)).squeeze(-1) * b['weight']).sum(1)
    total = b['held'].sum(1)
    nonempty = (total > 0).float()
    labels = b['held'] / total.clamp_min(1).unsqueeze(1)
    nll = -(hand[:, 0] * labels).sum(1)
    uniform = -(b['avail'][:, 0].log_softmax(-1) * labels).sum(1)
    loss = (ce + 0.65 * brier + 0.28 * family + slots).mean()
    loss = loss + 0.65 * nll.sum() / nonempty.sum().clamp_min(1)
    return loss, torch.stack([ce, brier, family, slots, nll, uniform, nonempty, b['family']], 1)
