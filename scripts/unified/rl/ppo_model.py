"""Joint Unified C PPO with balanced minibatches and exact per-pass coverage."""
from hashlib import sha256
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from assets import check, sha
import policy
import train
import value


def _digest(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _schedule(decisions, info, lengths, steps, seed):
    """Balance each stream separately, without resampling short batches."""
    check(0 < steps <= min(decisions, len(lengths)), "insufficient policy or reader rows")
    check(np.all((info[:, 4] >= 0) & (info[:, 4] < 8)), "non-fitting value row")
    # Same permutation as policy.PPO.batches. Each ID retains all its factors.
    order = np.random.default_rng([42, seed, 0x50504F]).permutation(decisions)
    actions = np.array_split(order, steps)
    rng = np.random.default_rng(seed)
    views = [rng.permutation(np.flatnonzero(info[:, 3] == v)) for v in (0, 1)]
    check(min(map(len, views)) >= steps, "insufficient rows for a value view")
    visible, complete = (np.array_split(ids, steps) for ids in views)

    # Mirror train.histories and belief.Dataset.batches: randomize ties, group
    # similar lengths, then shuffle groups. Only group boundaries depend on B.
    reader_seed = int(np.random.default_rng(seed).integers(2**31))
    rng = np.random.default_rng(reader_seed)
    ids = rng.permutation(len(lengths))
    sorted_ids = ids[np.argsort(lengths[ids], kind="stable")]
    groups = np.array_split(sorted_ids, steps)
    histories = [groups[i] for i in rng.permutation(steps)]

    def audit(parts, size):
        ids = np.concatenate(parts)
        check(len(ids) == size and np.all(np.bincount(ids, minlength=size) == 1),
              "incomplete or duplicate fitting IDs")
        return _digest(ids)

    audit(visible + complete, len(info))
    coverage = dict(
        decisions=decisions, histories=len(lengths), value_rows=list(map(len, views)),
        decision_order_sha256=audit(actions, decisions),
        value_order_sha256=[_digest(ids) for ids in views],
        history_order_sha256=audit(histories, len(lengths)),
        history_length_order_sha256=_digest(sorted_ids), reader_seed=reader_seed,
        decision_batch_range=[len(actions[-1]), len(actions[0])],
        history_batch_range=[len(groups[-1]), len(groups[0])],
        value_batch_ranges=[[len(v[-1]), len(v[0])] for v in (visible, complete)],
    )
    return zip(actions, visible, complete, histories, strict=True), coverage


# train.SETTINGS belongs to the immutable imitation checkpoint. Keep its
# settings and source hash intact and record the active PPO recipe separately.
PPO = dict(ppo_batch=4096, ppo_lr=1.2e-5, ppo_aux_lr=2.4e-4,
           ppo_epochs=train.SETTINGS["ppo_epochs"], sampler="balanced-exact-once")
SETTINGS = dict(train.SETTINGS, **PPO)


class Model(train.Model):
    """Use the original architecture, optimizer groups and KL rollback protocol."""

    def optimizer(self, rl):
        super().optimizer(rl)
        if rl:
            # Only called for a fresh PPO Adam after value warmup. Restores
            # load the actual group rates, including any previous KL reductions.
            actor, auxiliary = self.opt.param_groups
            actor["lr"] = PPO["ppo_lr"]
            auxiliary["lr"] = PPO["ppo_aux_lr"]

    def snapshot(self):
        state = super().snapshot()
        state["imitation_settings"] = state["settings"]
        state["settings"] = SETTINGS.copy()
        return state

    def restore(self, state):
        check(state["settings"] == SETTINGS, "PPO checkpoint settings changed")
        # The base model independently checks the original architecture lock.
        super().restore(dict(state, settings=state["imitation_settings"]))

    def load_imitation(self, path, epoch):
        # Only the separately verified supervised parent predates the PPO recipe.
        check(sha(path) == epoch["checkpoint"], "imitation checkpoint changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        check("imitation_settings" not in state, "expected supervised parent")
        super().restore(state)
        check(train.digest(self.p) == epoch["digest"], "imitation parameter digest")

    def epoch(self, source, roots, ds, epoch, rnd, progress=None):
        cfg = SETTINGS
        batch_size = cfg["ppo_batch"]
        check(self.arm == "C" and source.verified and len(roots) == 1 and rnd > 0 and 1 <= epoch <= cfg["ppo_epochs"],
              "expected one verified PPO round")
        device, p = self.device, self.p

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        sync()
        start = last = time.monotonic()
        started = time.time()
        seed = cfg["seed"] + 1000 * rnd + epoch
        torch.manual_seed(seed)
        n = math.ceil(source.n / batch_size)
        shard = value.Shard(roots[0], device)
        schedule, coverage = _schedule(source.n, shard.info, ds.lengths, n, seed)
        aux_input = time.monotonic() - start
        policy_input = drain = 0.
        gradients = []
        n_visible = n_complete = n_histories = 0
        actions = reader_sum = norms = clipped = 0
        value_sum = torch.zeros(2, dtype=torch.float64, device=device)

        def metrics():
            actor = policy.ppo_metrics(actions)
            counts = [n_visible, n_complete]
            ce = [x / count for x, count in zip(value_sum.tolist(), counts, strict=True)]
            elapsed = time.monotonic() - start
            return dict(
                arm=self.arm, round=rnd, epoch=epoch, seed=seed, batch_size=batch_size,
                steps=i + 1, budget=n, policy=actor, histories=n_histories,
                value_per_view=counts, value_ce=ce, belief_loss=float(reader_sum / n_histories),
                grad_norm=float(norms / (i + 1)), grad_clip_fraction=float(clipped / (i + 1)),
                seconds=elapsed, decisions_per_second=actor["samples"] / elapsed,
                policy_input_seconds=policy_input, aux_input_seconds=aux_input, cuda_drain_seconds=drain,
                started=started, ended=time.time(), prefetch=False,
                learning_rates=[g["lr"] for g in self.opt.param_groups],
            )

        for i, (ids, vis, full, histories) in enumerate(schedule):
            before = time.monotonic()
            b = policy.Batch(source, ids, device)
            policy_input += time.monotonic() - before
            self.opt.zero_grad(set_to_none=True)
            actor, stats = source.loss(p, b)
            actions = actions + stats

            # The two views need not have equal counts. Give each half the
            # objective, as in the value warmup, while scoring every row once.
            before = time.monotonic()
            x, y = shard.inputs(p, np.concatenate((vis, full)))
            rows = ds.batch(histories)
            aux_input += time.monotonic() - before
            z = value.logits(p, self.arm, x, self.scale)
            ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            view_sums = torch.stack((ce[:len(vis)].sum(), ce[len(vis):].sum()))
            v = .5 * (view_sums[0] / len(vis) + view_sums[1] / len(full))
            value_sum += view_sums.detach().double()
            n_visible += len(vis)
            n_complete += len(full)
            check(len(rows) == len(histories), "short history batch")
            r, _ = self.reader.loss(p, self.arm, rows, seed=seed * 100000 + i)
            n_histories += len(rows)
            reader_sum = reader_sum + r.detach().double() * len(rows)

            if i in (0, n - 1):
                tasks = dict(actor=actor, value=v, reader=r)
                gradients.append(dict(step=i, **train.grads(self.arm, p, tasks)))
            loss = actor + cfg["value_weight"] * v + cfg["belief_weight"] * r
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(p.values()), cfg["grad_clip"])
            norms = norms + norm.double()
            clipped = clipped + (norm > cfg["grad_clip"]).long()
            self.opt.step()
            if (i + 1) % 128 == 0 or i + 1 == n:
                before = time.monotonic()
                sync()
                drain += time.monotonic() - before
                check(bool(torch.isfinite(norms)), "nonfinite PPO gradient")
            if progress and time.monotonic() - last >= 60:
                progress(metrics())
                last = time.monotonic()

        info = metrics()
        check(info["steps"] == n and info["policy"]["samples"] == source.n
              and n_histories == len(ds) == coverage["histories"]
              and info["value_per_view"] == coverage["value_rows"], "incomplete PPO epoch")
        check(all(map(math.isfinite, [*info["value_ce"], info["belief_loss"]])), "invalid losses")
        check(p[policy.IDENTITY][0].detach().count_nonzero().item() == 0, "padding trained")
        return dict(**info, gradients=gradients, coverage=dict(**coverage, exact_once=True))
