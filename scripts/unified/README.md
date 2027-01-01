# Shared game-state encoder experiment

[Study results](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/docs/benchmarks/unified-c-2026-12-28/README.md) · [Native player](native/README.md)

The original three-arm imitation study below is frozen. The subsequent
[100,000-game PPO run](rl/README.md) produced [Control, Unified C round 125](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/models/belief-search-unified-c-100k-20261228/README.md).
See the [release instructions](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/scripts/unified/release/README.md) for installation, verification and rollback.

The December 25 player fixes engine behavior, tensor layouts, card descriptors, the empirical training prior and the deck catalog. A, B and C each start from a fresh optimizer and random neural parameters. Only the existing 150,047 human captures contribute training or evaluation labels. The workflow ends after imitation and held-out evaluation.

## What is shared

All candidates use the v6 one-pass policy and one trainable identity table. The policy sees only the acting observation. The reader receives the public board, events and legally known cards. The value head learns from the acting seat's visible evidence at eligible priority prompts. Each adapter builds its own inputs. A native leaf parity fixture tests only numerical agreement. The archive lacks consistent complete-hand supervision for the search leaf.

| Arm | State computation | Trainable scalars |
| --- | --- | ---: |
| A | Existing policy graph, recurrent reader with its own board network, 384-input value scorer | 7,081,077 |
| B | The policy graph and two separately trainable copies, one each for the reader and value | 7,087,541 |
| C | All three views backpropagate through the policy graph weights | 7,072,757 |

[trunk.py](trunk.py) and [graph.rs](graph.rs) implement the two new adapters. The reader projects public objects and two player nodes. Value projects two player nodes and three zone summaries per player. Its card channels come from the current identity table via [value.py](value.py). The adapters feed the same 32-wide node projection, one relation-message update and global projection as [policy.py](policy.py). A player and their objects use one relation from the actor's table. B's copies include all rows of that table even though these two views use only row zero. Both B and C retain the public-history GRU, conditional hand decoder and action-specific layers. State activations stay within their own information boundary.

[verify.py](verify.py) compares initial predictions, the exported native predictions and seat order. [train.py](train.py) records task gradients before weighting. An Adam step updates each parameter once, after the contributing gradients have been summed and clipped. The reader's derived inference tables are regenerated on export. [policy_lib.rs](policy_lib.rs) supplies the CPU batching bridge and provides an independent native check of policy logits.

## Data and training

- [policy.py](policy.py) checks the pinned v6 corpus and consumes every eligible training decision. A correct response can contain several legal next choices. The action loss is the negative log of their total probability, averaged with the original response weights.
- [human_belief.py](human_belief.py) loads the archived public histories, checks the connected match groups and filters inventory inconsistencies. It gives each reader the same ordered training examples and keeps the private labels out of the public state.
- [human_outcomes.py](human_outcomes.py) obtains signed game outcomes from explicit game endings in human recordings. [native/human.py](native/human.py) reconstructs pre-action priority observations, masks hidden cards and fits normalization only on training rows. [value.py](value.py) looks up card identities from the current weights on every update.
- [train.py](train.py) runs one sweep per head per epoch. Action batches have at most 256 rows. Value batches contribute every fourth optimizer step. Reader batches have at most 128 histories grouped by length and are spread across the epoch. The per-batch coefficients are 1 for policy, 0.25 for value and 0.03 for reader. Each model trains for ten epochs at seed 42. The optimizer is Adam with a learning rate of 0.0003 and a gradient norm limit of 1.
- [human_eval.py](human_eval.py) records small development panels at each epoch. Epoch ten is fixed in advance. Temperature and native reader corrections use development data. The final analysis resamples whole connected test groups, pairing all arms on the same examples. The primary contrast is C minus B in weighted action cross-entropy. C minus A measures the whole redesign. B minus A measures the effect of changing the representation.

## Raytracer run

The scripts use the pinned December 26 study paths, local source overlays and Raytracer data mounts. Use fresh output directories for a new experiment. Preserve active jobs and the original receipts.

1. The native prerequisites are the player build from [native/build.sh](native/build.sh) in `player-final` and the minibatch library from [policy_build.py](policy_build.py) in `policy/libpolicy.so`. See the [pinned source instructions](pins/README.md) before building.
2. From this directory, `bash human_outcomes.sh` extracts the recorded game endings. After the first chunk, `bash native/human.sh pilot` prepares the first 1,024 captures. Check those labels and inputs before `bash native/human.sh all`. Verify the final receipts with [human_outcomes_audit.py](human_outcomes_audit.py) and [native/human_audit.py](native/human_audit.py).
3. `bash dispatch.sh probe-joint-02 probe --prefetch` runs short disposable fits on Raytracer, measures serial and concurrent throughput and compares weight hashes. The pilot also exercises the longest histories, optimizer reload, development calibration and native inference. It never uses test scores or contributes weights to the full run.
4. After the inputs are sealed, `bash dispatch.sh train-01 train --concurrent --prefetch` runs all three arms in independent processes on one GPU. Each arm has one CPU worker preparing up to two batches of reader inputs ahead of time. Omit both flags for sequential training. Check the phase log, progress files and telemetry. Completed epoch receipts and optimizer states under `imitation/{A,B,C}` support resuming from a new phase name with the same inputs and training code. A successful phase has `finished.json`, exit code zero and a verified scratch cleanup.
5. Use `bash fetch.sh resume-06` for the final phase of this run. Checkpoints and exported players remain on Raytracer. The previous phases' telemetry was separately retrieved when those jobs stopped. Training from epoch five onward rotates the learner processes after each checkpoint to release host memory.

From the workspace containing the Servo checkout and outputs, reproduce the audit and paired analysis with the downloaded receipts. [human_audit.py](human_audit.py) uses the union of the completed training windows, counting concurrent GPU time once. Durations omit interrupted passes, pauses, process startup and evaluation.

```bash
OUT=outputs/servo-unified-architecture-20261226
S=servo/scripts/unified
python3 -B "$S/human_audit.py" "$OUT"/resume-{03,04,05,06}
python3 -B "$S/human_analysis.py" "$OUT/imitation" "$OUT/analysis.json"
python3 -B "$S/human_plot.py" "$OUT"
```

The [imitation coordinator](main.py) uses recorded games only. The subsequent [reinforcement learning run](rl/README.md) has a separate entry point.
