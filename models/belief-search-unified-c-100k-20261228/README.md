# Control · Unified C, round 125

`belief-search-unified-c-100k-2026-12-28` is the frozen player trained from scratch on the human imitation corpus, followed by value warmup and 100,000 PPO training games. Its policy, belief reader and value head share a graph encoder. The model has 7,072,757 trainable parameters. The December 25 unified value player remains available as `belief-search-unified-2026-12-25`.

For new games use the [schema 271 release](../../scripts/unified/current/README.md)
of this checkpoint. Its release ID ends in `-s271`. The results and hashes
below identify the original schema 259 evaluation and its runner.

## Head-to-head against the December 25 player

Unified C scored **52.705%** and the previous Control scored **47.295%**. The 95% interval for C was **52.18% to 53.25%** across 5,000 bootstrap resamples of whole deals. C won 10,475 games and lost 9,393. There were zero draws and 132 unfinished games in 20,000 starts. Each win scored one point, each loss zero and each unfinished game half a point. Giving C zero for every unfinished game yields 52.375%.

Both players used the same 5,000 deals, with four games per deal. Each player piloted each deck both first and second. This compares the two trained players. The effect of architecture alone and variation between training seeds remain open questions.

### Which agent did better with the same decks?

Each column measures the named player **piloting the row's deck type** against the other player piloting one of the five other types. For example, C scored 64.26% with Aggro against the December 25 player using non-Aggro decks. After the swap, the December 25 player scored 58.13% with those same Aggro decks against C. The columns cover different games and need not sum to 100%. “Control decks” below is the strategy.

| Deck type | Starts per player | Unified C | December 25 player |
| --- | ---: | ---: | ---: |
| Aggro | 3,334 | 64.26% | 58.13% |
| Combo | 3,332 | 43.13% | 36.69% |
| Control decks | 3,334 | 46.27% | 43.18% |
| Midrange | 3,334 | 56.01% | 51.11% |
| Ramp | 3,332 | 53.98% | 46.95% |
| Tempo | 3,334 | 52.58% | 47.71% |

The deck-type splits are descriptive. See the [evaluation](../../docs/benchmarks/unified-c-2026-12-28/README.md),
[panel checks](../../docs/benchmarks/unified-c-2026-12-28/panel.json),
[release protocol](../../docs/benchmarks/unified-c-2026-12-28/evaluation-protocol.json)
and [runtime checks](../../docs/benchmarks/unified-c-2026-12-28/verified.json).

## Replaying the schema 259 release

The weights, executable and training checkpoint live in the local model
registry. The repository contains the source, evaluation and checksums.
See the [release instructions](../../scripts/unified/release/README.md)
for installation and rollback.

| File | SHA-256 |
| --- | --- |
| Installed `base-model.json` | `e93cdbcac53668dae29000eed9edf44b429af7370f1978f865965354796e72a3` |
| `evaluation-protocol.json` | `301a601f0625130fad4478d1eebe86232092b8964062b9de018739d2425e8b47` |
| Portable `native-models.tar.xz` | `4846b935e9437fec8cce04cad749def04426849c6d3a612b270f4a06d7eb228d` |
| Installed `training/state.pt` | `d23161ae2ae3baedb1659fed54069eca8f71df541cced6a6cdbdad41405090be` |

For historical runs, resolve the immutable schema 259 directory by name
and record the release ID and `base-model.json` digest. For an opponent
with search, set `control_opponent` to the resolved directory and use
its installed runner. The `opponent` option alone runs a sampled policy.

This Linux x86-64-v3 runner uses the same RustMage engine as the evaluation, schema 259, commit `ac30fb27408a`. The training runtime used schema 227. The frozen profile in `control.json` samples at temperature 0.5. Focused search begins on turn three, with six worlds, width six, depth eight, no extra planning rounds and a 0.04 switch margin. The release profile supplies defaults for new comparisons. The evaluation used its own explicit balanced schedule.

For portable inference, check `native-models.tar.xz.sha256`, extract the archive into an empty directory and verify `INFERENCE.sha256`. The archive contains inference data only. Use the matching installed binary or rebuild it with Servo's `scripts/unified/release/build.sh`. The release needs `assets/graph.json` and `assets/weights.f32` together. The graph supplies the learned reader and value projections. The sampled value file provides scales and calibrated temperature. Legacy board and visible diagnostic heads are untrained. Older value-only runners cannot serve this player.

The installed registry also contains the full PyTorch training state in `training/state.pt`, its receipt in `training/receipt.json` and the round record in `training/complete.json`. The state includes Adam moments for the joint learner. For training use the [joint learner](../../scripts/unified/rl/learner.py) and its pinned training inputs. The historical BSVALU01 actor-only loader is incompatible. Keep the original run and prior releases for reproduction.
