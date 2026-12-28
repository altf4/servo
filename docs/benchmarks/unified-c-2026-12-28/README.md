# Unified C at 100,000 PPO games

[Unified C round 125](../../../models/belief-search-unified-c-100k-20261228/README.md)
became Control on December 28. It scored **52.705%** against the December 25
Control over 20,000 games. The comparison measures the two trained players.
One run per architecture leaves the effect of seed choice and the independent
contribution of the shared encoder uncertain.

## Head-to-head results

Each opponent faced the same 5,000 deals. Each deal produced four starts so
each agent played each deck both first and second. A win earns one point, a
loss zero, and a draw or unfinished game half a point. Intervals come from
resampling whole deals 5,000 times.

| Opponent | Wins | Losses | Draws | Unfinished | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [December 25 Control](panel.json) | 10,475 | 9,393 | 0 | 132 | 52.705% | 52.18–53.25% |
| [Round 0, before PPO](starter.json) | 14,806 | 5,015 | 2 | 177 | 74.48% | 73.91–75.07% |
| [Servo heuristic v2](v2.json) | 15,642 | 4,261 | 0 | 97 | 78.45% | 77.84–79.07% |

Against the December 25 player, counting every unfinished game as a loss
gives C 52.375%. The [paired analysis](strength.json) includes the results
by archetype. Each agent's score with Aggro measures its games piloting
Aggro against the other agent playing one of the five other archetypes.
The two columns refer to different games.

## Training

The [imitation study](../../../scripts/unified/README.md) used 150,047 human
captures. Three models trained from scratch. At the fixed tenth epoch, C
agreed with 73.51% of weighted human choices, compared with 73.63% for the
three separate graphs in B. Sharing the graph saved 8,320 parameters
relative to A. See the [development metrics](development.csv) for all ten epochs.

| Model | Parameters | Action agreement | Action cross-entropy | Outcome Brier score | Conditional hand loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · original encoders | 7,081,077 | 73.61% | 0.70350 | 0.18914 | 2.86432 |
| B · separate graphs | 7,087,541 | 73.63% | 0.70098 | 0.18968 | 2.86028 |
| C · shared graph | 7,072,757 | 73.51% | 0.70534 | 0.18941 | 2.86157 |

Round 0 calibrated the value head after a separate warmup. Then
[125 PPO rounds](../../../scripts/unified/rl/README.md) started 131,568 games
and retained 125,000. Each round used 800 games for fitting, 100 for
development and 100 for holdout. The [per-round metrics](metrics.csv)
include the counts, prediction losses, policy divergence and checkpoint hashes.

## Reproduction

The [release manifest](base-model.json), [evaluation protocol](evaluation-protocol.json),
[native source checksums](sources.sha256) and [verification record](verified.json)
identify the installed player. Follow the [release instructions](../../../scripts/unified/release/README.md)
to use its matching runner. Training data, weight archives, optimizer state
and compiled binaries stay in the local registries and experiment directories.
