# Baseline v2 across 300 Standard decks

**The full heuristic agent scored 57.75% against RustMage's smoke policy** in the longer run. It won 314 games and lost 221. Another 65 games did not finish. This leaves a 52.33% score even if every unfinished game counts as a loss. The results support testing v2 as an evaluation opponent. They do not establish how well it distinguishes Servo checkpoints.

The clearest incremental gains came from planning attacks and damage assignments, then evaluating opening hands and land drops. Blocking alone was inconclusive. Spell tactics solved specific test positions but tied the mana version overall. Use `Stage::Mana` to compare future spell changes against a fixed opponent. No training recipe or checkpoint changed.

## Results

Each row compares the candidate with the immediately preceding stage, except the last two rows which compare all changes directly with smoke. Each comparison comprises 600 games on the same 150 deals. U means unfinished. The main score gives half a point for both draws and unfinished games.

| Candidate vs reference | W / L / D | U | Score | 95% interval | If all U lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blocking vs smoke | 253 / 241 / 2 | 104 | 51.00% | 49.75%–52.33% | 42.33% |
| Attacks and damage vs blocking | 266 / 235 / 2 | 97 | 52.58% | 51.33%–54.00% | 44.50% |
| Mana vs combat | 267 / 221 / 0 | 112 | 53.83% | 51.17%–56.50% | 44.50% |
| Spell tactics vs mana | 245 / 245 / 0 | 110 | 50.00% | 48.75%–51.25% | 40.83% |
| Full v2 vs smoke | 286 / 197 / 0 | 117 | 57.42% | 54.75%–60.08% | 47.67% |
| Full v2 vs smoke, 12 s | 314 / 221 / 0 | 65 | 57.75% | 54.92%–60.67% | 52.33% |

### Sensitivity to unfinished games

Increasing the CPU allowance from four to twelve seconds preserved all 483 completed game records exactly and finished 52 more games, with 28 wins and 24 losses. Of the 65 still unfinished, 54 reached the CPU limit, five reached the turn limit and six stalled during priority, explore or replacement choices. No game was scored as a draw because it hit a limit.

Restricting each row to deals where all four games finished preserves the direction of the attack and mana results. The last three columns count deals where the candidate won more, the same, or fewer games than its opponent.

| Comparison | Complete deals | Score | Ahead | Tied | Behind |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blocking vs smoke | 112 | 51.34% | 9 | 100 | 3 |
| Attacks and damage vs blocking | 110 | 52.05% | 9 | 101 | 0 |
| Mana vs combat | 99 | 54.04% | 14 | 81 | 4 |
| Spell tactics vs mana | 106 | 49.53% | 3 | 98 | 5 |
| Full v2 vs smoke | 91 | 57.97% | 23 | 65 | 3 |
| Full v2 vs smoke, 12 s | 114 | 57.46% | 32 | 74 | 8 |

### Candidate scores by deck archetype

Each cell gives the candidate score in 100 starts with that archetype and the unfinished count in parentheses. These are raw scores, which reflect deck strength as well as the policy. They cannot isolate the effect of changing a rule. In particular, control and ramp still have many unfinished games and need further testing.

| Deck | Blocking | Attacks | Mana | Spell tactics | Full vs smoke | Full vs smoke, 12 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggro | 67.00% (7) | 63.50% (6) | 60.00% (8) | 63.00% (10) | 69.50% (9) | 71.00% (2) |
| Combo | 42.00% (21) | 43.00% (21) | 49.00% (20) | 46.50% (25) | 52.00% (18) | 53.00% (14) |
| Control | 40.00% (22) | 40.00% (20) | 40.00% (22) | 33.50% (21) | 40.00% (28) | 39.50% (19) |
| Midrange | 60.00% (14) | 66.00% (12) | 64.00% (20) | 56.50% (15) | 65.50% (15) | 65.00% (4) |
| Ramp | 42.00% (24) | 47.00% (22) | 47.00% (24) | 43.50% (21) | 49.50% (27) | 49.50% (15) |
| Tempo | 55.00% (16) | 56.00% (16) | 63.00% (18) | 57.00% (18) | 68.00% (20) | 68.50% (11) |

## What was tested

The [native baseline](../../../native/baseline/README.md) pilots either seat using only the acting player's observation. It uses RustMage's general smoke policy for decisions outside the new rules. Every stage uses the same priority retry guard. The starting reference is the policy used in Servo's native decision-fork audit. Hartford's Python baseline has ten deck profiles, so there is no head-to-head result against Hartford on this panel.

We took 300 distinct main decks with 1,495 card identities from 282 families in the December 25 family catalog. RustMage accepted all 13,234 lists under Constructed rules. We excluded eight unclassified lists before scheduling. The sample has 50 lists each from aggro, combo, control, midrange, ramp and tempo. Each of the 15 cross-archetype combinations appears in ten deals. The benchmark measures play across varied decks. We did not check overlap with checkpoint training data.

A deal fixes a seed and two main decks. In four games the candidate gets each deck on the play and on the draw. Every comparison uses the same 150 deals. Wins score 1 and losses score 0. Draws and unfinished games each score 0.5. Intervals are the 2.5th and 97.5th percentiles of 5,000 resamples of whole deals with replacement. They describe individual comparisons, without correction for testing multiple stages. The longer run repeats the final comparison on the same deals and adds no independent samples.

The runner used 48 workers. The first five comparisons allow four CPU seconds per game. A separate run allows twelve for the full agent against smoke. The runner also stops after 40 turns, 2,000 actions, or 120 actions within one turn and step. A timed-out child contributes no partial action counts. The game records preserve every scheduled start and distinguish a failure from a draw. Results can change near the CPU cutoff, especially on different machines. The complete-deal check preserves seat and starter balance but favors matchups that finish quickly.

## Reproduction

Use [the build instructions](../../../native/baseline/README.md#test-and-benchmark) and the saved [schedule](run/schedule.json). No access to the training catalog is needed. From the Servo root, run

```sh
native/baseline/run.sh docs/benchmarks/baseline-v2-2026-12-27/run/schedule.json \
    four-seconds --replay --workers 48 --cpu-seconds 4
native/baseline/run.sh docs/benchmarks/baseline-v2-2026-12-27/run/schedule.json \
    twelve-seconds --replay --stage combined --workers 48 --cpu-seconds 12
python3 native/baseline/audit.py four-seconds
python3 native/baseline/audit.py twelve-seconds
```

The original run sampled with `--seed 42 --pairs 150`. The [primary results](run/result.json) and [longer run](longer/result.json) include raw counts by archetype. The [primary game log](run/games.jsonl) and [longer game log](longer/games.jsonl) support an independent audit. The two schedules are byte-identical.

| Item | Revision or SHA-256 |
| --- | --- |
| Measured Servo source | `37a7e6d7755541781737bf4b2b807712a558bc47` |
| RustMage, observation schema 256 | `1173617a224103d24183beb5d192e80a634cf137` |
| Family catalog | `e18ddcbc2ec63ff9f393b26ec3afdfee970ae8a2e1eee1b8a6a398edd3b828c4` |
| Schedule | `85e33f8408ad60bb922c81a0603b74d90b4b2f066886732ad1a928df8b64c4d8` |
| Release binary, rustc 1.98.0 | `1085f67c4604ec004939bce69ec075439bd1ebd79fd32f65e8c6bbffcfcbb41d` |
