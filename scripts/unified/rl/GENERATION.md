# Distributed unified C game collection

The [worker](shards.py) calls the same [native player](../native/README.md) in every logical shard. Its binary hash is `b36a7d11772be99000b1114d809d31d4fd1a588cd3d4a1b712047075abf3b1fb`. Worker code needs only the Python standard library. The trusted [merger](merge.py) also uses NumPy, [assets.py](../assets.py) and [pack.py](../pack.py).

The experiment fixes the root domain, round, mode, shard count and sample budget. Each logical shard receives a deterministic separate random stream. Running shard 1 on another machine or retrying it with the same checkpoint preserves its schedule. Changing the logical shard count changes the streams. Within each shard the native planner seed, policy seeds, start indices and transcripts remain intact. The aggregate records the native index and shard alongside its global game index. Worker timings and paths can vary.

## Schedule

| Stage | Shard | Global primary starts | Global reserve starts | Native round |
|---|---:|---:|---:|---:|
| Warmup | 0 | 0–499 | none | 1 |
| Warmup | 1 | 500–999 | none | 1 |
| PPO | 0 | 0–479 | 1,000–1,239 | learner round |
| PPO | 1 | 480–999 | 1,240–1,499 | learner round |

Round zero uses the C imitation policy in both seats. It records signed outcomes, belief labels, visible positions and complete-hand positions for naturally completed games. It never invokes the planner or writes PPO decisions. Each PPO round uses the previous frozen checkpoint in both seats, starting with the value-adapted round-zero model. Both seats use the frozen Control search profile. Every native seat proposes sampled moves at temperature 0.5. The original proposal likelihood and pre-action visible baseline stay in the signed `BSPPO002` tape, including when search overrides a move.

The paired PPO starts share one deal and alternate starter. Both starts must finish naturally for either to enter the learner. Each failed pair takes the next reserved pair from the same split in the same logical shard, in wave order. A failed replacement follows the same rule. The native worker rejects exhaustion and excessive failures. Warmup keeps each natural finish with no replacement. Each group of 20 consecutive start indices holds precisely two starts from each split. This alignment explains the 480/520 PPO division. Each accepted PPO round has 800 training games, 100 development games and 100 test games.

## Interfaces

```text
python3 -B shards.py MODE PLAYER CONTROL MODEL NEW_OUT ROUND DOMAIN SHARDS SHARD WORKERS TOTAL [OPPONENT]
python3 -B merge.py MODE PLAYER CONTROL MODEL NEW_OUT ROUND DOMAIN SHARDS INBOX TOTAL [OPPONENT]
```

Use `warmup` or `ppo` for self-play, with TOTAL counting starts or accepted games respectively. Evaluation uses `policy` or `search` and requires OPPONENT. Its TOTAL counts deals. Each deal contributes four starts across both seats and both starters. Every start counts, including unfinished games. The candidate is the first player. Wins score 1, losses 0, and draws and unfinished games ½. The merged score interval uses 5,000 whole-deal resamples at seed 42. The results include complete-deal and worst/best unfinished sensitivities.

Pass the native output directories to the receiver as `INBOX/0`, `INBOX/1`, etc. For transfer, archive just the native filenames in `BATCH_FILES` plus `games`, or `MATCH_FILES` for evaluation. [unpack](shards.py) accepts bounded regular files from gzip tar archives. Protocol paths from workers never select local files.

The merger verifies each model manifest, sampled value, binary and source receipt. It reconstructs the complete schedule from the catalog, checks starter and split membership, replays reserve admission and verifies the compressed tape hashes and signed PPO header. The learner separately checks policy replay and fitting splits. Original per-shard metadata stays under `original/<shard>`. Aggregate `starts.jsonl` records every start. Only admitted games enter `batch.json` and `packed.json`. A complete directory, including `merged.json`, appears in a single rename. Aggregate native durations sum the individual workers' shard runtimes. Use coordinator timestamps for end-to-end wall time when shards overlap.

## Read-only diagnostics

Run `python3 -B diagnostics.py AUDIT_DIR [AUDIT_DIR ...]` on the receiver's merged audit folders. It needs only the standard library and prints one JSON record per directory. It checks each original receipt against `merged.json`, verifies admission, and checks replacement counts by shard and split. Every pair contributes two starts. The `primary` and `replacements` sections count unsuccessful games by reason, failed pairs, and naturally finished games set aside because their partner failed.

Each planner section counts attempts, completions, overrides and errors. The native engine stores per-seat diagnostics only when a game finishes naturally. `planner_finished` covers all such games, including discarded partners. `planner_accepted` covers all admitted games and `planner_fitting` covers splits 0–7 among them. `errors` counts individual fallback decisions. `games_by_error` counts each affected game once for each distinct cause. A single game can appear under multiple causes.

## Local smoke

[shards_test.sh](shards_test.sh) takes one fresh receipt directory. It checks production seed uniqueness, reserve waves, archive handling, tape corruption, two 20-game warmup shards, two 20-game PPO shards, the disposable CPU learner and paired native evaluation. The test uses domain 2026122700. Production uses 2026122742. The guarded scratch directory owns all test checkpoints and tapes and is removed after the final worker.
