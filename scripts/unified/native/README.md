# Native data for the shared encoder study

## Human priorities

The current imitation run uses only recorded human games. [human.py](human.py) reads the original indexed Arena observations and joins the [outcome extraction](../human_outcomes.py) by zero-based capture and response index. It verifies the refreshed printing map, encoder vocabulary, static traits, archive, ledger and label receipts. It reads only the static traits table from the weight file. The target is the recording player's final outcome for that game.

Each game contributes up to 16 distinct pre-action priorities, evenly spaced in response order. The sampler requires an active two-player game, a complete recording-seat snapshot and matching server prompt, and a valid terminal label strictly after the response. Rejections, rewinds and incomplete positions remain outside the training rows. Selection uses the availability of a verified label and never its sign.

The recording player occupies row zero. Both players have public life, mana and zone totals, public battlefield and stack features, and the same card vocabularies as the native player. Only the observer's own hand supplies identities. The opposing hand contributes its count and the missing-hand bit when nonempty. This conservative rule also masks revealed opposing cards. Live power, toughness, keywords, counters, blocks, damage and summoning sickness come from the observation. The archive does not supply per-turn spell and life-loss totals. Those two channels stay zero. Land entries count battlefield lands marked as entering this turn, so a land already gone can be missed. Unmapped cards contribute no invented identity.

The output has one batch per 1,024 captures. In each batch, `packed/info.npy` columns are capture index, response index, zero-based recording seat, full-hand flag (always zero), split (0 training, 8 development, 9 test) and score (+1, 0 or −1). The `x`, `ids` and `counts` arrays reconstruct the 192 features per seat in [value.Shard](../value.py), including three 16-channel learned identity sums per seat. All normalization statistics use training positions only.

For reproduction on the archive host, use the outcome extractor first. Then submit the pilot, inspect its sealed receipt and submit the full projection. The audit waits for the projection to finish, recomputes the label join, checks the connected-match split, masks, counters, normalizer and hashes, and returns only small receipts.

```bash
S=servo/scripts/unified/native
bash "$S/human.sh" pilot
# After successful pilot verification
bash "$S/human.sh" all
bash "$S/audit-human.sh" outputs/new-human-value-receipts
```

The local [fixture checks](human_test.py) use archived priorities and perturb hidden hands and outcomes to verify feature isolation. The sections below document the earlier simulator proposal for provenance. None of its generated examples enter the human comparison.

## Earlier native collection proposal

For the [human imitation experiment](../README.md), use the player build only for inference on archived examples. [human.py](human.py) constructs the visible positions and [human_audit.py](human_audit.py) checks them. The simulated batches and direct gameplay panels documented below are outside the current experiment.

The collector and paired runner use the [December 25 search profile](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/docs/benchmarks/unified-c-2026-12-28/evaluation-protocol.json) and the schema-227 engine. The build reconstructs Servo `aeedeb143b9c6443be6955a72026b8a6025e22fc`, applies the frozen release patches, verifies its source inventory, then adds the signed trace and experimental sources in private scratch. No installed release or working engine is edited. Builds and smoke checks run under RustMage's resource guard. Use a fresh output folder for each invocation.

Run from the workspace root on Linux with the archived codec, RustMage checkout and local Cargo cache.

```bash
S=servo/scripts/unified/native
CONTROL="$PWD/replays/numpy/base-models/belief-search-unified-2026-12-25"
OUT="$PWD/outputs/new-native-run"
bash "$S/build.sh" "$OUT/warmup" warmup
bash "$S/smoke.sh" warmup "$OUT/warmup" "$OUT/check-warmup"
bash "$S/build.sh" "$OUT/player" player
bash "$S/smoke.sh" player "$OUT/player" "$OUT/check-player"
export LD_LIBRARY_PATH="$CONTROL/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The smoke checks export synthetic parameters from static metadata into disposable directories. They validate the serialized training records, observer samples and value packing. The warmup check repeats a batch at different worker counts. The player check also verifies separate and shared graph predictions at identical initial weights, reads signed PPO tapes and plays two deals for every direct pairing in each mode. These fixtures supply no training or evaluation records.

## Batches

```text
belief-search rl unified-batch CONTROL MODEL NEW_BATCH warmup|ppo WORKERS GAMES ROUND DOMAIN
```

Use 48 workers and 1,000 games per production invocation. For warmup, repeat rounds 1–60 with the same domain and disposable generator. The [driver](../collect.py) handles batch sealing and restart. Warmup plays exactly the requested starts. It keeps both observer histories through automatic payments and each seat's own choices, skips PPO factors and signed baseline evaluation, and never plans moves. Only natural finishes produce labels.

For PPO, run each model with its own frozen checkpoint and the same round and domain. Both seats plan under the verified profile. The scheduler alternates both starters for a fixed pair of decks and a common deal seed. A failed pair is replaced by the next reserve pair from its own split, in schedule order. Its outcomes stay in the audit. A round accepts 800 training, 100 development and 100 held-out games. Keep both holdout splits out of the optimizer. The seeds for warmup, PPO, planner, policy and value sampling use separate streams.

- `protocol.json` pins the model files, settings, source hashes, binary, catalog and schedule. `schedule.json` includes the ordered reserves where applicable.
- `starts.jsonl` covers every start, including failures and rejected companions. `summary.json` counts work across starts and labels across accepted games. Only `batch.json` lists the admitted games. The batch is published last.
- Append `.belief`, `.views` or `.ppo` to a game's absolute `path`. Each file has a recorded length and SHA-256. The `reward` is +1 for a seat-zero win, −1 for a loss and 0 for a draw.
- The [belief shard](../../../native/belief-search/src/belief_data.rs) keeps its JSON schema. Non-null entries of the ten-slot `belief_revisions` array identify its rows in order. Each seat has five slots for turns 1–3, 4–7, 8–11, later turns and concealed objects. The game receipt also records observer event counts and any unsupported history.
- The [value records](../views.rs) are concatenated without a header. Per game, preserve up to 72 visible decision rows and 72 complete-hand positions. Visible rows reserve half the budget for nonpriority prompts and transfer unused places. The full-hand reservoir uses the original priority boundary and duplicate rule. Its inputs stay in the training host.
- PPO games additionally use the [BSPPO002 format](../../../native/belief-search/src/trace_rl.rs) with gzip compression. Likelihoods refer to the sampled proposal, including when search changed the move. The signed value uses the original acting observation.

## Direct panels

```text
belief-search rl unified-match CONTROL A B NEW_PANEL policy|search WORKERS DEALS SEED
belief-search rl unified-round-robin CONTROL A B C NEW_PANEL policy|search WORKERS DEALS SEED
```

Use a fresh seed for each panel, explicitly separate from the batch domains. Both participants use identical settings, with sampled proposals at temperature 0.5. Every deal crosses both seat assignments and both starters. The round robin interleaves CB, CA and BA, retaining all games including unfinished starts. Each output directory contains a protocol, schedule, `games.jsonl` and `result.json`. Join game records by index, since completion order varies. The first model in the pair supplies the score perspective. Durations in the per-pair summaries span the shared panel. Use `complete.json` for aggregate throughput.

## Inference CPU diagnostic

The separate `profile` build instruments a private copy of the player. Keep using the regular player for training, playing strength and throughput. Each diagnostic game keeps all CPU samples. Choose a small number of fresh deals and pass all earlier training schedule directories to the reporter. Use the same checkpoint round, worker count and search budget for every arm.

```bash
bash "$S/build.sh" "$OUT/profile" profile
bash "$S/smoke.sh" profile "$OUT/profile" "$OUT/check-profile" "$OUT/check-player"
"$OUT/profile/belief-search" rl unified-round-robin \
  "$CONTROL" "$A" "$B" "$C" "$OUT/timing" search "$WORKERS" "$DEALS" "$FRESH_SEED"
python3 -B "$S/timing.py" "$OUT/timing" "$OUT/timing.json" \
  --control "$CONTROL" --round "$ROUND" --workers "$WORKERS" --deals "$DEALS" \
  --training-schedule "$WARMUP" --training-schedule "$PPO"
```

The profile smoke check compares every synthetic search game's outcome, action transcript and future draw digest to the regular player's smoke receipt. The reporter reruns the panel checks, including verifying all four seat and starter combinations, the release configuration, common schedules and training seed disjointness.

Each arm gets counts, total thread CPU nanoseconds, mean microseconds per call and input row, and nearest-rank p50 and p95 microseconds per nonempty call. Samples include both seats. During rollouts, both players' simulations belong to the model planning the move. The measurements use Linux `CLOCK_THREAD_CPUTIME_ID` for single-threaded synchronous search. The `search` series includes failed attempts, nested timings and measurement overhead. Treat it separately from component totals. Different trajectories can lead to different numbers of rows per batch even at equal budgets.

| Series | Work included |
|---|---|
| `policy_encode` | Form one policy feature record after memoization |
| `actor` | Evaluate one live or rollout batch, excluding cache hits |
| `belief_read` | Update event memory and encode public board and evidence |
| `deck_predict` | Forecast the constrained deck distribution |
| `world_draw` | Sample one hidden allocation, including hand and slot scoring |
| `value_encode` | Project both seat views at one search leaf |
| `value` | Score a branch batch with the sampled-world value head |
| `search` | One accepted search attempt, from eligibility to decision |

The visible PPO baseline is a training-only call and is absent from this gameplay diagnostic. For latency experienced by a player, use the regular panel's wall-clock percentiles.
