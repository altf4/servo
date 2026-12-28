# Unified C on RustMage schema 271

The current Control is `belief-search-unified-c-100k-2026-12-28-s271`.
It runs round 125 on RustMage `633fba0b17e201a2cb7b6017e798de0bb4dbea29`.
The [runtime protocol](evaluation-protocol.json) identifies the engine,
checkpoint and original evaluation. The [installed manifest](base-model.json)
and [runtime checks](verified.json) record the verified build.

| Phase | Observation schema | What it identifies |
| --- | ---: | --- |
| PPO | 227 | Training data and optimizer state |
| [Paired evaluation](../../../docs/benchmarks/unified-c-2026-12-28/README.md) | 259 | The original three 20,000-game comparisons |
| Current deployment | 271 | The engine used for new games |

The rules engine supplies the schema constant. The runner checks its version
at compile time and validates the matching model receipt at load time.
The [policy adapter](policy.patch) maps new decisions onto the trained
feature vocabulary and applies the original legal action to the game.
The legacy codec still uses its own internal feature layout. New cards
without learned identities use the existing fallback. The checkpoint,
calibration and search settings are unchanged.

## Use the installed player

Use the [Control example](../../../native/belief-search/README.md#play-against-control)
for full-search games. The program and codec are under the selected
registry entry's `bin` directory. Keep an experiment pinned to the resolved
entry once started. Use the matching schema 259 runner for historical replay.

Run these commands from the Servo checkout on the laptop. They require the
installed releases. The remote check uses the existing Raytracer SSH alias.

```sh
python3 -B scripts/unified/current/manage.py active
python3 -B scripts/unified/current/manage.py remote-active
```

## Build and installation

The [source reconstruction instructions](../pins/README.md) describe
the required checkout layout, Linux runtime and local artifacts. The
[build](build.sh) stages the schema 259 runner, checks the original hashes,
then applies the engine, observation and policy changes in private storage.
It uses the RustMage guard and a disposable Cargo target. For an alternative
checkout layout set `RUSTMAGE_GIT` and `RUNTIME` to absolute paths.

Only run the following in a registry with the previous player selected
and **no existing schema 271 entry**. The commands create an inactive
release and verify it before either alias changes. Use fresh output storage.

```sh
D=scripts/unified/current
OUT="$PWD/../outputs/servo-unified-s271-rebuild"
bash "$D/build.sh" "$OUT"
python3 -B ../../rustmage/scripts/resource_guard.py -- \
  python3 -B "$D/manage.py" install --build "$OUT"
python3 -B "$D/manage.py" verify
python3 -B "$D/manage.py" remote-install
python3 -B "$D/manage.py" remote-verify
```

Installation verifies the previous inventory, compares all weights and
training files, checks the neural probes, rejects mixed engine receipts,
and exercises both seats. Raytracer replays four recorded schema 271
games using the transferred binary. Local archive files, checkpoints and
binaries stay outside Git.

For verified entries, `remote-select` and `select` switch the Raytracer and
local aliases respectively. The corresponding `remote-rollback` and
`rollback` actions restore the original round 125 release on schema 259.
Each registry locks its own directory, validates the previous entry
and reverts a failed switch. The two hosts operate independently.
