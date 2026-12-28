# Promoting Unified C on schema 259

These are the original release instructions. Use the [schema 271 runner](../current/README.md) for new games.

The [December 28 release](../../../models/belief-search-unified-c-100k-20261228/README.md) packages the same round 125 export that played the December 25 Control over 20,000 starts. It preserves the old entry at its original path. No retraining, recalibration or new benchmark selection is part of the switch.

Resolve the registry's `control` alias once per comparison. Save the selected path and SHA-256 of `base-model.json`. Use the installed binary and its `libpatchwork_replay_converter.so`. This build has the shared policy graph, the reader and the value projection. A value-only runner cannot evaluate these weights correctly. The development tree has a different live search configuration. The archived binary preserves the settings used to compare the players.

See the [pinned native sources](../pins/README.md) for the source history and
required external inputs. The [published inventory](../../../docs/benchmarks/unified-c-2026-12-28/base-model.json)
identifies the exact installed release. A fresh build can differ in its
binary or bundled documentation and must retain its own inventory.

## Verification and rollback

Run from this directory on the laptop. These commands check inventory, the checkpoint, both native loaders and the active alias on each host.

```sh
bash run.sh active
bash run.sh remote-active
```

The two registries are independent. Each switch locks its local directory, verifies the expected starting alias, replaces a relative symlink atomically and checks that the selected runner can load it. The registry index follows the alias. If verification fails during selection, that registry restores its old link and index. To intentionally return both hosts to the December 25 player, run `bash run.sh remote-rollback` and `bash run.sh rollback`. Use `remote-select` and `select` to choose C again. All four older releases remain addressable through the C runner. Use each historical binary for exact replay of its original rules.

## Release inputs and checks

1. [receipt.py](receipt.py) binds the exported policy, graph and reader files, value scales, catalog, evaluation report and prior release. [check_panel.py](check_panel.py) audits the sealed 20,000 starts, seat assignments, training chain and seed separation. The original data are stored under the workspace's `outputs/servo-unified-vs-control-20261228` and `outputs/servo-unified-rl-100k-20261227`. Keep them unchanged.
2. `python3 -B receipt.py` and `bash run.sh bundle` reproduce the release receipt and the portable inference archive. The archive omits the optimizer, runner and training state. The byte-for-byte original PyTorch checkpoint from Raytracer's `~/benchmarks/servo-unified-rl-100k-20261227/training/round-125/state.pt` also belongs in the local output directory below. The exact digest in [receipt.py](receipt.py) is required.
3. Build from the pinned adapter and RustMage sources in fresh output storage. The script checks the source hashes against the evaluated player before applying the Control registration and replay check. It uses a private temporary Cargo target, the RustMage resource guard and verified cleanup.

```sh
out=../../../../outputs/servo-control-unified-c-20261228
bash build.sh "$out/build-01"
```

4. For a **fresh, inactive installation** use `bash run.sh install build-01`. This stages and verifies both the model and the matched runner. It tests rejection of altered assets, 132 neural outputs, deterministic replays of four recorded games with the reporting seat reversed, a self-play mirror, native fixtures and rollback. The training state is stored separately from the inference archive. Registry installation refuses to overwrite an existing version.
5. `bash run.sh remote-install` streams the sealed local tree to Raytracer, verifies it and replays the same four games before installing it under the immutable name. Check both copies with `bash run.sh verify` and `bash run.sh remote-verify`. Select only after both pass, then run the active checks above.

Keep the training study pinned to its original data and runtime. Its model lineage, PPO input checks and optimizer depend on those versions.
