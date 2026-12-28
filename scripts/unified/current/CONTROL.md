# Control · Unified C round 125, schema 271

This is the December 28 unified player running on RustMage commit
`633fba0b17e201a2cb7b6017e798de0bb4dbea29`. It consumes schema 271 observations.
The policy, belief reader and value head share the same weights as the previous
Control. The search settings, calibration, training state and deck catalog are
unchanged. Previously unseen card identities use the trained vocabulary's
fallback representation.

Use the installed `bin/belief-search` with this directory as `control_opponent`.
Resolve the registry alias once when starting a comparison. Keep the matching
`bin/libpatchwork_replay_converter.so` on the library path. Check the release with
`sha256sum -c --quiet SHA256SUMS` and `bin/belief-search verify-control .`.

Training used schema 227. The original 20,000-game head-to-head used schema 259.
Its 52.705% score belongs to that engine and is preserved in the previous
release. See `verify/verified.json` for this runner's compatibility checks.
Use the previous release and its runner for historical replay.
