# Control throughput on Verda

Each full pass plays **2,500 games** on one Linux machine. Both seats use
the same frozen player. The default local registry now selects
[Unified C, round 125 on schema 271](../../unified/current/evaluation-protocol.json).
The benchmark measures throughput and checks reproducibility. For an
estimate of playing strength, use a head-to-head against another agent.

The schedule crosses 625 deals with both seat assignments and both
starting players. The seed is `202612180625`. [The verifier](report.py)
checks the schedule digest, game receipts, model hashes and engine version.
The 48-worker and 96-worker passes replay the same games. Treat each as a
timing observation on one schedule.

## Prepare the archive

Run these commands from the checkout with a complete local installation.
The packer resolves `../replays/numpy/base-models/control` once. Set
`CONTROL` to an absolute release path for a different registry.

```bash
export OUT="$PWD/../outputs/verda-control-unified-c-100k-20261228-s271"
scripts/search/verda/prepare.sh
```

This step uses local resources only. It verifies the installed files,
checks the identity returned by the loader, runs the engine fixtures and
writes `control-2500.tar.gz` and its checksum. The archive contains only
the runner, codec, source hashes, inference assets, configurations and
benchmark scripts. Training data and optimizer state stay on the host.

The current Control uses the installed `bin/belief-search` runner for
RustMage schema 271 at `633fba0b17e2`. Its round 125 weights and search
settings are unchanged. It uses the actor weights with `assets/graph.json` for the
reader and value projections. `outcome-v1/sampled.json` supplies the scale
and temperature. Both seats use focused search from turn three with six
worlds, up to six candidates, depth eight and a 0.04 switch margin.

For a historical comparison, use a separate `OUT` directory. To reproduce
the [original schema 259 setup](../../../docs/benchmarks/unified-c-2026-12-28/evaluation-protocol.json),
point `CONTROL` to `belief-search-unified-c-100k-2026-12-28` in the registry.
That release uses its own installed runner at `ac30fb27408a`. The two
December 25 releases also use their own installed binaries. The December
17 and 18 releases use the [staged engine build](../../../native/belief-search/README.md#build)
and offline Cargo cache, with optional `RUNTIME` and `RUSTMAGE_GIT` paths.
The December 17, 18 and 25 players use schema 227. The verifier checks each
release against its exact protocol and engine revision, and rejects mixed
releases in a timing comparison.

## Run on an existing machine

Use an x86-64-v3 Linux host with Python 3.10 or newer. Keep the same
`OUT` for all commands and replace `root@HOST` with the SSH destination.
The first command uploads the archive and starts a four-game smoke check.
Fetch after status shows exit code zero.

```bash
worker=scripts/search/verda/remote.sh
"$worker" smoke root@HOST smoke01
"$worker" status root@HOST smoke01
"$worker" fetch root@HOST smoke01
```

For one full pass, replace `smoke` with `start48` or `start96` and use a fresh
run name. The `compare` action runs both passes in sequence on a machine
with at least 96 visible CPUs. Only verified passes can be fetched. On Spot,
fetch each completed pass promptly and restart an interrupted pass under a
new run name. The launcher leaves instance and volume management to the
operator.

Inspect a completed comparison with the following command, substituting
the run name for `comparison01`.

```bash
results="$OUT/runs/comparison01"
python3 scripts/search/verda/report.py "$results/w48" "$results/w96"
```

Compare natural completions per minute alongside timeouts, engine failures,
memory and both seats' search overrides. A higher rate of scheduled games
can reflect early failures. Each game's watchdog is 480 seconds.
