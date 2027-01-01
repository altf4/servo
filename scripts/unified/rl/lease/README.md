# Verda Spot lifecycle for the 100k RL study

The controller runs on the trusted laptop. One ledger covers all pilots,
training, interrupted attempts and evaluations of this study. The original controller capped estimated spend at **$20 across all waves**. This is an admission limit on estimated
cost. Billing can settle late. A machine or network outage that prevents
deletion can incur extra cost.

## Offline build

From the checkout root, run `servo/scripts/unified/rl/lease/build.sh`.
It copies the existing search-fleet Verda and disk clients unchanged, uses
the locked dependencies offline through RustMage's build guard and verifies
scratch cleanup. The simulated CLI and disk service run with private test
files, their own fake profile, a restricted PATH and a separate compiled-in
ledger path. The installed binary accepts only the experiment's ledger path.

## Local lifecycle

Set these paths from the checkout root for every invocation, including
systemd recovery.

```bash
export VERDA="$PWD/servo/.local/verda-cli/verda"
study="$PWD/outputs/servo-unified-rl-100k-20261227"
controller="$study/lease/lease"
ledger="$study/ledger"
(cd "$study/lease" && sha256sum --check SHA256SUMS)
"$controller" status "$ledger"
```

`status` reads the local ledger without contacting the provider. While
`active` is non-null, the displayed `remaining_usd` is the headroom before
the current wave's `active.reserved_usd`. The controller refuses overlapping
runs and refuses to place new orders until prior cleanup is verified.

The only paid interface is
`lease run ABS_LEDGER HOST_COUNT SECONDS 20 python3 -Bu ABS_DRIVER [ARG...]`.
The count can be 1–5 of the 96-vCPU Spot type. The duration is 180–10,800 s,
including provisioning, and starts immediately before the orders. Cost
admission includes another 600 s for shutdown. Choose shorter waves when
headroom no longer covers a full wave. The controller debits the greater of
cumulative rental estimates and observed account drawdown, retaining a
floor of 10% of the initial balance. Top-ups never restore the study cap.
Prices and stock are checked before every wave. All machines are released
when the driver exits, including nonzero exits.

The local Python driver receives a JSON array in `WORKERS` with `host`,
`ip` and `cpus` for each host. It also receives the wave directory
`LEASE_JOURNAL`, Unix timestamp `LEASE_DEADLINE` and the already-created
path `LEASE_HEARTBEAT`. Touch that file at least every 120 seconds while
making progress. A 600-second stale heartbeat, the deadline, SIGINT, SIGHUP,
SIGTERM or the presence of `LEDGER/PAUSE` cancels the driver process group.
The driver gets 10 seconds to exit after SIGTERM. Exit cleanly before the
deadline, return control for long pauses and keep pending work on the
trusted host. Never copy the ledger or any credentials to a worker.

Run under a persistent service with the absolute Verda CLI path in its
environment. Use `KillMode=mixed` and allow at least 15 minutes for shutdown.
Use `lease recover ABS_LEDGER` as `ExecStopPost` after the controller exits
and before resuming interrupted work. Recovery rechecks only this ledger's
active wave. It never places orders. If recovery fails, leave the pause
marker in place, inspect the wave receipts and retry recovery once network
connectivity returns. Confirm `active` is null and check the last wave's
`after.json`, `disks.json` (when OS disks were bound), and `result.json`.
Receipts contain estimates from order through verified release. A successful
cleanup receipt can accompany an unsuccessful driver exit.
