# Faster Verda lease owner

Use this owner for the increased parallelism phase of the unified RL study.
It can run one to five 96-vCPU Spot hosts. Five consume 480 vCPUs, within
the historical 512-vCPU allowance enforced by the existing fleet client.
A listed machine type does not guarantee that five machines are available.

The owner keeps the same study ledger and the existing recovery safeguards.
It removes the study's $20 admission cap. There are no deposits, automatic
top-ups or new credentials. The controller requires enough prepaid funds to
cover the requested wave plus 600 seconds of teardown and $0.10 of margin.
It accounts conservatively for unsettled charges using prior rental durations
and observed account drawdown. Missing estimates and unexpected prices prevent
new orders. Actual charges may differ if provider billing lags or teardown is
delayed.

## Offline build and verification

Run `servo/scripts/unified/rl/lease_fast/build.sh` from the checkout root.
The tests use a private ledger, isolated fake CLI and simulated disk service.
The production build is pinned to the existing study ledger. It installs at
`outputs/servo-unified-rl-100k-20261227/lease-fast/lease` and leaves the original
binary and its manifest intact.

## One-time handover

Let the original supervisor finish and stop before migration. If an old lease
is still pending, use the **old** controller's recovery command and verify its
last wave receipts. Wait for an idle account. From the checkout root:

```bash
export VERDA="$PWD/servo/.local/verda-cli/verda"
study="$PWD/outputs/servo-unified-rl-100k-20261227"
ledger="$study/ledger"
owner="$study/lease-fast/lease"
(cd "$study/lease-fast" && sha256sum --check SHA256SUMS)
"$owner" status "$ledger"
"$owner" migrate "$ledger"
"$owner" status "$ledger"
```

Migration uses the shared directory lock and refuses a pending wave or any
active compute, storage or hourly charge. It snapshots the pre-migration
ledger byte-for-byte as `ledger-v1.json`, then atomically commits version 2
with `cap_usd: null` and `funding: "prepaid"`. Existing costs, wave count, last
wave ID and every wave directory remain in place. Repeating the migration
safely checks the backup. The original owner refuses version 2.

## Operating the fleet

Use the new executable for every subsequent command, including the service's
`ExecStopPost`. The paid interface is
`lease run ABS_LEDGER HOST_COUNT SECONDS balance python3 -Bu ABS_DRIVER [ARGS...]`.
The time budget ranges from 180 to 10,800 seconds and includes provisioning.
The existing `WORKERS`, `LEASE_DEADLINE`, `LEASE_HEARTBEAT` and `LEASE_JOURNAL`
contract remains in effect. Touch the heartbeat regularly while making
progress. A 600-second stale heartbeat, deadline, signal or `LEDGER/PAUSE`
cancels the local driver group. Allow ample service shutdown time for checks.

Once all assigned results from a host have been downloaded and verified,
the local driver can retire it by writing an exact hostname marker. Example
using a trusted entry from `WORKERS` after its final verified delivery:

```python
journal = Path(os.environ["LEASE_JOURNAL"])
host = worker["host"]
tmp = journal / ("retire-" + host + ".tmp")
tmp.write_text(host + "\\n")
tmp.replace(journal / ("retire-" + host))
```

Only a regular file for that host with a matching name is recognized. The
controller uses its own provider IDs and attachment checks. All outstanding
workers are released on driver exit, even without a marker. Deleted-disk
storage cleanup occurs once the entire fleet is idle. After an interruption,
`lease recover ABS_LEDGER` rechecks each journal and reconciles remaining
resources before any more orders. `lease status ABS_LEDGER` reads local state.
While active, subtract `active.reserved_usd` from `remaining_usd` for a
conservative estimate of uncommitted funds.
