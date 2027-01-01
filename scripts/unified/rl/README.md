# Unified C reinforcement learning

## Defaults for new runs

Use [ppo.py](ppo.py) for each round, starting at round 000 in a new run directory.
The [PPO model](ppo_model.py) targets **4,096 decisions per minibatch**.
Every PPO round starts at **1.2e-5 for the policy and shared weights** and
**2.4e-4 for auxiliary weights**, four times the original rates.
Each of the two passes splits the shuffled decisions into nearly equal batches.
The reader histories and each value view are also covered once per pass.
Imitation, value-only warmup, proposal replay and KL evaluation retain their
original batch sizes.

The learner accepts one verified merged batch at a time. With the same runtime
and environment as [job.sh](job.sh), invoke it from the Servo checkout.

```bash
python3 -B scripts/unified/rl/ppo.py --imitation "$IMITATION" --run "$RUN" \
    --batch "$MERGED" --round "$ROUND" --domain "$DOMAIN" --player "$PLAYER" \
    --packed-sha "$(sha256sum "$MERGED/packed.json" | cut -d' ' -f1)"
```

New runs record version 3 and `rate_policy=static-per-round`. A rejected
pass restores weights and Adam state, halves both rates and retries. A cut
in the first pass carries through the second pass of the same round. The
receipt records the actual rates in `update.epochs` and each rejected attempt.
After both passes succeed, the learner restores only the two rate fields
before saving. The next round inherits the updated moments and step counts
at the original rates, including after a restart.

The same command routes saved runs to their original checksum-pinned drivers,
[version 1](learner.py) or [version 2](ppo_v2.py). Both keep any reduced
rates across rounds. Use [shards_test.sh](shards_test.sh) for a disposable
CPU integration check.

On Raytracer's RTX 4090, six PPO passes took 69.4 seconds at 4,096
and 197.8 seconds at 512. Including self-play, the two additional rounds
saved 3.3% of elapsed time. After three rounds, 4,096 scored 50.975% against
512 on 500 fresh deals (2,000 starts, 95% interval 49.50%–52.45%).
This comparison used one training seed. The December 27 receiver and fleet
below are tied to their existing study and its saved configuration.

## December 27 study

This is an experimental continuation of the [held-out imitation study](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/docs/benchmarks/unified-c-2026-12-28/README.md). It leaves the original C checkpoint, all other branches and the model registry untouched. It uses one seed, 42. All training runs on Raytracer. Only the inference model, frozen inference reference, engine, deck schedule inputs and generation code go to Verda.

## What counts as a training game

- Round 000 is separate. Sample both seats from the epoch-10 C policy for 1,000 starts, at temperature 0.5, without search. Fit only the value head on the fitting split for four passes. Include actual two-hand search positions as well as the visible positions. Keep the policy, common graph, identity table and reader frozen. Fit value temperature on development games. Require both views to beat the constant baseline on held-out outcomes before the first search round.
- Rounds 001–125 each start from the preceding committed export. Both seats search under the [December 25 reference](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/docs/benchmarks/unified-c-2026-12-28/evaluation-protocol.json) profile with sampled policy proposals at temperature 0.5. Each deal is played with both starters. An incomplete pair is replaced from the same split in the scheduled reserve order. Both seats' real decisions contribute. Private search branches never count as games.
- Each round retains 800 self-play games for fitting, 100 for development and 100 for holdout. The 125 rounds therefore target 100,000 PPO fitting games, plus 25,000 excluded games. Report actual starts separately. A round enters the count only after the learner publishes its checkpoint.
- The learner replays all recorded policy options before an update. It uses signed advantages, two PPO passes, concurrent value and reader losses, gradient clipping and a KL check against the collecting policy. A rejected pass restores parameters and Adam moments and halves the learning rate for the retry. A fresh Adam starts after round 000. The learner checks optimizer continuity between PPO rounds. Value calibration uses each new development split. Reader corrections stay at their imitation calibration.
- Holdout loss measures prediction quality under changing self-play distributions. A head-to-head result requires separate paired games. Never infer a win rate from self-play loss alone.

## Operation

The commands describe the original run from the workspace containing the Servo checkout. Verda launches rent paid machines. `outputs/servo-unified-rl-100k-20261227` holds local receipts, the frozen starting player and the cumulative Verda ledger. The corresponding directory under `~/benchmarks` on Raytracer contains the compressed input archives, merge audits, GPU telemetry and each published standalone player and optimizer state. The original imitation study is required on both hosts.

### Fleet change

The warmup and rounds 1–5 used [one machine](lease/README.md) with two game processes and a $20 admission limit. Starting with round 6, [the new controller](lease_fast/README.md) targets five 96-vCPU machines. Each runs five native processes with 40 scheduled games apiece, one with 20 workers and four with 19. The 25 groups reduce the risk of a cluster of engine failures exhausting the per-process allowance. The merged batch retains a separate 100-failure ceiling across the 1,000 primary games and their replacements. This changes the future deal streams because shard count enters the seed derivation. It preserves previously drawn deals, the learner and its optimizer, the train/development/holdout split, the pinned game rules, and the search profile. The initial protocol remains in plan.json. The new receiver records plan-v2.json separately.

The migration command runs only after the first controller has stopped and its last rental and disk have been released. It preserves the original ledger. Each subsequent admission checks the prepaid balance and accounts for teardown. No automatic top-ups are configured. Rounds 6 and 7 used the original lease controller while its replacement built. After migration each worker is released independently once its assigned archives are verified locally.

Starting with round 21, [fleet.py](fleet.py) caps each lease at two 96-vCPU machines. The dispatcher draws from one queue of 25 groups and starts a group only when its original 19 or 20 worker slots fit. Host assignment can vary with timing. The shard numbers, seeds, reserve order, worker counts, input model and learner stay fixed. The five hosts in the immutable plan-v2.json describe the original layout. The sum of 480 logical worker slots now runs in at most 192 concurrent game workers. See each lease's request.json and delivery receipts for the physical hosts. A retry orders one machine if all remaining groups fit on it. Run [fleet_test.py](fleet_test.py) to simulate partial deliveries and out-of-order completions.

### Raytracer CPU rollouts

From the round 42 restart, the [dispatcher](driver.py) reserves a missing group for Raytracer when at least two are available. Its CPU then draws from the same locked queue as the Spot machines, running one 19- or 20-worker group at a time. The restart retained 23 delivered groups and assigned group 5 to Raytracer and group 4 to one Spot machine. A full round uses up to two Spot machines and Raytracer. The original schedule, per-group seeds, model and optimizer are unchanged. The `generation` field in the frozen plan describes the earlier deployment. See each lease's `request.json` and each group's `host` field for actual assignments.

[Raytracer's CPU worker](ray_rollout.py) uses the receiver's frozen player and the preceding committed model. It checks the same payload and model hashes as the relay. Each group runs in a separate user service with CUDA hidden, an 8 GiB memory cap and a deadline bounded by the lease. Its log and cleanup result live under the remote batch directory in `servo-rl-cpu-wave-*`. Only the usual verified delivery receipt makes its archive eligible for training. The worker stops if its receiver exits. A collection pause also stops the active CPU unit through the coordinator.

### Starting and stopping

1. Verify the player and minibatch library against the imitation lock. Run the guarded [integration test](shards_test.sh) with a new output directory. Test checkpoints live only in private scratch. Build and test the current lease owner via [its instructions](lease_fast/README.md).
2. `bash servo/scripts/unified/rl/dispatch.sh gpu-NN` starts one receiver with a new numeric job suffix. Its systemd unit is `servo-unified-rl-100k-20261227`. Check the remote job log and status.json. The service verifies the frozen parent, waits for a full batch, trains in a fresh subprocess, then waits for the next one. It exits after 90 idle minutes. To test packaging without spending, use `bash servo/scripts/unified/rl/run.sh check 0 check-NN` with a fresh suffix.
3. The paid command is `bash servo/scripts/unified/rl/launch.sh wave-NN LAST`, using a fresh numeric suffix and an inclusive round from 6 to 125. It resumes from the receiver's first missing round. The estimate reserves ten minutes for teardown. Network or provider outages can delay release, so check the ledger after interruptions.
4. The local unit is `servo-unified-rl-verda-20261227`. Inspect each wave's log, service-result and stop.json. For an immediate collection stop, create the ledger's PAUSE file. The lease owner watches for it and tears down its orders. Use the receiver's separate PAUSE file on Raytracer to exit between updates. Verify there is no active lease, that disk reclamation succeeded, and that scratch cleanup was recorded. Resolve any interrupted transfer before a retry. Preserve the ledger across all restarts.

Starting at round 8, each complete compressed shard can reach Raytracer while other groups are still running. The lease owner releases each host independently after all its assigned shards are verified on the relay. From round 9, provisioning and staging the fixed package can overlap the preceding GPU update. Only a committed checkpoint unlocks the next generation step. The immutable setup archive has no candidate weights. Model files travel in a separate hash-verified archive. An interrupted SSH stream can resume downloading the same sealed data. The service never reuses a stale export. Game and training settings remain fixed. Use consecutive checkpoint timestamps for throughput because the phases overlap.

Shard assignments are fixed independently of completion order. [shards.py](shards.py) derives disjoint schedules. [repack.py](repack.py) checks that the transmitted PPO data reconstructs each original tape byte for byte. [merge.py](merge.py) reconstructs the native draws from the pinned deck catalog and verifies the reported starts, seats, splits, tape sizes and checksums. [receiver.py](receiver.py) keeps the compressed archives. [ppo.py](ppo.py) selects the learner for the saved run, which verifies the checkpoint and fitting data before training. [coordinator.py](coordinator.py) fetches a new inference export only after the previous round commits.
