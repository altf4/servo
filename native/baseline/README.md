# Servo baseline v2

A deterministic RustMage opponent for testing Servo across Standard main decks.
It uses the acting player's observation and offered legal actions. It has no
deck profiles, learned weights, model calls or access to the host's deal seed.
See the [300-deck comparison](../../docs/benchmarks/baseline-v2-2026-12-27/README.md)
for results and limitations.

## Use as a seat

Link `servo-baseline` as a path dependency in a native evaluator built against
the same RustMage checkout. Keep a separate pilot per player and game.

```rust
use rustmage::{Action, Observation};
use servo_baseline::{BASELINE_V2, Pilot};

fn select(pilot: &mut Pilot, view: &Observation) -> Action {
    let i = pilot.select(BASELINE_V2, view);
    view.actions[i].clone()
}
```

The host checks the acting player and revision and submits the action.
A host that already owns priority recovery can call
`servo_baseline::choose(stage, view, filtered_menu)`. Its index belongs to
that exact nonempty menu. The host must supply the acting seat's view. The
benchmark uses `Pilot` on both seats. It passes after three identical attempts
or 24 non-pass priority actions in the same step to bound retry loops. This
can also cut short a legitimate repeated activation.

This crate runs independently of the frozen learner, model exports and
historical Hartford scripts. It does not change the evaluation opponent of
any existing checkpoint series. The first comparison uses RustMage's smoke
policy, which Servo also uses in the [decision-fork audit](../decision-forks/src/main.rs). The Python
[Hartford teacher](../../src/servo/baselines/hartford.py) requires one of ten
named deck profiles and cannot serve as the reference across this catalog.

## Stages

Each stage inherits the previous stage. Every unhandled decision uses
RustMage's observation-based smoke policy.

| Stage | New behavior |
| --- | --- |
| Smoke | Keep, play a land, cast, attack, block and pay using RustMage's deterministic defaults. |
| Defense | Score the damage from the entire attack. Spend blockers to avoid lethal, trade up, or prevent enough damage to justify the loss. |
| Combat | Compare whole attacks and the opponent's possible return attack. Plan how to divide damage between blockers. |
| Mana | Keep or mulligan the remaining hand, choose cards to put back and sequence land drops using visible colored costs and entry conditions. |
| Tactics | Time common spells and choose targets from typed effects, including different roles within one spell. Hold an unprofitable sweeper or save burn for a kill. |

The combat scorer uses current power, toughness, marked damage, evasion,
vigilance, lifelink, trample, deathtouch and strike order. A vanilla 2/2 is
worth 100 points. Life becomes more expensive below seven. The planner
recomputes after each declaration. Through five attackers it considers all
subsets. Above five it checks a bounded set including all-in, safe attacks
and holding one back. Defense greedily selects groups of up to three from at
most twelve available blockers per lane, with a budget of 512 evaluations.
The damage model tries lethal-first orders and respects prior assignments.
The actual offered actions determine legality.

These projections can miss unusual blocking restrictions, triggered effects,
combat tricks, attacks on nonplayers, and changes to continuous effects.
Mana estimates cover common lands and a two-turn horizon. They omit fetch
sequences, nonland mana and some conditional production. Target scoring
recognizes a subset of instructions. Numeric choices are restricted to the
representatives in the offered menu. There is no sideboarding.

Design references include [Forge's creature evaluator](https://github.com/Card-Forge/forge/blob/master/forge-ai/src/main/java/forge/ai/CreatureEvaluator.java),
[Gorge's combat and opening-hand policies](https://pkg.go.dev/github.com/adams-shaun/gorge/bots/botpolicy)
and [Magarena's target roles](https://github.com/magarena/magarena/wiki/AIMinimax#choosing-a-target).
The rules here operate directly on RustMage data.

## Test and benchmark

Use the same directory layout as `native/decision-forks`. The expected engine
is [RustMage 1173617a](https://github.com/altf4/rustmage/commit/1173617a224103d24183beb5d192e80a634cf137)
at `../../../../rustmage` relative to this crate, observation schema 256. The
build uses RustMage's resource guard. The script creates a private target,
waits for foreground commands and removes the target on exit. Use an output
directory that does not already exist and keep it outside the temporary job.

From the Servo root, run the tests alone or replay the published schedule.

```sh
native/baseline/run.sh
native/baseline/run.sh docs/benchmarks/baseline-v2-2026-12-27/run/schedule.json \
    replay-v2 --replay --workers 48 --cpu-seconds 4
python3 native/baseline/audit.py replay-v2
```

To sample new deals from an existing Servo family catalog, run

```sh
native/baseline/run.sh path/to/family-decks.json new-panel \
    --seed 42 --pairs 150 --workers 48 --cpu-seconds 4 --stage all
```

The catalog contains `families[].id` in `Archetype / Family` form. Each family
has `variants[]` with an `id` and `mainboard[]` entries containing `name` and
`quantity`. The runner checks each list under RustMage Constructed rules.
It reports invalid lists and sets aside the Unresolved group. It visits
families within an archetype before reusing one and rotates across pairs of
distinct archetypes. With six archetypes, a multiple of 15 deals gives exact
balance. Every deal fixes both lists and the seed and crosses candidate seat
with starting player for four games.

Choose `--stage defense`, `combat`, `mana` or `tactics` for one incremental
comparison. Use `combined` to compare the full candidate against smoke.
The default `all` runs all five. The optional Linux `--cpu-seconds` flag
uses util-linux `prlimit` to isolate each game and limit CPU time, including
expensive calls inside RustMage. Without it games run in process and a single
slow engine call can delay the panel. CPU-limited outcomes can vary by machine
and load. A game that hits the process limit has no partial step counters.

The report contains the exact decks and seeds in `schedule.json`, sorted
candidate outcomes in `games.jsonl`, and aggregate results in `result.json`.
Draws and unfinished games score half. The summary also counts unfinished
games as losses in a separate column and reports the score for completed
games. The percentile intervals resample whole four-game deals. The audit
also checks the score using only deals in which all four games finished.
