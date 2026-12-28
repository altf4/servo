# Servo

<a href="https://scryfall.com/card/tkld/4/servo">
  <img align="right" width="136" src="docs/images/servo-token.jpg"
       alt="A golden Servo drawing a ribbon of light, from Kaladesh token #4"
       title="Servo · Kaladesh #4 · Art by Igor Kieryluk · © 2016 Wizards of the Coast">
</a>

Servo is an experimental AI player for *Magic: The Gathering*.
The same bot plays a wide range of Standard decks, from aggressive decks
that try to win in a few turns to control decks built for a long game.

Servo’s [current Control player](scripts/unified/current/README.md)
learned from human games and then from self-play. It uses one neural network
with three heads to propose moves, predict hidden cards and estimate its chance
of winning. The heads share a game-state encoder, and each feeds it only
the information available for its task.

## Should it attack?

The opponent has no creatures on the battlefield. Attacking looks like free
damage. But the opponent has mana available and cards in hand. They might
cast a creature during combat and block. Even if the attack gets through,
the attacker might be needed on defense next turn.

Suppose the policy head proposes attacking. The belief head uses clues
like the lands the opponent has played and the spells they’ve cast to
estimate what might be in their deck and hand. It can only use information
available to the player.

The bot then uses [RustMage](https://github.com/altf4/rustmage), a Magic
rules engine, to [look ahead](native/belief-search/src/planner.rs). It tries
attacking and holding back against the same set of plausible hands and draw
orders. After a few moves in each simulation, the value head estimates
the chance of winning from the resulting position. Servo sticks with the
attack unless holding back has a clear advantage on average.

## The software behind the games

The [Python library](src/servo/) gives scripted and learned
players a common way to see the game and choose legal actions across Magic
Online, XMage, and RustMage. The [Rust search player](native/belief-search/)
uses RustMage for the simulations and games described here. The
[unified learner](scripts/unified/rl/learner.py) trains all three heads.
See the [paired evaluation](docs/benchmarks/unified-c-2026-12-28/) for the
original comparison on schema 259. New games use RustMage schema 271.

The [deterministic baseline](native/baseline/) plays both sides of a
RustMage matchup using the cards each player can see. Its
[300-deck benchmark](docs/benchmarks/baseline-v2-2026-12-27/) measures
how combat, mana and spell decisions affect game results.

## Python setup

From the repository root, run `python3 -m pip install -e .` and use
`import servo`. Project-specific environment variables now use the
`SERVO_` prefix. If you use [native playback](benchmarks/direct-standard/README.md),
rebuild the libraries so their filenames match the Python loaders.
