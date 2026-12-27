//! Reach the plan's combat examples through RustMage's public game API.
use rustmage::{Action, Card, Config, DeckRules, Game, Observation, Outcome, Player, Step, Zone};
use servo_baseline::{Stage, choose};

fn deck(creature: Card) -> Vec<Card> {
    let land = match creature {
        Card::HillGiant => Card::Mountain,
        Card::GrizzlyBears | Card::LlanowarElves => Card::Forest,
        _ if creature.name() == "Relic Sloth" => {
            return [
                vec![Card::Mountain; 10],
                vec![Card::Plains; 10],
                vec![creature; 12],
            ]
            .concat();
        }
        _ => unreachable!(),
    };
    [vec![land; 16], vec![creature; 16]].concat()
}

fn creatures(view: &Observation, player: Player) -> usize {
    view.objects
        .iter()
        .filter(|o| o.zone == Zone::Battlefield && o.controller == player && o.card.is_creature())
        .count()
}

// Make single, unblocked attacks to reach the requested life totals, then
// stop before declaring the specified number of attackers versus blockers.
fn setup(
    offense: Player,
    attackers: (Card, usize),
    blockers: (Card, usize),
    life: [i128; 2],
) -> Game {
    let defense = offense.other();
    let mut decks = [Vec::new(), Vec::new()];
    decks[offense.index()] = deck(attackers.0);
    decks[defense.index()] = deck(blockers.0);
    let mut target = [20; 2];
    target[offense.index()] = life[0];
    target[defense.index()] = life[1];
    let mut game = Game::new(Config {
        decks,
        seed: 42,
        starting_player: offense,
        deck_rules: DeckRules::Freeform,
    })
    .unwrap();
    for _ in 0..1024 {
        let actor = game.actor().expect("game ended during setup");
        let view = game.observe(actor);
        let actions = &view.actions;
        let desired = if actor == offense {
            attackers.1
        } else {
            blockers.1
        };
        let action = if actions.contains(&Action::FinishAttackers) {
            let attacks = || {
                actions
                    .iter()
                    .filter(|a| matches!(a, Action::Attack { .. }))
            };
            let totals = view.players.each_ref().map(|p| p.life);
            if actor == offense
                && totals == target
                && attacks().count() == attackers.1
                && creatures(&view, defense) == blockers.1
            {
                return game;
            }
            let other = actor.other().index();
            if totals[other] > target[other] && view.attackers.is_empty() {
                attacks().next().cloned().unwrap_or(Action::FinishAttackers)
            } else {
                Action::FinishAttackers
            }
        } else if actions.contains(&Action::FinishBlockers) {
            Action::FinishBlockers
        } else if actions.contains(&Action::Pass) && creatures(&view, actor) == desired {
            Action::Pass
        } else {
            actions[rustmage::policy::smoke_index_from_observation(&view, actions)].clone()
        };
        game.apply(actor, action).unwrap();
    }
    panic!("did not reach the expected attack declaration");
}

fn submit(game: &mut Game, stage: Stage) -> Action {
    let actor = game.actor().unwrap();
    let view = game.observe(actor);
    let action = view.actions[choose(stage, &view, &view.actions)].clone();
    game.apply(actor, action.clone()).unwrap();
    action
}

// The policy must commit each attacker incrementally, then finish and pass
// priority to reach the actual opposing blocker menu.
fn attack(game: &mut Game, stage: Stage, count: usize) {
    for _ in 0..count {
        assert!(matches!(submit(game, stage), Action::Attack { .. }));
    }
    assert_eq!(submit(game, stage), Action::FinishAttackers);
    for _ in 0..2 {
        assert_eq!(submit(game, stage), Action::Pass);
    }
    assert_eq!(game.observe(game.actor().unwrap()).attackers.len(), count);
}

fn block_and_resolve(game: &mut Game, stage: Stage, count: usize) -> Observation {
    let defender = game.actor().unwrap();
    let view = game.observe(defender);
    assert!(view.actions.contains(&Action::FinishBlockers));
    for _ in 0..count {
        assert!(matches!(submit(game, stage), Action::Block { .. }));
    }
    assert_eq!(submit(game, stage), Action::FinishBlockers);
    for _ in 0..2 {
        assert_eq!(submit(game, stage), Action::Pass);
    }
    if count == 2 {
        // Assign exactly lethal to the first bear, leaving two for the second.
        assert!(matches!(
            submit(game, Stage::Combat),
            Action::AssignDamage { amount: 2, .. }
        ));
    }
    let result = game.observe(defender);
    assert_eq!(result.step, Step::CombatDamage);
    result
}

#[test]
fn chump_block_survives_two_attackers_neither_lethal_alone() {
    for offense in [Player::P0, Player::P1] {
        let mut game = setup(
            offense,
            (Card::HillGiant, 2),
            (Card::LlanowarElves, 1),
            [20, 5],
        );
        attack(&mut game, Stage::Smoke, 2);
        for stage in [Stage::Defense, Stage::Combat] {
            let result = block_and_resolve(&mut game.clone(), stage, 1);
            assert_eq!(result.outcome, None);
            assert_eq!(result.players[offense.other().index()].life, 2);
            assert_eq!(creatures(&result, offense.other()), 0);
            assert_eq!(creatures(&result, offense), 2);
        }
    }
}

#[test]
fn both_bears_attack_for_lethal_even_though_one_dies() {
    for offense in [Player::P0, Player::P1] {
        let mut game = setup(
            offense,
            (Card::GrizzlyBears, 2),
            (Card::HillGiant, 1),
            [20, 2],
        );
        attack(&mut game, Stage::Combat, 2);
        let result = block_and_resolve(&mut game, Stage::Smoke, 1);
        assert_eq!(result.outcome, Some(Outcome::Winner(offense)));
        assert_eq!(result.players[offense.other().index()].life, 0);
    }
}

#[test]
fn two_bears_double_block_lethal_menace() {
    let sloth = Card::from_name("Relic Sloth").unwrap();
    let mut game = setup(Player::P0, (sloth, 1), (Card::GrizzlyBears, 2), [20, 4]);
    attack(&mut game, Stage::Smoke, 1);
    let result = block_and_resolve(&mut game, Stage::Defense, 2);
    assert_eq!(result.outcome, None);
    assert_eq!(result.players[1].life, 4);
    assert_eq!(creatures(&result, Player::P0), 0);
    assert_eq!(creatures(&result, Player::P1), 0);
}

#[test]
fn leave_one_bear_back_against_a_tapped_giant() {
    let mut game = setup(
        Player::P0,
        (Card::GrizzlyBears, 2),
        (Card::HillGiant, 1),
        [2, 20],
    );
    let view = game.observe(Player::P0);
    assert!(
        view.objects
            .iter()
            .any(|o| o.zone == Zone::Battlefield && o.card == Card::HillGiant && o.tapped)
    );
    attack(&mut game, Stage::Combat, 1);

    // The giant cannot block now. Pass until it untaps and attacks back.
    for _ in 0..64 {
        let actor = game.actor().unwrap();
        let actions = game.legal_actions();
        if actions.contains(&Action::FinishAttackers) {
            assert_eq!(actor, Player::P1);
            assert_eq!(game.observe(actor).players[actor.index()].life, 18);
            attack(&mut game, Stage::Smoke, 1);
            let result = block_and_resolve(&mut game, Stage::Combat, 1);
            assert_eq!(result.outcome, None);
            assert_eq!(result.players[0].life, 2);
            assert_eq!(creatures(&result, Player::P0), 1);
            return;
        }
        if actions.contains(&Action::Pass) {
            game.apply(actor, Action::Pass).unwrap();
        } else {
            submit(&mut game, Stage::Smoke);
        }
    }
    panic!("did not reach the return attack");
}
