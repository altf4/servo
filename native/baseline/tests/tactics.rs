//! Exercise the full announcement, target, mana and resolution sequence.
use rustmage::{Action, Card, Config, DeckRules, Game, Observation, Player, Step, Target, Zone};
use servo_baseline::{Stage, choose};

// One spell type per seat keeps the choice between casting and passing
// unambiguous, even when the hand has several copies.
fn fixture(land: Card, spell: Card) -> Game {
    let deck = |land, spell| [vec![land; 20], vec![spell; 12]].concat();
    Game::new(Config {
        decks: [deck(land, spell), deck(Card::Forest, Card::GrizzlyBears)],
        seed: 42,
        starting_player: Player::P0,
        deck_rules: DeckRules::Freeform,
    })
    .unwrap()
}

// Play lands and skip combat until the requested spell can actually be
// announced. Leave all sources untapped so the engine prompts for payment.
fn ready(game: &mut Game, caster: Player) -> Observation {
    for _ in 0..512 {
        let actor = game.actor().unwrap();
        let view = game.observe(actor);
        let menu = &view.actions;
        let action = if let Some(land) = menu.iter().find(|a| matches!(a, Action::PlayLand { .. }))
        {
            land.clone()
        } else if actor == caster
            && view.active == caster
            && view.step == Step::Main1
            && menu
                .iter()
                .any(|a| matches!(a, Action::AnnounceCast { .. }))
        {
            return view;
        } else if menu.contains(&Action::Pass) {
            Action::Pass
        } else if menu.contains(&Action::FinishAttackers) {
            Action::FinishAttackers
        } else {
            menu[rustmage::policy::smoke_index_from_observation(&view, menu)].clone()
        };
        game.apply(actor, action).unwrap();
    }
    panic!("expected a castable spell for {caster:?}");
}

fn pick(view: &Observation, stage: Stage) -> Action {
    view.actions[choose(stage, view, &view.actions)].clone()
}

fn cast_and_resolve(game: &mut Game, caster: Player, targets: &[Target]) -> Observation {
    let mut view = game.observe(caster);
    for _ in 0..24 {
        let action = pick(&view, Stage::Tactics);
        assert_ne!(action, Action::Pass, "gave up casting at {}", view.decision);
        game.apply(caster, action).unwrap();
        view = game.observe(caster);
        if let Some(spell) = view.stack.last() {
            let chosen: Vec<_> = spell.targets.iter().map(|t| t.target).collect();
            assert_eq!(chosen, targets);
            for _ in 0..2 {
                game.apply(game.actor().unwrap(), Action::Pass).unwrap();
            }
            let result = game.observe(caster);
            assert!(result.stack.is_empty());
            return result;
        }
    }
    panic!("spell never reached the stack");
}

#[test]
fn draw_for_self_and_damage_opponent_with_the_same_spell() {
    let mut game = fixture(Card::Forest, Card::from_name("Together as One").unwrap());
    let before = ready(&mut game, Player::P0);
    let after = cast_and_resolve(
        &mut game,
        Player::P0,
        &[Target::Player(Player::P0), Target::Player(Player::P1)],
    );
    // All six mana came from Forests, so converge is one. Drawing one
    // replaces the card spent on the spell.
    let hand = |v: &Observation| v.objects.iter().filter(|o| o.zone == Zone::Hand).count();
    assert_eq!(hand(&after), hand(&before));
    assert_eq!(after.players[0].life, 21);
    assert_eq!(after.players[1].life, 19);
}

#[test]
fn hold_empty_sweeper_and_burn_then_remove_the_opposing_creature() {
    let judgment = Card::from_name("Day of Judgment").unwrap();
    for (land, spell) in [(Card::Plains, judgment), (Card::Mountain, Card::Shock)] {
        let mut game = fixture(land, spell);
        let empty = ready(&mut game, Player::P0);
        assert!(matches!(
            pick(&empty, Stage::Mana),
            Action::AnnounceCast { .. }
        ));
        let hold = pick(&empty, Stage::Tactics);
        assert_eq!(hold, Action::Pass, "{spell:?}");
        game.apply(Player::P0, hold).unwrap();

        ready(&mut game, Player::P1);
        let board = cast_and_resolve(&mut game, Player::P1, &[]);
        let bear = board
            .objects
            .iter()
            .find(|o| o.card == Card::GrizzlyBears && o.zone == Zone::Battlefield)
            .unwrap()
            .id;
        let menu = ready(&mut game, Player::P0);
        assert!(matches!(
            pick(&menu, Stage::Tactics),
            Action::AnnounceCast { .. }
        ));
        let targets = if spell == Card::Shock {
            vec![Target::Card(bear)]
        } else {
            vec![]
        };
        let after = cast_and_resolve(&mut game, Player::P0, &targets);
        assert!(
            after
                .objects
                .iter()
                .any(|o| o.id == bear && o.zone == Zone::Graveyard)
        );
        assert_eq!(after.players[1].life, 20);
    }
}
