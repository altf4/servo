//! Keep actor isolation, stable ties and retry recovery common to both seats.
use rustmage::{Action, Card, Config, DeckRules, Game, Observation, Player};
use servo_baseline::{Pilot, Stage, choose};

fn first_main(hidden: Card) -> Observation {
    let mut game = Game::new(Config {
        decks: [
            [vec![Card::Forest; 12], vec![Card::GrizzlyBears; 8]].concat(),
            vec![hidden; 20],
        ],
        seed: 42,
        starting_player: Player::P0,
        deck_rules: DeckRules::Freeform,
    })
    .unwrap();
    for _ in 0..32 {
        let actor = game.actor().unwrap();
        let v = game.observe(actor);
        if v.actions
            .iter()
            .any(|a| matches!(a, Action::PlayLand { .. }))
        {
            assert_eq!(actor, Player::P0);
            return v;
        }
        let a = if v.actions.contains(&Action::Keep) {
            Action::Keep
        } else {
            v.actions[choose(Stage::Smoke, &v, &v.actions)].clone()
        };
        game.apply(actor, a).unwrap();
    }
    panic!("did not reach a land drop");
}

#[test]
fn hidden_cards_do_not_change_choices() {
    let a = first_main(Card::Mountain);
    let b = first_main(Card::Island);
    assert_eq!(a.actions, b.actions);
    for stage in [
        Stage::Smoke,
        Stage::Defense,
        Stage::Combat,
        Stage::Mana,
        Stage::Tactics,
    ] {
        let i = choose(stage, &a, &a.actions);
        assert_eq!(i, choose(stage, &b, &b.actions));
        assert!(matches!(a.actions[i], Action::PlayLand { .. }));
        let filtered: Vec<_> = a
            .actions
            .iter()
            .filter(|x| !matches!(x, Action::PlayLand { .. }))
            .cloned()
            .collect();
        assert_eq!(filtered[choose(stage, &a, &filtered)], Action::Pass);
    }
}

#[test]
fn identical_priority_retries_are_bounded_per_step() {
    let mut seat = Pilot::default();
    let mut view = first_main(Card::Island);
    for _ in 0..3 {
        assert!(matches!(
            view.actions[seat.select(Stage::Tactics, &view)],
            Action::PlayLand { .. }
        ));
    }
    assert_eq!(
        view.actions[seat.select(Stage::Tactics, &view)],
        Action::Pass
    );
    assert_eq!(seat.guarded_passes(), 1);
    view.turn += 2;
    assert!(matches!(
        view.actions[seat.select(Stage::Tactics, &view)],
        Action::PlayLand { .. }
    ));
}
