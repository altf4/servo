//! Opening hands and land drops, evaluated from our hand and public board.
//! These are estimates of printed costs and sources. RustMage pays actual costs.
use rustmage::{Action, BasicLandType, Card, CardId, Mana, ManaCost, Observation, Zone};
use rustmage_core::cards::{ActivationGuard, EntryTapped, ManaProduction};

const HAND_LIMIT: usize = 14;
const LAND_LIMIT: usize = 8;

fn mask(mana: Mana) -> u8 {
    mana.iter()
        .enumerate()
        .fold(0, |bits, (i, &n)| bits | (u8::from(n > 0) << i))
}

/// One bit per usable mana source. A dual appears under two colors, but
/// contributes only once to their union.
#[derive(Clone, Copy, Default)]
struct Pool {
    sources: [u32; 6],
    total: u32,
}

impl Pool {
    fn add(&mut self, colors: u8) {
        if colors == 0 || self.total == 32 {
            return;
        }
        for (i, sources) in self.sources.iter_mut().enumerate() {
            if colors & (1 << i) != 0 {
                *sources |= 1 << self.total;
            }
        }
        self.total += 1;
    }

    fn pays(&self, cost: ManaCost) -> bool {
        if cost.generic + cost.colored.iter().sum::<u32>() > self.total {
            return false;
        }
        // Hall's matching condition over the six WUBRGC slots. Every subset
        // of demanded colors must have enough distinct sources for its pips.
        let needed = mask(cost.colored);
        let mut subset = needed;
        while subset != 0 {
            let (mut sources, mut pips) = (0u32, 0u32);
            for (i, &count) in cost.colored.iter().enumerate() {
                if subset & (1 << i) != 0 {
                    sources |= self.sources[i];
                    pips += count;
                }
            }
            if sources.count_ones() < pips {
                return false;
            }
            subset = (subset - 1) & needed;
        }
        true
    }

    fn casts(&self, card: Card) -> bool {
        card.cost_options().take(8).any(|cost| self.pays(cost))
    }
}

fn subtype(name: &str) -> u8 {
    BasicLandType::ALL
        .iter()
        .find(|t| t.name() == name)
        .map_or(0, |t| 1 << t.index())
}

#[derive(Clone, Copy)]
struct Land {
    types: u8,
    basic: bool,
    colors: u8,
    gated: u8,
    needs_type: u8,
    entry: EntryTapped,
}

impl Land {
    fn new(card: Card, types: u8) -> Self {
        let mut land = Self {
            types,
            basic: card.is_basic_land(),
            colors: types,
            gated: 0,
            needs_type: 0,
            entry: card.entry_tapped(),
        };
        for a in card.activations() {
            if !a.cost.tap || a.cost.generic != 0 || a.cost.colored != [0; 6] {
                continue;
            }
            let Some(mana) = a.mana_production() else {
                continue;
            };
            let colors = match mana.base() {
                ManaProduction::Fixed(amounts) => mask(amounts),
                ManaProduction::Choice { mask, amount: 1.. } => mask,
                _ => continue, // Dynamic production needs the live rules engine.
            };
            match a.guard {
                ActivationGuard::Always | ActivationGuard::OwnTurn => land.colors |= colors,
                ActivationGuard::ControlSubtypeAny(types) => {
                    land.gated |= colors;
                    for t in types {
                        land.needs_type |= subtype(t);
                    }
                }
                _ => {}
            }
        }
        land
    }

    fn printed(card: Card) -> Self {
        Self::new(
            card,
            card.printed_intrinsic_mana_colors()
                .fold(0, |m, i| m | (1 << i)),
        )
    }

    fn produces(self, types: u8) -> u8 {
        self.colors
            | if self.needs_type & types != 0 {
                self.gated
            } else {
                0
            }
    }
}

#[derive(Clone, Copy, Default)]
struct Board {
    lands: usize,
    types: u8,
    basic: bool,
    turn: u8,
    life: i128,
    low_life: bool,
}

impl Board {
    fn add(&mut self, land: Land) {
        self.lands += 1;
        self.types |= land.types;
        self.basic |= land.basic;
    }

    fn tapped(self, land: Land) -> bool {
        use EntryTapped::*;
        match land.entry {
            Never | OpponentsTurn => false,
            UnlessAtMostTwo => self.lands > 2,
            IfOtherLandsAtLeast(n) => self.lands >= n as usize,
            UnlessAtLeastTwo => self.lands < 2,
            DuringFirstThreeTurns => self.turn > 3,
            UnlessBasic => !self.basic,
            UnlessLowLife => !self.low_life,
            UnlessPlainsOrIsland => self.types & 3 == 0,
            UnlessControlsEitherSubtype(a, b) => self.types & (subtype(a) | subtype(b)) == 0,
            UnlessControlsSubtype(t) => self.types & subtype(t) == 0,
            PayLife(n) => self.life <= i128::from(n) + 4, // smoke's entry decision
            _ => true,
        }
    }
}

/// RustMage asks for each bottom card before it offers the next keep.
/// Grade the actual remaining hand, relaxing the keep criteria at five.
fn opening(hand: &[Card]) -> (bool, i32) {
    let mut board = Board {
        turn: 1,
        life: 20,
        ..Board::default()
    };
    let mut lands = Vec::new();
    for &card in hand.iter().filter(|c| c.is_land()) {
        let land = Land::printed(card);
        board.add(land);
        lands.push(land);
    }
    let mut pool = Pool::default();
    let mut colors = 0;
    // A land entering tapped on the third turn cannot fund the three-drop.
    // Try every possible last land if the hand has exactly three.
    let can_curve_out = lands.len() != 3
        || lands.iter().enumerate().any(|(i, &last)| {
            let mut first_two = Board {
                turn: 3,
                life: 20,
                ..Board::default()
            };
            for (j, &land) in lands.iter().enumerate() {
                if i != j {
                    first_two.add(land);
                }
            }
            !first_two.tapped(last)
        });
    for land in lands {
        colors |= land.produces(board.types);
        pool.add(land.produces(board.types));
    }
    let mut early = 0;
    let mut score = 0;
    for &card in hand.iter().filter(|c| !c.is_land()) {
        let mv = card.fixed_mana_value().min(10) as i32;
        let fits = pool.casts(card);
        if fits && (mv <= 2 || mv == 3 && can_curve_out) {
            early += 1;
        }
        score += 10 - mv + 12 * i32::from(fits);
    }
    let n = hand.len();
    let keep = match n {
        0..=4 => true,
        5 => pool.total > 0 && board.lands < n,
        _ => (2..=5).contains(&pool.total) && early > 0,
    };
    let ideal = (n / 2) as i32;
    score += 6 * colors.count_ones() as i32 + 20 * early - 25 * (board.lands as i32 - ideal).abs();
    (keep, score)
}

/// Compare a play now and a distinct follow-up next turn. The mana for
/// different spell candidates in one turn is never added together.
fn curve(now: Pool, next: Pool, spells: &[Card]) -> i32 {
    let mut later = [0; HAND_LIMIT];
    for (i, &spell) in spells.iter().enumerate() {
        if next.casts(spell) {
            later[i] = 32 + 8 * spell.fixed_mana_value().min(8) as i32;
        }
    }
    let mut best = later.iter().copied().max().unwrap_or(0);
    for (i, &spell) in spells.iter().enumerate() {
        if now.casts(spell) {
            let follow = later
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, &v)| v)
                .max()
                .unwrap_or(0);
            best = best.max(70 + 12 * spell.fixed_mana_value().min(8) as i32 + follow);
        }
    }
    best
}

fn sequence(
    board: Board,
    existing: &[(Land, bool)],
    floating: Mana,
    first: Land,
    second: Option<Land>,
    spells: &[Card],
) -> i32 {
    let mut today = board;
    today.add(first);
    let mut tomorrow = today;
    tomorrow.turn += 1;
    let mut now = Pool::default();
    let mut next = Pool::default();
    if let Some(second) = second {
        let tapped = tomorrow.tapped(second);
        tomorrow.add(second);
        if !tapped {
            next.add(second.produces(tomorrow.types));
        }
    }
    for (i, amount) in floating.into_iter().enumerate() {
        for _ in 0..amount.min(8) {
            now.add(1 << i);
        }
    }
    for &(land, tapped) in existing {
        if !tapped {
            now.add(land.produces(today.types));
        }
        next.add(land.produces(tomorrow.types));
    }
    let colors = first.produces(today.types);
    let mut coverage = 0;
    for &spell in spells {
        for (i, &pips) in spell.cost().0.iter().enumerate() {
            if colors & (1 << i) != 0 && pips > now.sources[i].count_ones() {
                coverage += 1;
            }
        }
    }
    if !board.tapped(first) {
        now.add(colors);
    }
    next.add(first.produces(tomorrow.types));
    curve(now, next, spells) + coverage + colors.count_ones() as i32
}

pub fn choose(view: &Observation, actions: &[Action]) -> Option<usize> {
    let actor = view.actor?;
    let hand = || {
        view.objects
            .iter()
            .filter(|o| o.zone == Zone::Hand && o.owner == actor)
            .take(HAND_LIMIT)
            .map(|o| (o.id, o.card))
    };
    // The full engine menu starts with Concede. A host may filter or reorder it.
    if actions
        .iter()
        .any(|a| matches!(a, Action::Keep | Action::Mulligan))
    {
        let cards: Vec<_> = hand().map(|(_, card)| card).collect();
        let keep = opening(&cards).0;
        return actions.iter().position(|a| {
            if keep {
                matches!(a, Action::Keep)
            } else {
                matches!(a, Action::Mulligan)
            }
        });
    }
    if actions.iter().any(|a| matches!(a, Action::Bottom { .. })) {
        return actions
            .iter()
            .enumerate()
            .filter_map(|(i, action)| {
                let Action::Bottom { card } = action else {
                    return None;
                };
                let left: Vec<_> = hand()
                    .filter(|(id, _)| id != card)
                    .map(|(_, c)| c)
                    .collect();
                Some((opening(&left), std::cmp::Reverse(*card), i))
            })
            .max()
            .map(|(_, _, i)| i);
    }
    let mut offered = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let id = match a {
                Action::PlayLand { card } | Action::PlayLandBack { card } => *card,
                _ => return None,
            };
            let o = view.objects.iter().find(|o| o.id == id)?;
            let card = if matches!(a, Action::PlayLandBack { .. }) {
                o.card.back_face()?
            } else {
                o.card
            };
            Some((i, id, card))
        })
        .take(LAND_LIMIT)
        .peekable();
    let first = offered.next()?;
    if offered.peek().is_none() {
        return Some(first.0);
    }
    let player = &view.players[actor.index()];
    let mut board = Board {
        turn: player.turns_started,
        life: player.life,
        low_life: view.players.iter().any(|p| p.life <= 13),
        ..Board::default()
    };
    let mut existing = Vec::new();
    for o in view
        .objects
        .iter()
        .filter(|o| {
            o.zone == Zone::Battlefield
                && o.controller == actor
                && !o.phased_out
                && o.kinds & 2 != 0
        })
        .take(32)
    {
        let types = BasicLandType::ALL
            .into_iter()
            .filter(|t| o.has_subtype(t.name()))
            .fold(0, |m, t| m | (1 << t.index()));
        let source = Land::new(o.card, types);
        board.add(source);
        existing.push((source, o.tapped));
    }
    let lands: Vec<(CardId, Land)> = hand()
        .filter(|(_, c)| c.is_land())
        .take(LAND_LIMIT)
        .map(|(id, c)| (id, Land::printed(c)))
        .collect();
    let spells: Vec<_> = hand().filter(|(_, c)| !c.is_land()).collect();
    std::iter::once(first)
        .chain(offered)
        .map(|(index, id, card)| {
            let first = Land::printed(card);
            let spells: Vec<_> = spells
                .iter()
                .filter(|(other, _)| *other != id)
                .map(|(_, c)| *c)
                .collect();
            let score = |second| sequence(board, &existing, player.mana, first, second, &spells);
            let best = lands
                .iter()
                .filter(|(other, _)| *other != id)
                .map(|(_, land)| score(Some(*land)))
                .max()
                .unwrap_or_else(|| score(None));
            (best, std::cmp::Reverse(id), index)
        })
        .max()
        .map(|(_, _, i)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_color_mulligan_and_bottom_use_the_full_engine_menu() {
        use rustmage::{Config, DeckRules, Game, Player};

        // All seven cards are dealt each time, so the off-color hand and
        // its four redundant Islands are independent of shuffle order.
        let mut game = Game::new(Config {
            decks: [
                [vec![Card::Island; 4], vec![Card::GrizzlyBears; 3]].concat(),
                vec![Card::Mountain; 7],
            ],
            seed: 42,
            starting_player: Player::P0,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap();
        let select = |view: &Observation| {
            assert_eq!(view.actions.first(), Some(&Action::Concede));
            view.actions[choose(view, &view.actions).unwrap()].clone()
        };
        let first = select(&game.observe(Player::P0));
        assert_eq!(first, Action::Mulligan);
        game.apply(Player::P0, first).unwrap();
        game.apply(Player::P1, Action::Keep).unwrap();
        let view = game.observe(Player::P0);
        let bottom = select(&view);
        let Action::Bottom { card } = bottom else {
            panic!("expected a bottom choice")
        };
        assert_eq!(
            view.objects.iter().find(|o| o.id == card).unwrap().card,
            Card::Island
        );
        game.apply(Player::P0, bottom).unwrap();
        assert_eq!(select(&game.observe(Player::P0)), Action::Mulligan);
    }

    #[test]
    fn each_source_can_only_pay_one_pip() {
        let mut pool = Pool::default();
        pool.add(0b000011); // white or blue
        pool.add(0b010000); // green
        pool.add(0b100000); // colorless
        let need = ManaCost {
            colored: [1, 1, 0, 0, 1, 0],
            generic: 0,
        };
        assert!(!pool.pays(need));
        pool.add(1);
        assert!(pool.pays(need));
        assert!(!pool.pays(ManaCost { generic: 2, ..need }));
    }

    #[test]
    fn mulligan_requires_an_early_play_then_relaxes() {
        let mut hand = [Card::GrizzlyBears; 7];
        hand[0] = Card::Island;
        hand[1] = Card::Island;
        assert!(!opening(&hand).0);
        assert!(!opening(&hand[..6]).0);
        assert!(opening(&hand[..5]).0);
        hand[1] = Card::Forest;
        assert!(opening(&hand).0);
        assert!(!opening(&[Card::Mountain; 7]).0);
        assert!(opening(&[Card::Mountain; 4]).0);
    }

    #[test]
    fn bottom_a_duplicate_land_before_the_only_blue_source() {
        let mut hand = [
            Card::Forest,
            Card::Forest,
            Card::Island,
            Card::GrizzlyBears,
            Card::LlanowarElves,
            Card::from_name("Negate").unwrap(),
        ];
        let with_island = opening(&hand);
        hand[2] = Card::Forest;
        assert!(with_island > opening(&hand));
    }

    #[test]
    fn tapped_dual_first_unless_we_have_a_one_drop() {
        let forest = Land::printed(Card::Forest);
        let dual = Land::printed(Card::from_name("Blossoming Sands").unwrap());
        let board = Board {
            turn: 1,
            life: 20,
            ..Board::default()
        };
        let compare = |spells: &[Card]| {
            let score = |a, b| sequence(board, &[], [0; 6], a, Some(b), spells);
            score(dual, forest) - score(forest, dual)
        };
        assert!(compare(&[Card::GrizzlyBears]) > 0);
        assert!(compare(&[Card::GrizzlyBears, Card::LlanowarElves]) < 0);
    }

    #[test]
    fn verge_needs_a_matching_land_type() {
        let verge = Land::printed(Card::from_name("Gloomlake Verge").unwrap());
        assert_eq!(verge.produces(0), 2);
        assert_eq!(verge.produces(subtype("Island")), 6);
        assert_eq!(verge.produces(subtype("Swamp")), 6);
    }
}
