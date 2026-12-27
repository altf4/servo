//! Estimate one combat from visible characteristics. RustMage still determines
//! legal declarations. No hidden tricks, triggers or changes to static effects
//! are predicted between damage steps.
use rustmage::{Keywords as K, ObjectView};

const MAX_BLOCKERS: usize = 3;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Body {
    pub power: i32,
    pub toughness: i32,
    pub damage: i32,
    pub keywords: K,
    colors: u8,
    kinds: u16,
    odd_cost: bool,
    token: bool,
    human: bool,
}

impl From<&ObjectView> for Body {
    fn from(o: &ObjectView) -> Self {
        // Leave headroom for sums across damage steps and weighted scores.
        let stat = |n: i128| n.clamp(-32767, 32767) as i32;
        Self {
            power: stat(o.power),
            toughness: stat(o.toughness),
            damage: stat(o.damage),
            keywords: o.keywords,
            colors: o.colors,
            kinds: o.kinds,
            odd_cost: o.card.fixed_mana_value() % 2 == 1,
            token: o.is_token(),
            human: o.has_subtype("Human"),
        }
    }
}

impl Body {
    pub fn has(self, k: K) -> bool {
        self.keywords.contains(k)
    }

    pub fn vigilant(self) -> bool {
        self.has(K::VIGILANCE)
    }

    /// A vanilla 2/2 is 100. Use the permanent's current characteristics
    /// independent of whether this particular exchange leaves damage marked.
    pub fn value(self) -> i32 {
        let power = self.strength().clamp(0, 100);
        let mut value = 20 + 24 * power + 16 * self.toughness.clamp(0, 100);
        for (keyword, premium) in [
            (K::FLYING, 15),
            (K::CANT_BE_BLOCKED, 24),
            (K::MENACE, 10),
            (K::VIGILANCE, 10),
            (K::FIRST_STRIKE, 14),
            (K::DOUBLE_STRIKE, 24 * power),
            (K::LIFELINK, 7 * power),
            (K::TRAMPLE, 3 * power),
            (K::DEATHTOUCH, 25),
            (K::INDESTRUCTIBLE, 40),
            (K::HEXPROOF, 12),
        ] {
            if self.has(keyword) {
                value += premium;
            }
        }
        value
    }

    pub fn min_blockers(self) -> usize {
        if self.has(K::MIN_THREE_BLOCKERS) {
            3
        } else if self.has(K::MENACE) {
            2
        } else {
            1
        }
    }

    pub fn max_blockers(self) -> usize {
        if self.has(K::CANT_BE_BLOCKED) {
            0
        } else if self.has(K::MAX_ONE_BLOCKER) {
            1
        } else {
            MAX_BLOCKERS
        }
    }

    fn protected_from(self, source: Body) -> bool {
        self.keywords
            .protects_from_controller(source.colors, source.kinds, true, || source.odd_cost)
    }

    /// Pairwise estimate for predicted blocks. The solver handles availability
    /// (tapped/phased out), team size and the engine's actual offered actions.
    pub fn can_block(self, attacker: Body) -> bool {
        !(self.keywords.intersects(K::CANT_BLOCK.union(K::DECAYED))
            || attacker.has(K::CANT_BE_BLOCKED)
            || attacker.protected_from(self)
            || attacker
                .keywords
                .intersects(K::FLYING.union(K::ONLY_FLYING_OR_REACH_BLOCKERS))
                && !self.keywords.intersects(K::FLYING.union(K::REACH))
            || attacker.has(K::ONLY_HASTE_BLOCKERS) && !self.has(K::HASTE)
            || attacker.has(K::NO_TOKEN_BLOCKERS) && self.token
            || attacker.has(K::NO_HUMAN_BLOCKERS) && self.human
            || attacker.has(K::NO_POWER_LE_TWO_BLOCKERS) && self.power <= 2
            || attacker.has(K::NO_POWER_GE_THREE_BLOCKERS) && self.power >= 3
            || attacker
                .keywords
                .intersects(K::SKULK.union(K::NO_GREATER_POWER_BLOCKERS))
                && self.power > attacker.power)
    }

    fn strength(self) -> i32 {
        if self.has(K::COMBAT_DAMAGE_BY_TOUGHNESS) {
            self.toughness
        } else {
            self.power
        }
    }

    fn strike(self, early: bool) -> i32 {
        if self.has(K::PREVENT_COMBAT_BY)
            || (!self.has(K::DOUBLE_STRIKE) && self.has(K::FIRST_STRIKE) != early)
        {
            return 0;
        }
        self.strength().max(0)
    }

    pub fn lethal(self, source: Body) -> i32 {
        let needed = (self.toughness - self.damage).max(0);
        if source.has(K::DEATHTOUCH) {
            needed.min(1)
        } else {
            needed
        }
    }

    /// Damage prevention happens after assignment, so can reduce lifelink
    /// without increasing how much damage tramples through.
    fn hit(&mut self, source: Body, amount: i32, gain: &mut i32) -> bool {
        if amount == 0 || self.has(K::PREVENT_COMBAT_TO) || self.protected_from(source) {
            return false;
        }
        if source.has(K::LIFELINK) {
            *gain += amount;
        }
        if source.has(K::WITHER) {
            self.power -= amount;
            self.toughness -= amount;
        } else {
            self.damage += amount;
        }
        self.toughness <= 0
            || (!self.has(K::INDESTRUCTIBLE)
                && (self.damage >= self.toughness || source.has(K::DEATHTOUCH)))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Exchange {
    pub face: i32,
    pub attacker_gain: i32,
    pub defender_gain: i32,
    pub attacker_dead: bool,
    pub blocker_dead: [bool; MAX_BLOCKERS],
}

/// Resolve up to three blockers, retaining their input indices. Try each
/// lethal-first assignment order, picking the most favorable for the attacker.
pub(crate) fn resolve(attacker: Body, blockers: &[Body]) -> Exchange {
    plan(attacker, blockers, None).0
}

/// Within one damage step RustMage asks for blockers in declaration order.
/// Keep the already assigned prefix fixed while trying the remaining orders.
#[derive(Clone, Copy)]
pub(crate) struct Assignment<'a> {
    pub fixed: &'a [i32],
    pub remaining: i32,
    pub first_strike: bool,
}

/// Return the projected outcome and the amount to submit for the current
/// blocker. A normal-step prompt must not repeat first-strike damage.
pub(crate) fn plan(
    attacker: Body,
    blockers: &[Body],
    prompt: Option<Assignment<'_>>,
) -> (Exchange, i32) {
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 0, 2],
        [0, 2, 1],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let blockers = &blockers[..blockers.len().min(MAX_BLOCKERS)];
    let n = blockers.len();
    let count = [1, 1, 2, 6][n];
    let mut best = ordered(attacker, blockers, &ORDERS[0][..n], prompt);
    if count == 1 {
        return best;
    }
    let score = |result: Exchange| {
        let mut total = 10 * (result.face + result.attacker_gain - result.defender_gain);
        if result.attacker_dead {
            total -= attacker.value();
        }
        for (i, blocker) in blockers.iter().enumerate() {
            if result.blocker_dead[i] {
                total += blocker.value();
            }
        }
        total
    };
    let mut best_score = score(best.0);
    for order in &ORDERS[1..count] {
        let result = ordered(attacker, blockers, &order[..n], prompt);
        let points = score(result.0);
        if points > best_score {
            best = result;
            best_score = points;
        }
    }
    best
}

fn ordered(
    mut attacker: Body,
    blockers: &[Body],
    order: &[usize],
    prompt: Option<Assignment<'_>>,
) -> (Exchange, i32) {
    let mut result = Exchange::default();
    let mut pick = 0;
    let mut team = [attacker; MAX_BLOCKERS];
    team[..blockers.len()].copy_from_slice(blockers);
    // Reaching the numeric menu means the optional bypass was declined.
    let direct = blockers.is_empty() || (prompt.is_none() && attacker.has(K::ASSIGN_AS_UNBLOCKED));
    for early in [true, false] {
        if early && prompt.is_some_and(|p| !p.first_strike) {
            continue;
        }
        // Each living combatant deals its pre-step damage simultaneously.
        let source = attacker;
        let current = prompt.filter(|p| p.first_strike == early);
        let fixed = current.map_or(&[][..], |p| p.fixed);
        let mut left = current.map_or_else(|| source.strike(early), |p| p.remaining);
        let trample =
            source.has(K::TRAMPLE) && fixed.iter().zip(&team).all(|(&n, b)| n >= b.lethal(source));
        let last = order
            .iter()
            .rev()
            .copied()
            .find(|&i| i >= fixed.len() && !result.blocker_dead[i]);
        for &i in order {
            if result.blocker_dead[i] {
                continue;
            }
            let blocker = team[i];
            result.attacker_dead |=
                attacker.hit(blocker, blocker.strike(early), &mut result.defender_gain);
            let amount = if let Some(&amount) = fixed.get(i) {
                // The prompt's remaining budget already excludes these hits.
                amount
            } else if !direct && left > 0 {
                let amount = if !trample && Some(i) == last {
                    left
                } else {
                    left.min(blocker.lethal(source))
                };
                left -= amount;
                if current.is_some() && i == fixed.len() {
                    pick = amount;
                }
                amount
            } else {
                0
            };
            result.blocker_dead[i] = team[i].hit(source, amount, &mut result.attacker_gain);
        }
        // If first strike killed the last blocker, the attacker stays blocked.
        if direct || trample {
            result.face += left;
            if source.has(K::LIFELINK) {
                result.attacker_gain += left;
            }
        }
        if result.attacker_dead {
            break;
        }
    }
    (result, pick)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn creature(power: i32, toughness: i32, keywords: K) -> Body {
        Body {
            power,
            toughness,
            damage: 0,
            keywords,
            colors: 0,
            kinds: 1,
            odd_cost: false,
            token: false,
            human: false,
        }
    }

    #[test]
    fn evasion_and_blocking_teams() {
        let attacker = creature(2, 2, K::FLYING.union(K::MENACE).union(K::VIGILANCE));
        let grizzly = creature(2, 2, K::NONE);
        assert_eq!(grizzly.value(), 100);
        assert!(attacker.value() > grizzly.value());
        assert!(attacker.vigilant());
        assert_eq!(attacker.min_blockers(), 2);
        assert!(!grizzly.can_block(attacker));
        assert!(creature(1, 1, K::REACH).can_block(attacker));
        assert!(!creature(1, 1, K::FLYING.union(K::CANT_BLOCK)).can_block(attacker));
        assert_eq!(creature(4, 4, K::MAX_ONE_BLOCKER).max_blockers(), 1);
    }

    #[test]
    fn simultaneous_damage_and_marked_damage() {
        let attacker = creature(2, 2, K::LIFELINK);
        let mut blocker = creature(2, 4, K::LIFELINK);
        blocker.damage = 2;
        let r = resolve(attacker, &[blocker]);
        assert!(r.attacker_dead && r.blocker_dead[0]);
        assert_eq!((r.attacker_gain, r.defender_gain, r.face), (2, 2, 0));
    }

    #[test]
    fn first_strike_can_remove_a_source_before_it_deals_damage() {
        let first = creature(1, 1, K::FIRST_STRIKE.union(K::DEATHTOUCH));
        let big = creature(5, 5, K::TRAMPLE.union(K::LIFELINK));
        let r = resolve(big, &[first]);
        assert!(r.attacker_dead && !r.blocker_dead[0]);
        assert_eq!((r.attacker_gain, r.face), (0, 0));
    }

    #[test]
    fn double_strike_remembers_a_dead_blocker() {
        let mut attacker = creature(3, 3, K::DOUBLE_STRIKE.union(K::LIFELINK));
        let blocker = creature(4, 2, K::NONE);
        let r = resolve(attacker, &[blocker]);
        assert!(!r.attacker_dead && r.blocker_dead[0]);
        assert_eq!((r.face, r.attacker_gain), (0, 3));
        attacker.keywords = attacker.keywords.union(K::TRAMPLE);
        let r = resolve(attacker, &[blocker]);
        assert_eq!((r.face, r.attacker_gain), (4, 6));
        assert_eq!(resolve(attacker, &[]).face, 6);
    }

    #[test]
    fn double_blockers_return_damage_and_deathtouch_assigns_one_each() {
        let attacker = creature(5, 4, K::TRAMPLE.union(K::DEATHTOUCH));
        let small = creature(2, 2, K::NONE);
        let tough = creature(2, 8, K::INDESTRUCTIBLE);
        let r = resolve(attacker, &[small, tough]);
        assert!(r.attacker_dead);
        assert_eq!(r.blocker_dead, [true, false, false]);
        assert_eq!(r.face, 3);
    }

    #[test]
    fn damage_order_prefers_killing_the_more_valuable_blocker() {
        let attacker = creature(3, 4, K::NONE);
        let small = creature(1, 2, K::NONE);
        let big = creature(3, 3, K::NONE);
        let r = resolve(attacker, &[small, big]);
        assert_eq!(r.blocker_dead, [false, true, false]);
        assert!(r.attacker_dead);
        assert_eq!(
            resolve(attacker, &[big, small]).blocker_dead,
            [true, false, false]
        );
    }

    #[test]
    fn assignment_respects_prior_hits_and_only_tramples_after_lethal() {
        let a = creature(5, 4, K::TRAMPLE.union(K::DEATHTOUCH));
        let blockers = [creature(1, 4, K::NONE); 2];
        let prompt = Assignment {
            fixed: &[1],
            remaining: 4,
            first_strike: false,
        };
        let (r, pick) = plan(a, &blockers, Some(prompt));
        assert_eq!(pick, 1);
        assert_eq!(r.blocker_dead, [true, true, false]);
        assert_eq!(r.face, 3);

        let skipped = Assignment {
            fixed: &[0],
            remaining: 5,
            ..prompt
        };
        let (r, pick) = plan(a, &blockers, Some(skipped));
        assert_eq!(pick, 5);
        assert_eq!(r.blocker_dead, [false, true, false]);
        assert_eq!(r.face, 0);
    }

    #[test]
    fn prevention_loses_lifelink_but_still_soaks_trample() {
        let attacker = creature(5, 3, K::TRAMPLE.union(K::LIFELINK));
        let blocker = creature(0, 2, K::PREVENT_COMBAT_TO);
        let r = resolve(attacker, &[blocker]);
        assert_eq!((r.face, r.attacker_gain), (3, 3));
        assert!(!r.blocker_dead[0]);
    }
}
