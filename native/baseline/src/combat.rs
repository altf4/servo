//! Compare whole attacks against a greedy block response. Commit one offered
//! action and plan again from the next (possibly constrained) observation.
use crate::damage::{Assignment, Body, Exchange, plan, resolve};
use rustmage::{Action, CardId, CombatDefender, Keywords as K, Observation, Step, Target, Zone};

// A wide token board must not trigger exponential subset enumeration.
const GROUP_BUDGET: usize = 512;
const MAX_PLANS: usize = 32;

#[derive(Clone, Copy)]
struct Creature {
    id: CardId,
    body: Body,
}

fn creature(v: &Observation, id: CardId) -> Option<Creature> {
    v.objects
        .iter()
        .find(|o| o.id == id)
        .map(|o| Creature { id, body: o.into() })
}

#[derive(Clone)]
struct Lane {
    attacker: Creature,
    face: bool,
    blocks: Vec<Creature>,
}

impl Lane {
    fn exchange(&self, extra: &[Creature]) -> Exchange {
        let mut group = [self.attacker.body; 3];
        let mut n = 0;
        for (slot, c) in group.iter_mut().zip(self.blocks.iter().chain(extra)) {
            *slot = c.body;
            n += 1;
        }
        let mut e = resolve(self.attacker.body, &group[..n]);
        // Battles and planeswalkers do not reduce defending player life.
        if !self.face {
            e.face = 0;
        }
        e
    }

    fn material(&self, e: Exchange, extra: &[Creature]) -> i64 {
        let kills: i64 = self
            .blocks
            .iter()
            .chain(extra)
            .zip(e.blocker_dead)
            .filter(|(_, dead)| *dead)
            .map(|(b, _)| i64::from(b.body.value()))
            .sum();
        kills - i64::from(e.attacker_dead) * i64::from(self.attacker.body.value())
    }
}

fn declared(v: &Observation) -> Vec<Lane> {
    v.attack_declarations
        .iter()
        .filter_map(|a| {
            Some(Lane {
                attacker: creature(v, a.card)?,
                face: matches!(a.defender, Some(CombatDefender::Player(_))),
                blocks: v
                    .blocks
                    .iter()
                    .filter(|(_, id)| *id == a.card)
                    .filter_map(|(id, _)| creature(v, *id))
                    .collect(),
            })
        })
        .collect()
}

fn lost(e: Exchange) -> i64 {
    i64::from(e.face - e.defender_gain)
}

/// A body is worth roughly five life early, but a single point can decide
/// the race. Evaluate survival against *all* attackers, including lifelink.
fn danger(life: i128, damage: i64) -> i64 {
    let left = (life - i128::from(damage)).clamp(-1000000, 1000000) as i64;
    damage * 13 + (7 - left).max(0) * 16 + if left <= 0 { 1_000_000_000 } else { 0 }
}

/// Choose one group at a time. When the other player is attacking we use
/// actual legal (blocker, attacker) pairs. On offense these are estimates.
fn defend(
    lanes: &mut [Lane],
    reserves: &[Creature],
    life: i128,
    legal: impl Fn(Creature, Creature) -> bool,
) -> Option<(CardId, CardId)> {
    let mut used = vec![false; reserves.len()];
    let mut first = None;
    let mut damage: i64 = lanes.iter().map(|l| lost(l.exchange(&[]))).sum();
    let mut left = GROUP_BUDGET;
    while left > 0 {
        let mut best = None;
        let mut best_key = (false, 0_i64);
        for (i, lane) in lanes.iter().enumerate() {
            let a = lane.attacker;
            let current = lane.blocks.len();
            let mandatory = current > 0 && current < a.body.min_blockers();
            let min = a.body.min_blockers().saturating_sub(current).max(1);
            let max = a
                .body
                .max_blockers()
                .saturating_sub(current)
                .min(min.max(2));
            if min > max || left == 0 {
                continue;
            }
            let old = lane.exchange(&[]);
            let ids: Vec<_> = reserves
                .iter()
                .enumerate()
                .filter(|(j, b)| !used[*j] && legal(**b, a))
                .map(|(j, _)| j)
                .take(12)
                .collect();
            let mut consider = |group: &[usize]| {
                if left == 0 || group.len() < min {
                    return;
                }
                left -= 1;
                let mut extra = [a; 3];
                for (dst, &j) in extra.iter_mut().zip(group) {
                    *dst = reserves[j];
                }
                let extra = &extra[..group.len()];
                let new = lane.exchange(extra);
                let after = damage + lost(new) - lost(old);
                let gain = danger(life, damage) - danger(life, after) + lane.material(old, &[])
                    - lane.material(new, extra)
                    + 13 * i64::from(old.attacker_gain - new.attacker_gain)
                    - group.len() as i64;
                // When more than one block is necessary to survive, make
                // progress even if no single block avoids lethal on its own.
                let urgent = life <= i128::from(damage) && after < damage;
                let key = (mandatory, gain + if urgent { 100_000 } else { 0 });
                if key > best_key {
                    best_key = key;
                    best = Some((i, group.to_vec(), after));
                }
            };
            for (j, &x) in ids.iter().enumerate() {
                consider(&[x]);
                if max < 2 {
                    continue;
                }
                for (k, &y) in ids.iter().enumerate().skip(j + 1) {
                    consider(&[x, y]);
                    if max == 3 {
                        for &z in &ids[k + 1..] {
                            consider(&[x, y, z]);
                        }
                    }
                }
            }
        }
        let Some((i, group, after)) = best else { break };
        for j in group {
            used[j] = true;
            lanes[i].blocks.push(reserves[j]);
            first.get_or_insert((reserves[j].id, lanes[i].attacker.id));
        }
        damage = after;
    }
    first
}

pub fn block(v: &Observation, actions: &[Action]) -> Option<usize> {
    let mut lanes = declared(v);
    let mut reserves = Vec::new();
    for a in actions {
        if let Action::Block { blocker, .. } = a
            && !reserves.iter().any(|b: &Creature| b.id == *blocker)
            && let Some(b) = creature(v, *blocker)
        {
            reserves.push(b);
        }
    }
    let pair = defend(
        &mut lanes,
        &reserves,
        v.players[v.viewer.index()].life,
        |b, a| {
            actions.contains(&Action::Block {
                blocker: b.id,
                attacker: a.id,
            })
        },
    );
    let pick = pair.map_or(Action::FinishBlockers, |(blocker, attacker)| {
        Action::Block { blocker, attacker }
    });
    actions.iter().position(|a| *a == pick)
}

struct Board {
    own_life: i128,
    their_life: i128,
    ours: Vec<Creature>,
    theirs: Vec<Creature>,
    ready: Vec<Creature>,
}

fn projected_blocks(lanes: &mut [Lane], reserves: &[Creature], life: i128) {
    defend(lanes, reserves, life, |b, a| b.body.can_block(a.body));
}

impl Board {
    fn from_view(v: &Observation) -> Self {
        let mut board = Self {
            own_life: v.players[v.viewer.index()].life,
            their_life: v.players[v.viewer.other().index()].life,
            ours: vec![],
            theirs: vec![],
            ready: vec![],
        };
        for o in &v.objects {
            if o.zone != Zone::Battlefield || o.phased_out || o.kinds & 1 == 0 {
                continue;
            }
            let c = Creature {
                id: o.id,
                body: o.into(),
            };
            if o.controller == v.viewer {
                if !o.tapped {
                    board.ours.push(c);
                }
            } else {
                if !o.tapped {
                    board.ready.push(c);
                }
                // Even a tapped or summoning-sick enemy may swing next turn.
                if !c.body.has(K::DEFENDER) && c.body.power > 0 {
                    board.theirs.push(c);
                }
            }
        }
        board
    }

    fn score(&self, lanes: &mut [Lane]) -> (i8, i64) {
        projected_blocks(lanes, &self.ready, self.their_life);
        let mut loss = 0;
        let mut gain = 0;
        let mut material = 0;
        let mut guards = self.ours.clone();
        let mut reply = self.theirs.clone();
        for lane in lanes {
            let e = lane.exchange(&[]);
            loss += lost(e);
            gain += i64::from(e.attacker_gain);
            material += lane.material(e, &[]);
            if !lane.attacker.body.vigilant() || e.attacker_dead {
                guards.retain(|c| c.id != lane.attacker.id);
            }
            for (b, dead) in lane.blocks.iter().zip(e.blocker_dead) {
                if dead {
                    reply.retain(|c| c.id != b.id);
                }
            }
        }
        let score = material + danger(self.their_life, loss) + 13 * gain;
        if i128::from(loss) >= self.their_life {
            return (1, score);
        }
        let life = self.own_life + i128::from(gain);
        let mut swing: Vec<_> = reply
            .into_iter()
            .map(|attacker| Lane {
                attacker,
                face: true,
                blocks: vec![],
            })
            .collect();
        projected_blocks(&mut swing, &guards, life);
        let back: i64 = swing.iter().map(|l| lost(l.exchange(&[]))).sum();
        // A return attack is less certain than current damage. Hold a
        // blocker if that makes the difference between life and death.
        (
            if i128::from(back) >= life { -1 } else { 0 },
            score - danger(life, back) / 2,
        )
    }
}

pub fn attack(v: &Observation, actions: &[Action]) -> Option<usize> {
    let candidates: Vec<_> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, x)| {
            if let Action::Attack { card } = x {
                Some((i, creature(v, *card)?))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    let board = Board::from_view(v);
    let fixed = declared(v);
    let n = candidates.len();
    let finish = actions
        .iter()
        .position(|x| matches!(x, Action::FinishAttackers));
    let mut best = None;
    let mut choice = None;
    let mut consider = |take: &dyn Fn(usize) -> bool| {
        let mut lanes = fixed.clone();
        let mut first = None;
        for (j, &(i, attacker)) in candidates.iter().enumerate() {
            if take(j) {
                first.get_or_insert(i);
                lanes.push(Lane {
                    attacker,
                    face: true,
                    blocks: vec![],
                });
            }
        }
        if first.is_none() && finish.is_none() {
            return;
        }
        let score = board.score(&mut lanes);
        if best.is_none_or(|previous| score > previous) {
            best = Some(score);
            choice = first.or(finish);
        }
    };
    if n <= 5 {
        for bits in 0..1usize << n {
            consider(&|j| bits & (1 << j) != 0);
        }
    } else {
        consider(&|_| false);
        consider(&|_| true);
        let safe: Vec<_> = candidates
            .iter()
            .map(|(_, a)| {
                board
                    .ready
                    .iter()
                    .filter(|b| b.body.can_block(a.body))
                    .all(|b| !resolve(a.body, &[b.body]).attacker_dead)
            })
            .collect();
        consider(&|j| safe[j]);
        for k in 0..n.min((MAX_PLANS - 3) / 2) {
            consider(&|j| j != k);
            consider(&|j| safe[j] || j == k);
        }
    }
    choice
}

pub fn assign(v: &Observation, actions: &[Action]) -> Option<usize> {
    let d = v.damage_assignment.as_ref()?;
    let Target::Card(id) = d.target else {
        return None;
    };
    let a = creature(v, d.source.card)?.body;
    let blocks: Vec<_> = v
        .blocks
        .iter()
        .filter(|(_, attacker)| *attacker == d.source.card)
        .map(|&(blocker, _)| creature(v, blocker))
        .take(4)
        .collect::<Option<_>>()?;
    let wanted = if blocks.len() <= 3
        && let Some(index) = blocks.iter().position(|b| b.id == id)
    {
        let mut team = [a; 3];
        let mut fixed = [0; 3];
        for (i, b) in blocks.iter().enumerate() {
            team[i] = b.body;
            if i < index {
                // The engine does not queue zero-damage events. Use the
                // target's position to count those as committed zeros too.
                if let Some(hit) = v.damage_assigned.iter().find(|hit| {
                    hit.combat
                        && hit.source.reference == d.source
                        && hit.target == Target::Card(b.id)
                }) {
                    fixed[i] = hit.amount.clamp(0, 32767) as i32;
                }
            }
        }
        let prompt = Assignment {
            fixed: &fixed[..index],
            remaining: d.maximum.clamp(0, 32767) as i32,
            first_strike: v.step == Step::FirstStrikeDamage,
        };
        plan(a, &team[..blocks.len()], Some(prompt)).1
    } else {
        // Teams wider than the projection cap use the local lethal threshold.
        creature(v, id)?.body.lethal(a)
    };
    let need = i128::from(wanted).clamp(d.minimum, d.maximum);
    actions
        .iter()
        .enumerate()
        .filter_map(|(i, action)| match action {
            Action::AssignDamage { target, amount }
                if *target == d.target && (d.minimum..=d.maximum).contains(amount) =>
            {
                Some((i, amount))
            }
            _ => None,
        })
        .min_by_key(|(_, amount)| (**amount < need, amount.abs_diff(need)))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Card, Config, DamageAssignmentRange, DeckRules, Game, Player};

    #[test]
    fn assign_saves_all_three_damage_for_the_more_valuable_blocker() {
        let game = Game::new(Config {
            decks: [vec![Card::GrizzlyBears; 7], vec![Card::Forest; 7]],
            seed: 42,
            starting_player: Player::P0,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap();
        // Synthetic visible combat in engine declaration order.
        let mut view = game.observe(Player::P0);
        view.step = Step::CombatDamage;
        for (o, (power, toughness)) in view.objects.iter_mut().zip([(3, 4), (1, 2), (3, 3)]) {
            o.zone = Zone::Battlefield;
            o.power = power;
            o.toughness = toughness;
        }
        let source = view.objects[0].reference;
        let small = view.objects[1].id;
        let big = view.objects[2].id;
        view.blocks = vec![(small, source.card), (big, source.card)];
        view.damage_assignment = Some(DamageAssignmentRange {
            source,
            target: Target::Card(small),
            minimum: 0,
            maximum: 3,
        });
        let choices = [
            Action::Concede,
            Action::AssignDamage {
                target: Target::Card(small),
                amount: 2,
            },
            Action::AssignDamage {
                target: Target::Card(small),
                amount: 0,
            },
            Action::AssignDamage {
                target: Target::Card(small),
                amount: 3,
            },
        ];
        assert_eq!(assign(&view, &choices), Some(2));
        assert_eq!(assign(&view, &choices[..2]), Some(1));
    }
}
