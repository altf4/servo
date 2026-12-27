//! Recognize a conservative subset of typed effects. If the rules program is
//! ambiguous or the action is special, keep the underlying general policy.
use crate::damage::Body;
use rustmage::{
    Action, Card, CardId, Keywords as K, ObjectView, Observation, StackKind, Step, Target, Zone,
};
use rustmage_core::cards::{Instruction as I, PlayerSet, Subject, TargetPlan, TargetRule};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Burn(i32),
    Remove { destroy: bool },
    Pump,
    Counter,
    Benefit,
    Disrupt,
    Draw,
    Sweep { exile: bool },
}

fn role(program: &[I], group: u16) -> Option<Role> {
    let mut selected = 0;
    for &op in program {
        if let I::SelectGroup(n) = op {
            selected = n;
            continue;
        }
        if selected != group {
            continue;
        }
        return Some(match op {
            I::Damage(x) => Role::Burn(x),
            I::DamageScaled(_)
            | I::Discard(PlayerSet::Targeted, _)
            | I::LoseLife(PlayerSet::Targeted, _)
            | I::Tap => Role::Disrupt,
            I::Destroy => Role::Remove { destroy: true },
            I::Exile | I::ReturnToHand => Role::Remove { destroy: false },
            I::Counter | I::CounterExile | I::CounterUnlessPay { .. } => Role::Counter,
            I::Grow {
                subject: Subject::Targets,
                power,
                toughness,
            } if power >= 0 && toughness >= 0 => Role::Pump,
            I::Grow {
                subject: Subject::Targets,
                power,
                toughness,
            } if power <= 0 && toughness <= 0 => Role::Disrupt,
            I::GainLife(PlayerSet::Targeted, _)
            | I::Draw(PlayerSet::Targeted, _)
            | I::DrawScaled(PlayerSet::Targeted, _) => Role::Benefit,
            I::Draw(PlayerSet::Controller, _) => Role::Draw,
            I::MoveBattlefield {
                filters: [f],
                exile,
            } if f.kinds == 1
                && f.relation == -1
                && !f.nonland
                && f.tapped.is_none()
                && f.without == K::NONE
                && f.subtype.is_none()
                && f.max_mana == u32::MAX =>
            {
                Role::Sweep { exile }
            }
            _ => continue,
        });
    }
    None
}

fn threatened(v: &Observation, o: &ObjectView) -> bool {
    v.stack.last().is_some_and(|s| {
        s.controller != v.viewer
            && s.targets.iter().any(|t| {
                t.target == Target::Card(o.id) && t.object.is_none_or(|r| r == o.reference)
            })
    })
}

fn score_target(v: &Observation, role: Role, target: Target) -> Option<i32> {
    let us = v.viewer;
    let friendly = matches!(role, Role::Benefit | Role::Pump);
    match target {
        Target::Player(p) => {
            if (p == us) != friendly {
                return Some(-10000);
            }
            if let Role::Burn(n) = role
                && i128::from(n) >= v.players[p.index()].life
            {
                return Some(100_000);
            }
            Some(30)
        }
        Target::Card(id) => {
            let o = v.objects.iter().find(|o| o.id == id)?;
            if o.zone != Zone::Battlefield {
                return None;
            }
            if (o.controller == us) != friendly {
                return Some(-10000);
            }
            let body = Body::from(o);
            let mut value = if o.kinds & 1 != 0 {
                body.value()
            } else {
                20 * (1 + o.card.fixed_mana_value().min(50) as i32)
            };
            if matches!(role, Role::Burn(_) | Role::Remove { destroy: true })
                && body.has(K::INDESTRUCTIBLE)
            {
                return Some(-500);
            }
            if let Role::Burn(damage) = role
                && o.kinds & 1 != 0
            {
                let needed = body.toughness - body.damage;
                if damage < needed {
                    return Some(-100);
                }
                value -= (damage - needed).clamp(0, 25);
            }
            if role == Role::Pump && threatened(v, o) {
                // A response should protect the actual target even when a
                // larger friendly creature is available.
                value += 30_000;
            } else if role == Role::Pump && (o.attacking || v.blocking.contains(&id)) {
                value += 20_000;
            } else if o.attacking || v.blocking.contains(&id) {
                value += 100;
            }
            Some(value)
        }
        Target::Stack(_) | Target::Spell(_) => {
            let s = v.stack.iter().find(|s| match target {
                Target::Stack(id) => s.id == id,
                Target::Spell(id) => s.source().is_some_and(|c| c.id == id),
                _ => false,
            })?;
            if s.controller == us
                || (role == Role::Counter
                    && s.source().is_some_and(|c| c.card.cannot_be_countered()))
            {
                return Some(-10000);
            }
            Some(100 + s.mana_value().min(50) as i32)
        }
    }
}

fn targets(v: &Observation, actions: &[Action]) -> Option<usize> {
    let item = v.announcing.as_ref()?;
    if item.kind != StackKind::Spell {
        return None;
    }
    let (_, program) = item.source()?.card.spell_program(item.mode)?;
    let role = role(program, v.targeting_group.unwrap_or(0))?;
    actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let score = match a {
                Action::ChooseTarget { target }
                | Action::ChooseTargetCardType { target, .. }
                | Action::ChooseTargetColor { target, .. } => score_target(v, role, *target)?,
                Action::FinishTargets => 0,
                _ => return None,
            };
            Some((score, i))
        })
        .max()
        .map(|(_, i)| i)
}

// Defer only an optional cast. The original legal menu is never mutated, and
// the regular policy can still choose another spell, land, ability or pass.
fn hold(v: &Observation, card: Card) -> bool {
    let Some((plan, program)) = card.spell_program(None) else {
        return false;
    };
    let Some(kind) = role(program, 0) else {
        return false;
    };
    let TargetPlan::Single(spec) = plan else {
        return false;
    };
    let us = v.viewer;
    let creatures = || {
        v.objects
            .iter()
            .filter(|o| o.zone == Zone::Battlefield && !o.phased_out && o.kinds & 1 != 0)
    };
    match kind {
        Role::Counter => !v.stack.iter().any(|s| {
            s.controller != us
                && s.kind == StackKind::Spell
                && !s.source().is_some_and(|c| c.card.cannot_be_countered())
        }),
        Role::Draw if card.is_instant() && spec.max == 0 => v.step != Step::End || v.active == us,
        Role::Pump if spec.rule == TargetRule::Creature => {
            if !creatures().any(|o| o.controller == us) {
                return true;
            }
            if !card.is_instant() {
                // A pure temporary pump has no ordinary combat payoff in
                // Main2. Leave spells with additional effects available.
                return v.step == Step::Main2 && matches!(program, [I::Grow { .. }]);
            }
            !creatures().any(|o| o.controller == us && threatened(v, o))
                && (v.step != Step::Blockers
                    || !creatures()
                        .any(|o| o.controller == us && (o.attacking || v.blocking.contains(&o.id))))
        }
        Role::Sweep { exile } => {
            let mut net = 0_i64;
            for o in creatures().filter(|o| exile || !o.keywords.contains(K::INDESTRUCTIBLE)) {
                let value = i64::from(Body::from(o).value());
                net += if o.controller == us { -value } else { value };
            }
            net <= 0
        }
        Role::Remove { destroy } if spec.rule == TargetRule::Creature => !creatures()
            .any(|o| o.controller != us && (!destroy || !o.keywords.contains(K::INDESTRUCTIBLE))),
        Role::Burn(n) if card.is_instant() && spec.rule == TargetRule::Any => {
            let lethal = i128::from(n) >= v.players[us.other().index()].life;
            let kill = creatures().any(|o| {
                o.controller != us
                    && o.toughness - o.damage <= i128::from(n)
                    && !o.keywords.contains(K::INDESTRUCTIBLE)
            });
            !lethal && !kill && !(v.active != us && v.step == Step::End)
        }
        _ => false,
    }
}

fn card_for(v: &Observation, id: CardId) -> Option<Card> {
    v.objects.iter().find(|o| o.id == id).map(|o| o.card)
}

// With mana already in the pool RustMage can combine casting, targeting
// and payment. Keep the chosen spell and only rank its offered bindings.
fn direct_target(v: &Observation, actions: &[Action], selected: usize) -> Option<usize> {
    let Action::Cast { card, .. } = actions[selected] else {
        return None;
    };
    let (_, program) = card_for(v, card)?.spell_program(None)?;
    let role = role(program, 0)?;
    actions
        .iter()
        .enumerate()
        .filter_map(|(i, action)| {
            let Action::Cast {
                card: other,
                target,
                ..
            } = *action
            else {
                return None;
            };
            if other != card {
                return None;
            }
            let value = match target {
                Some(t) => score_target(v, role, t)?,
                None => 0,
            };
            Some((value, i == selected, i))
        })
        .max()
        .map(|(_, _, i)| i)
}

pub fn choose(v: &Observation, actions: &[Action], base: usize) -> Option<usize> {
    match actions[base] {
        Action::ChooseTarget { .. }
        | Action::ChooseTargetColor { .. }
        | Action::ChooseTargetCardType { .. }
        | Action::FinishTargets => targets(v, actions),
        Action::AnnounceCast { .. } | Action::BeginCast { .. } | Action::Cast { .. } => {
            let keep = |a: &Action| match a {
                Action::AnnounceCast { card }
                | Action::BeginCast { card, .. }
                | Action::Cast { card, .. } => !card_for(v, *card).is_some_and(|c| hold(v, c)),
                _ => true,
            };
            if !actions.contains(&Action::Pass) || keep(&actions[base]) {
                return direct_target(v, actions, base);
            }
            let filtered: Vec<_> = actions.iter().filter(|a| keep(a)).cloned().collect();
            let i = rustmage::policy::smoke_index_from_observation(v, &filtered);
            let i = direct_target(v, &filtered, i).unwrap_or(i);
            actions.iter().position(|a| *a == filtered[i])
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn different_effects_per_target_group() {
        let (_, p) = Card::from_name("Together as One")
            .unwrap()
            .spell_program(None)
            .unwrap();
        assert_eq!(role(p, 0), Some(Role::Benefit));
        assert_eq!(role(p, 1), Some(Role::Disrupt));
    }

    #[test]
    fn recognizes_typed_programs_without_names() {
        for (name, expected) in [
            ("Shock", Role::Burn(2)),
            ("Giant Growth", Role::Pump),
            ("Negate", Role::Counter),
            ("Day of Judgment", Role::Sweep { exile: false }),
            ("Murder", Role::Remove { destroy: true }),
        ] {
            let (_, p) = Card::from_name(name).unwrap().spell_program(None).unwrap();
            assert_eq!(role(p, 0), Some(expected));
        }
    }
}
