//! Deterministic Servo baselines. Only the acting seat's observation and
//! offered actions enter the policy. The match host owns all game state.
use rustmage::{Action, Observation, Step};
mod combat;
mod damage;
mod mana;
mod tactics;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// RustMage's deck-independent smoke policy, unchanged.
    Smoke,
    /// Evaluate groups of blockers against the entire incoming attack.
    Defense,
    /// Also plan group attacks, return damage and lethal assignments.
    Combat,
    /// Also evaluate opening hands and land sequencing.
    Mana,
    /// Also time and target common spell effects.
    Tactics,
}

/// The full v2 candidate. Stages are also public for head-to-head evaluation.
pub const BASELINE_V2: Stage = Stage::Tactics;

/// Choose an index in the supplied actor's non-empty legal menu. A host may
/// pass a filtered menu, so never dispatch an index from a different view.
pub fn choose(stage: Stage, view: &Observation, actions: &[Action]) -> usize {
    assert_eq!(view.actor, Some(view.viewer), "expected acting seat");
    assert!(!actions.is_empty(), "expected non-empty menu");
    if actions.len() == 1 {
        return 0;
    }
    if stage >= Stage::Defense
        && view.decision == "blockers"
        && let Some(i) = combat::block(view, actions)
    {
        return i;
    }
    if stage >= Stage::Combat {
        if view.decision == "attackers"
            && let Some(i) = combat::attack(view, actions)
        {
            return i;
        }
        if view.damage_assignment.is_some()
            && let Some(i) = combat::assign(view, actions)
        {
            return i;
        }
    }
    if stage >= Stage::Mana
        && let Some(i) = mana::choose(view, actions)
    {
        return i;
    }
    let base = rustmage::policy::smoke_index_from_observation(view, actions);
    if stage >= Stage::Tactics
        && let Some(i) = tactics::choose(view, actions, base)
    {
        return i;
    }
    base
}

/// One per seat per game. Avoid retrying the same announcement indefinitely
/// after a failed payment, or looping on free activations. Keep this guard
/// identical across all ablations, including the smoke reference.
#[derive(Default)]
pub struct Pilot {
    window: Option<(u32, Step)>,
    attempts: Vec<Action>,
    passes: usize,
}

impl Pilot {
    pub fn select(&mut self, stage: Stage, view: &Observation) -> usize {
        let actions = &view.actions;
        let i = choose(stage, view, actions);
        let Some(pass) = actions.iter().position(|a| *a == Action::Pass) else {
            return i;
        };
        let window = Some((view.turn, view.step));
        if window != self.window {
            self.window = window;
            self.attempts.clear();
        }
        if i == pass {
            return i;
        }
        if self.attempts.len() >= 24
            || self.attempts.iter().filter(|a| **a == actions[i]).count() >= 3
        {
            self.passes += 1;
            return pass;
        }
        self.attempts.push(actions[i].clone());
        i
    }

    pub fn guarded_passes(&self) -> usize {
        self.passes
    }
}
