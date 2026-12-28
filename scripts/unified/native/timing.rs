//! Instrumented binary only. One fork per game, one thread per search. Nested
//! rollout calls belong to the model planning the move, including predictions
//! for the simulated opponent. Keep exact samples for small diagnostic panels.
use std::{cell::RefCell, collections::BTreeMap, os::raw::c_long};

#[repr(C)]
#[derive(Default)]
struct Timespec {
    seconds: c_long,
    nanos: c_long,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

fn now() -> u64 {
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3; // Linux
    let mut ts = Timespec::default();
    // SAFETY: ts is writable and has the Linux x86-64 C timespec layout.
    assert_eq!(
        unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) },
        0
    );
    ts.seconds as u64 * 1_000_000_000 + ts.nanos as u64
}

#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
pub(crate) struct Series {
    rows: usize,
    ns: Vec<u64>,
}
pub(crate) type Counters = [BTreeMap<String, Series>; 2];
thread_local! {
    static GAME: RefCell<(usize, Counters)> = RefCell::new(Default::default());
}

pub(crate) fn select(is_opponent: bool) {
    GAME.with_borrow_mut(|g| g.0 = usize::from(is_opponent));
}
pub(crate) fn take() -> Counters {
    GAME.with_borrow_mut(|g| std::mem::take(&mut g.1))
}

pub(crate) struct Timer(&'static str, usize, u64);
pub(crate) fn start(name: &'static str, rows: usize) -> Timer {
    Timer(name, rows, now())
}
impl Drop for Timer {
    fn drop(&mut self) {
        if self.1 == 0 {
            return;
        }
        let ns = now() - self.2;
        GAME.with_borrow_mut(|(seat, roles)| {
            let role = &mut roles[*seat];
            let series = if let Some(series) = role.get_mut(self.0) {
                series
            } else {
                role.entry(self.0.into()).or_default()
            };
            series.rows += self.1;
            series.ns.push(ns);
        });
    }
}

#[test]
fn timers_preserve_roles_and_ignore_empty_batches() {
    take();
    select(false);
    drop(start("actor", 3));
    select(true);
    drop(start("actor", 0));
    drop(start("search", 1));
    let [first, second] = take();
    assert_eq!(first["actor"].rows, 3);
    assert_eq!(first["actor"].ns.len(), 1);
    assert_eq!(second["search"].rows, 1);
    assert!(!second.contains_key("actor"));
    assert!(take().iter().all(BTreeMap::is_empty));
}
