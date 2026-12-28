//! Python owns all tensors, the session owns packed observations. The bridge
//! calls exactly the collector's Rust actor when computing deployed scores.
#![allow(dead_code)]
mod actor;
#[path = "policy_batch.rs"]
mod batch;
mod encoder;
mod hand;
mod net;
mod rng;
use crate::ppo::data::Data;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::{CStr, CString, c_char},
    path::PathBuf,
    slice,
};
type Result<T> = std::result::Result<T, String>;
#[path = "ppo_data.rs"]
pub mod data;
#[path = "ppo_replay.rs"]
mod replay;
mod ppo {
    pub use crate::data;
}

struct Session {
    data: Data,
    weights: Vec<f32>,
    buf: batch::Packed,
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}
fn invoke(f: impl FnOnce() -> Result<()>) -> *const c_char {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .unwrap_or_else(|_| Err("native policy adapter panic".into()));
    match result {
        Ok(()) => std::ptr::null(),
        Err(e) => ERROR.with(|slot| {
            *slot.borrow_mut() = CString::new(e.replace('\0', " ")).unwrap();
            slot.borrow().as_ptr()
        }),
    }
}
unsafe fn json<T: serde::de::DeserializeOwned>(p: *const c_char) -> Result<T> {
    serde_json::from_slice(unsafe { CStr::from_ptr(p) }.to_bytes()).map_err(|e| e.to_string())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn v6_human(
    src: *const *const i32,
    sizes: *const usize,
    out: *mut *mut Session,
) -> *const c_char {
    invoke(|| unsafe {
        let a = slice::from_raw_parts(src, 28)
            .iter()
            .zip(slice::from_raw_parts(sizes, 28))
            .map(|(&p, &n)| slice::from_raw_parts(p, n))
            .collect::<Vec<_>>();
        let (data, weights) = data::human::shard(&a)?;
        *out = Box::into_raw(Box::new(Session {
            data,
            weights,
            buf: Default::default(),
        }));
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn v6_ppo(
    paths: *const c_char,
    stats: *mut f64,
    out: *mut *mut Session,
) -> *const c_char {
    invoke(|| unsafe {
        let files: Vec<PathBuf> = json(paths)?;
        let mut data = Data::load_for(&files, true)?;
        let (mean, sd) = data.gae(false)?;
        let counters = [
            data.games.len() as f64,
            data.decisions.len() as f64,
            data.graphs.len() as f64,
            data.graphs.iter().map(|g| g.prior.len()).sum::<usize>() as f64,
            mean,
            sd,
            data.allocated_bytes() as f64,
            data.decisions.iter().filter(|d| d.flags & 1 != 0).count() as f64,
        ];
        slice::from_raw_parts_mut(stats, counters.len()).copy_from_slice(&counters);
        *out = Box::into_raw(Box::new(Session {
            data,
            weights: vec![],
            buf: Default::default(),
        }));
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn v6_close(s: *mut Session) {
    unsafe { drop(Box::from_raw(s)) };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn v6_pack(
    s: *mut Session,
    ids: *const usize,
    n: usize,
    out: *mut *const u8,
) -> *const c_char {
    invoke(|| unsafe {
        let session = &mut *s;
        batch::pack(session, slice::from_raw_parts(ids, n))?;
        slice::from_raw_parts_mut(out, 3).copy_from_slice(&session.buf.pointers());
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn v6_scores(
    s: *const Session,
    ids: *const usize,
    n: usize,
    layout: *const c_char,
    src: *const f32,
    len: usize,
    verify: bool,
    out: *mut f32,
    count: usize,
) -> *const c_char {
    invoke(|| unsafe {
        let sess = &*s;
        if verify && !sess.weights.is_empty() {
            return Err("BC labels cannot be replayed as probabilities".into());
        }
        let rows: BTreeMap<String, (usize, Vec<usize>)> = json(layout)?;
        let src = slice::from_raw_parts(src, len);
        let mut tables = net::Weights::from_iter(rows.into_iter().map(|(k, (off, dims))| {
            let end = off + dims.iter().product::<usize>();
            (k, (dims, src[off..end].to_vec()))
        }));
        let actor = actor::Actor::load(&mut tables)?;
        tables.check_empty()?;
        let scores = replay::batch(&actor, &sess.data, slice::from_raw_parts(ids, n), verify)?;
        if scores.len() != count {
            return Err("native output count".into());
        }
        slice::from_raw_parts_mut(out, count).copy_from_slice(&scores);
        Ok(())
    })
}
