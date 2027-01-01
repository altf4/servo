//! Compact v6 CSR minibatch. Index and float buffers each cross the Python
//! boundary in one block. The field sequence is checked against policy.py.
use crate::{Result, Session};
#[repr(usize)]
#[derive(Clone, Copy)]
enum I {
    NCol,
    NRow,
    NMap,
    LCol,
    LRow,
    LMap,
    CCol,
    CRow,
    CMap,
    EdgeA,
    EdgeB,
    Relation,
    PoolNode,
    PoolId,
    PoolFactor,
    Card,
    Base,
    Context,
    Role,
    Slot,
    RefMove,
    RefNode,
    MoveFactor,
    FactorDecision,
    Selected,
    Padded,
    Count,
}
use I::*;
#[repr(usize)]
#[derive(Clone, Copy)]
enum F {
    Node,
    Local,
    Ctx,
    Refs,
    Inv,
    Present,
    Prior,
    OldLog,
    Advantage,
    Weight,
    Count,
}
use F::{Advantage, Ctx, Inv, Local, Node, OldLog, Present, Prior, Refs, Weight};

#[derive(Default)]
pub struct Packed {
    index: Vec<i32>,
    real: Vec<f32>,
    idx: [Vec<i32>; I::Count as usize],
    floats: [Vec<f32>; F::Count as usize],
    meta: Vec<i64>,
    map: [Vec<i32>; 3],
}
pub fn pack(s: &mut Session, order: &[usize]) -> Result<()> {
    let d = &s.data;
    let out = &mut s.buf;
    if order.is_empty() || order.iter().any(|&i| i >= d.decisions.len()) {
        return Err("invalid minibatch ids".into());
    }
    let width = order
        .iter()
        .flat_map(|&i| &d.graphs[d.decisions[i].factors.clone()])
        .map(|g| g.prior.len())
        .max()
        .unwrap();
    if width > 65536 {
        return Err("oversized conditional menu".into());
    }
    let z = &mut out.idx;
    let r = &mut out.floats;
    for v in z.iter_mut() {
        v.clear();
    }
    for v in r.iter_mut() {
        v.clear();
    }
    let mut node = 0i32;
    let mut action = 0i32;
    let mut factor = 0i32;
    let mut unique = [0i32; 3];
    let maps = &mut out.map;
    for (m, b) in maps.iter_mut().zip(&d.bags) {
        m.resize(b.rows.len(), -1);
        m.fill(-1);
    }
    for (i, &id) in order.iter().enumerate() {
        let dec = &d.decisions[id];
        r[Advantage as usize].push(dec.advantage);
        if !s.weights.is_empty() {
            r[Weight as usize].push(s.weights[id]);
        }
        for g in &d.graphs[dec.factors.clone()] {
            let slots = z[Card as usize].len() as i32;
            let moves = g.prior.len() as i32;
            for (j, (cols, dest, map, wt)) in [
                (NCol, NRow, NMap, Node),
                (LCol, LRow, LMap, Local),
                (CCol, CRow, CMap, Ctx),
            ]
            .into_iter()
            .enumerate()
            {
                for &k in g.i(3 * j) {
                    let row = k as usize;
                    let dst = &mut maps[j][row];
                    if *dst < 0 {
                        *dst = unique[j];
                        unique[j] += 1;
                        let both = &d.bags[j].rows[row];
                        let (c, w) = both.split_at(both.len() / 2);
                        z[cols as usize].extend_from_slice(c);
                        z[dest as usize].extend(std::iter::repeat_n(*dst, c.len()));
                        r[wt as usize].extend(w.iter().map(|&x| f32::from_bits(x as u32)));
                    }
                    z[map as usize].push(*dst);
                }
            }
            let n = g.i(18)[0];
            r[Inv as usize].push(1. / n.max(1) as f32);
            z[PoolNode as usize].extend(node + 1..node + 1 + n);
            z[PoolId as usize].extend(slots + 1..slots + 1 + n);
            z[PoolFactor as usize].extend(std::iter::repeat_n(factor, n as usize));
            z[Card as usize].extend_from_slice(g.i(13));
            z[Base as usize].extend(g.i(14).iter().map(|x| node + x));
            r[Present as usize].push(0.);
            r[Present as usize].extend(std::iter::repeat_n(1., g.i(13).len() - 1));
            z[Context as usize].push(slots + g.i(18)[3]);
            z[Role as usize].extend(g.i(9).iter().map(|x| node + x));
            z[Slot as usize].extend(g.i(15).iter().map(|x| slots + x));
            for &[a, b, k] in g.i(10).as_chunks::<3>().0 {
                z[EdgeA as usize].push(node + a);
                z[EdgeB as usize].push(node + b);
                z[Relation as usize].push(k);
            }
            for &[a, b] in g.i(11).as_chunks::<2>().0 {
                z[RefMove as usize].push(action + a);
                z[RefNode as usize].push(node + b + 1);
            }
            r[Refs as usize].extend(g.i(12).iter().map(|&x| f32::from_bits(x as u32)));
            z[MoveFactor as usize].extend(std::iter::repeat_n(factor, moves as usize));
            z[FactorDecision as usize].push(i as i32);
            z[Selected as usize].push(action + g.chosen as i32);
            let off = factor.checked_mul(width as i32).ok_or("menu overflow")?;
            z[Padded as usize].extend(off..off + moves);
            r[Prior as usize].extend(g.prior.iter().map(|&p| p as f32));
            if s.weights.is_empty() {
                r[OldLog as usize].extend(
                    g.prior
                        .iter()
                        .map(|&p| p.max(f64::MIN_POSITIVE).ln() as f32),
                );
            }
            node += g.i(0).len() as i32;
            action += moves;
            factor += 1;
        }
    }
    out.meta.clear();
    out.meta
        .extend([node as i64, action as i64, factor as i64, width as i64]);
    out.meta.extend(unique.map(i64::from));
    out.index.clear();
    out.real.clear();
    for v in z.iter() {
        out.meta.push(v.len() as i64);
        out.index.extend_from_slice(v);
    }
    for v in r.iter() {
        out.meta.push(v.len() as i64);
        out.real.extend_from_slice(v);
    }
    Ok(())
}

impl Packed {
    pub fn pointers(&self) -> [*const u8; 3] {
        [
            self.meta.as_ptr().cast(),
            self.index.as_ptr().cast(),
            self.real.as_ptr().cast(),
        ]
    }
}
