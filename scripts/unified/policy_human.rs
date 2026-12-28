//! Map the certified v6 BC shard's ragged arrays into the same interned
//! observation layout used by PPO. Only positive and sample_weight are targets.
use super::*;

pub fn shard(a: &[&[i32]]) -> Result<(Data, Vec<f32>)> {
    let [
        nodes,
        moves,
        edges,
        refs,
        ids,
        board,
        role,
        edge,
        pairs,
        weights,
        card,
        base,
        slot,
        context,
        positive,
        weight,
        sparse @ ..,
    ] = a
    else {
        return Err("missing human arrays".into());
    };
    let mut d = Data::default();
    let n = weight.len();
    let valid = |z: &[i32], m: usize, total: usize| {
        z.len() == m + 1 && z[0] == 0 && z.is_sorted() && z[m] as usize == total
    };
    if n == 0
        || sparse.len() != 12
        || !valid(nodes, n, board.len())
        || !valid(moves, n, positive.len())
        || !valid(ids, n, card.len())
        || !valid(edges, n, edge.len() / 3)
        || !valid(refs, n, weights.len())
        || pairs.len() != weights.len() * 2
        || edge.len() % 3 != 0
        || card.len() != base.len()
        || context.len() != n
        || role.len() != 3 * positive.len()
        || slot.len() != role.len()
        || card.iter().any(|&x| !(0..18264).contains(&x))
        || weights
            .iter()
            .any(|&x| !f32::from_bits(x as u32).is_finite())
    {
        return Err("bad human array lengths or ids".into());
    }
    for (j, chunk) in sparse.chunks_exact(4).enumerate() {
        let [rows, splits, cols, values] = chunk else {
            unreachable!()
        };
        let cap = [748, 41805, 632][j];
        if splits.is_empty()
            || !valid(splits, splits.len() - 1, cols.len())
            || cols.len() != values.len()
            || rows.len() != [board.len(), positive.len(), n][j]
            || rows.iter().any(|&r| r as usize >= splits.len() - 1)
            || cols.iter().any(|&k| !(0..cap).contains(&k))
            || values
                .iter()
                .any(|&x| !f32::from_bits(x as u32).is_finite())
        {
            return Err(format!("invalid human sparse rows {j}"));
        }
        for range in splits.windows(2) {
            let r = range[0] as usize..range[1] as usize;
            let mut both = Vec::with_capacity(2 * r.len());
            both.extend_from_slice(&cols[r.clone()]);
            both.extend_from_slice(&values[r]);
            d.bags[j].rows.push(both.into());
        }
    }
    let mut all_weights = Vec::with_capacity(n);
    for j in 0..n {
        let range = |s: &[i32]| s[j] as usize..s[j + 1] as usize;
        let b = range(nodes);
        let m = range(moves);
        let t = range(ids);
        let e = range(edges);
        let r = range(refs);
        let count = board[b.clone()].iter().filter(|&&x| x == 1).count();
        let w = f32::from_bits(weight[j] as u32);
        let mask = &positive[m.clone()];
        let npos = mask.iter().filter(|&&x| x == 1).count();
        if count >= b.len()
            || count >= t.len()
            || m.len() < 2
            || npos == 0
            || npos == m.len()
            || !w.is_finite()
            || w <= 0.
            || board[b.clone()]
                .iter()
                .enumerate()
                .any(|(i, &x)| x != i32::from(i > 0 && i <= count))
            || mask.iter().any(|&x| x != 0 && x != 1)
            || !(t.clone()).contains(&(context[j] as usize))
        {
            return Err(format!(
                "invalid human nodes, target set, weight or context at {j}"
            ));
        }
        let mut buf = Vec::with_capacity(
            2 * b.len() + 8 * m.len() + 2 * t.len() + 3 * e.len() + 3 * r.len() + 5,
        );
        let mut off = [0u32; 20];
        buf.extend_from_slice(&sparse[0][b.clone()]);
        off[1..4].fill(buf.len() as u32);
        buf.extend_from_slice(&sparse[4][m.clone()]);
        off[4..7].fill(buf.len() as u32);
        buf.push(sparse[8][j]);
        off[7..10].fill(buf.len() as u32);
        let roles = &role[3 * m.start..3 * m.end];
        let relations = &edge[3 * e.start..3 * e.end];
        let refpairs = &pairs[2 * r.start..2 * r.end];
        let slots = &slot[3 * m.start..3 * m.end];
        if roles.iter().any(|&x| x as usize >= b.len())
            || relations
                .as_chunks::<3>()
                .0
                .iter()
                .any(|&[x, y, k]| x as usize >= b.len() || y as usize >= b.len() || k as usize >= 4)
            || refpairs
                .as_chunks::<2>()
                .0
                .iter()
                .any(|&[x, y]| x as usize >= m.len() || y as usize >= b.len() - 1)
            || base[t.clone()].iter().any(|&x| !b.contains(&(x as usize)))
            || slots.iter().any(|&x| !t.contains(&(x as usize)))
        {
            return Err(format!("cross-example reference at {j}"));
        }
        buf.extend_from_slice(roles);
        off[10] = buf.len() as u32;
        buf.extend_from_slice(relations);
        off[11] = buf.len() as u32;
        buf.extend_from_slice(refpairs);
        off[12] = buf.len() as u32;
        buf.extend_from_slice(&weights[r]);
        off[13] = buf.len() as u32;
        buf.extend_from_slice(&card[t.clone()]);
        off[14] = buf.len() as u32;
        buf.extend(base[t.clone()].iter().map(|i| i - b.start as i32));
        off[15] = buf.len() as u32;
        buf.extend(slots.iter().map(|i| i - t.start as i32));
        off[16..19].fill(buf.len() as u32);
        buf.extend([count as i32, 0, 0, context[j] - t.start as i32]);
        off[19] = buf.len() as u32;
        // For supervised rows only, store the binary label in the per-option
        // vector. Never treat this vector as a policy or pass it to the actor.
        d.graphs.push(Graph {
            chosen: 0,
            prior: mask.iter().map(|&x| x as f64).collect(),
            offsets: off,
            buf: buf.into_boxed_slice(),
        });
        d.decisions.push(Decision {
            factors: j..j + 1,
            seat: 0,
            outcome: 0.,
            flags: 0,
            old_value: 0.,
            advantage: 0.,
        });
        all_weights.push(w);
    }
    Ok((d, all_weights))
}
