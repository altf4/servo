// Injected as a child module of belief_rl only in the experimental player.
use super::*;
use crate::bank::Law;
use std::io::Write;

const GRID: [[f64; 2]; 12] = [
    [0., 0.],
    [0., 0.25],
    [0., 0.75],
    [0.05, 0.],
    [0.05, 0.25],
    [0.05, 0.75],
    [0.15, 0.],
    [0.15, 0.25],
    [0.15, 0.75],
    [0.30, 0.],
    [0.30, 0.25],
    [0.30, 0.75],
];

// The native sampler applies additive copy and family corrections in log space.
// Evaluate three basis laws per prefix and recombine to avoid 12 GRU passes.
fn calibration_scores(reader: &mut Belief, x: &Prefix) -> Result<[f64; GRID.len()]> {
    let v = diagnostic_evidence(x);
    let mut memory = Memory::default();
    let mut cache = Cache::default();
    let mut law = |pair| -> Result<Law> {
        reader.bank.calibration_basis(pair);
        Ok(reader
            .forecast(&mut memory, &mut cache, x.events.as_chunks::<37>().0, &v)?
            .law)
    };
    let base = law([0., 0.])?;
    let copy = law([0.3, 0.])?;
    let family = law([0., 0.75])?;
    if base.ids != copy.ids || base.ids != family.ids {
        return Err("calibration changed the shortlist".into());
    }
    let mut target = vec![0.; crate::reader::THRESHOLDS];
    let mut ordinal = 0;
    for (i, &id) in x.main.iter().enumerate() {
        ordinal = if i == 0 || x.main[i - 1] != id {
            1
        } else {
            ordinal + 1
        };
        if let Some(j) = reader.bank.copy_coordinate(id, ordinal) {
            target[j] = 1.;
        }
    }
    let mut result = [0.; GRID.len()];
    for (k, [c, f]) in GRID.into_iter().enumerate() {
        let mut logs = Vec::with_capacity(base.p.len());
        for (j, &p) in base.p.iter().enumerate() {
            let a = p.ln();
            logs.push(a + (copy.p[j].ln() - a) * (c / 0.3) + (family.p[j].ln() - a) * (f / 0.75));
        }
        let ps = crate::bank::normalize(logs)?;
        let mut estimate = vec![0f64; crate::reader::THRESHOLDS];
        for (&id, p) in base.ids.iter().zip(ps) {
            for j in reader.bank.calibration_indices(id) {
                estimate[j] += p;
            }
        }
        // Include truth coordinates outside the training vocabulary in the constant term.
        result[k] = 1.
            + estimate
                .iter()
                .zip(&target)
                .map(|(p, q)| p * (p - 2. * q))
                .sum::<f64>()
                / x.main.len() as f64;
    }
    Ok(result)
}

#[derive(Default)]
struct FaceScores {
    slots: usize,
    prefixes: usize,
    brier: [f64; 2],
    excluded: BTreeMap<String, usize>,
}
impl FaceScores {
    fn score(&mut self, reader: &Belief, x: &Prefix, seed: u64) -> Result<()> {
        let v = diagnostic_evidence(x);
        let mut memory = Memory::default();
        let f = reader.forecast(
            &mut memory,
            &mut Cache::default(),
            x.events.as_chunks::<37>().0,
            &v,
        )?;
        let mut scores = [0.; 2];
        let mut counts = vec![BTreeMap::new(); x.faces.len()];
        for (method, score) in scores.iter_mut().enumerate() {
            for c in &mut counts {
                c.clear();
            }
            for draw in 0..64 {
                let mut rng = Rng::seeded(stream(seed, draw) as u128);
                let guess = reader.draw(&f, &v, &memory, &mut rng, method == 1)?;
                for (key, id) in guess.faces {
                    *counts[key.card as usize].entry(id).or_insert(0u32) += 1;
                }
            }
            for (j, slot) in x.faces.iter().enumerate() {
                if slot.2.is_some() {
                    continue;
                }
                let truth = x.hidden[j];
                counts[j].entry(truth).or_insert(0);
                for (&id, &n) in &counts[j] {
                    let wrong = f64::from(if id == truth { 64 - n } else { n });
                    *score += wrong * (wrong - 1.) / (64. * 63.);
                }
            }
        }
        self.slots += x.faces.iter().filter(|s| s.2.is_none()).count();
        self.prefixes += 1;
        self.brier[0] += scores[0];
        self.brier[1] += scores[1];
        Ok(())
    }

    fn report(&self) -> Value {
        let avg = |k: usize| (self.slots > 0).then(|| self.brier[k] / self.slots as f64);
        json!({"slots":self.slots,"prefixes":self.prefixes,"reader_brier":avg(0),
               "uniform_brier":avg(1),"excluded":self.excluded})
    }
}

fn average(rows: &[[f64; 4]]) -> Value {
    if rows.is_empty() {
        return Value::Null;
    }
    let avg = |i: usize| rows.iter().map(|r| r[i]).sum::<f64>() / rows.len() as f64;
    json!({"hand_overlap":avg(0),"hand_copy_brier":avg(1),"deck_overlap":avg(2),"deck_copy_brier":avg(3)})
}

pub(crate) fn run(assets: &Path, paths: &Path, out: &Path, calibrate: bool) -> Result<()> {
    let games: Vec<PathBuf> = crate::net::json(paths)?;
    if games.is_empty()
        || games.iter().collect::<std::collections::HashSet<_>>().len() != games.len()
    {
        return Err("empty or duplicated reader schedule".into());
    }
    crate::assets::manifest(assets)?;
    let dir = assets.parent().ok_or("missing model folder")?;
    let mut reader = crate::assets::Loaded::new(assets, &dir.join("outcome-v1"))?.belief;
    let mut excluded = BTreeMap::<String, usize>::new();
    let mut rows = Vec::new();
    let mut uniform = Vec::new();
    let mut learned = Vec::new();
    let mut faces = FaceScores::default();
    let mut totals = [[0f64; GRID.len()]; 6];
    let mut counts = [0usize; 6];
    let mut prefixes = 0;
    for (i, path) in games.iter().enumerate() {
        let mut shard: Shard = crate::net::json(path)?;
        let seed = stream(42, i as u64);
        prefixes += shard.samples.len();
        for (j, x) in shard.samples.iter().enumerate() {
            if !x.valid() || x.main.is_empty() {
                return Err("invalid belief evaluation prefix".into());
            }
            if !calibrate
                && x.faces.iter().any(|q| q.2.is_none())
                && let Err(e) = faces.score(&reader, x, stream(seed, j as u64))
            {
                *faces.excluded.entry(e).or_default() += 1;
            }
        }
        shard.samples.retain(|x| x.hand.len() > x.known_hand.len());
        if shard.samples.is_empty() {
            *excluded.entry("no_unknown_hand".into()).or_default() += 1;
            continue;
        }
        let mut rng = Rng::seeded(seed as u128);
        let x = &shard.samples[rng.index(shard.samples.len())];
        if calibrate {
            match calibration_scores(&mut reader, x) {
                Err(e) => *excluded.entry(e).or_default() += 1,
                Ok(scores) => {
                    let band = [1, 2, 3, 6, 10].partition_point(|&n| n <= x.shown.len());
                    counts[band] += 1;
                    for (a, b) in totals[band].iter_mut().zip(scores) {
                        *a += b;
                    }
                }
            }
        } else {
            let pair = evaluate(&reader, x, seed, false)
                .and_then(|a| evaluate(&reader, x, seed, true).map(|b| (a, b)));
            match pair {
                Err(e) => *excluded.entry(e).or_default() += 1,
                Ok((a, b)) => {
                    if (a[3] - b[3]).abs() > 1e-12 {
                        return Err("reader/uniform decks differ".into());
                    }
                    learned.push(a);
                    uniform.push(b);
                    rows.push(json!({"game":i,"turn":x.state()[0],"reader":a,"uniform":b}));
                }
            }
        }
    }
    let mut report = if calibrate {
        let corrections = totals
            .iter()
            .zip(counts)
            .map(|(s, n)| {
                // No tuning on tiny bands. Ties go to the first, weakest correction.
                if n < 32 {
                    return GRID[0];
                }
                GRID[(0..GRID.len())
                    .min_by(|&i, &j| s[i].total_cmp(&s[j]))
                    .unwrap()]
            })
            .collect::<Vec<_>>();
        json!({"samples":counts.iter().sum::<usize>(),"grid":GRID,"counts":counts,
               "deck_brier_sums":totals,"corrections":corrections,"min_per_band":32})
    } else {
        json!({"samples":learned.len(),"reader":average(&learned),"uniform":average(&uniform),
               "faces":faces.report(),"draws":64,"rows":rows,
               "columns":["hand_overlap","hand_copy_brier","deck_overlap","deck_copy_brier"]})
    };
    report["games"] = json!(games.len());
    report["prefixes"] = json!(prefixes);
    report["excluded"] = json!(excluded);
    report["schedule_sha256"] = json!(crate::assets::digest(paths)?);
    report["manifest_sha256"] = json!(crate::assets::digest(&assets.join("manifest.json"))?);
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(io)?;
    serde_json::to_writer(&mut f, &report).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(io)?;
    println!(
        "Reader panel {} games, {} prefixes, {} selected",
        games.len(),
        prefixes,
        report["samples"]
    );
    if report["samples"].as_u64().unwrap_or(0) == 0 {
        return Err("no supported reader samples".into());
    }
    Ok(())
}
