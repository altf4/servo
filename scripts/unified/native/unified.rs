//! Host-side collection only. Neither a complete-hand value row nor an
//! opponent label is ever passed back to the pilot or the planner.
use super::{
    Arc, Catalog, Deal, DefaultHasher, File, Hasher, Instant, Loaded, Mode, Outcome, Path, Player,
    Result, Rng, Seat, Settings, Table, Trace, Transition, Value, Write, batch_summary, digest, fs,
    io, json, leaf, load, manifest, profile, save, stream,
};
use crate::{leaf::Projection, pool};
use rustmage::{Game, Observation};
use std::process::Command;

const BUILD: &str = "@BUILD@";
const CAP: usize = 72;
const WARMUP: u64 = 0x7761726d7570;
const PPO: u64 = 0x70706f;
const POLICY: u64 = 0x706f6c;
const PLAN: u64 = 0x706c616e;

struct Reservoir {
    rng: Rng,
    rows: Vec<Vec<u8>>,
    seen: usize,
}
impl Reservoir {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng::seeded(seed.into()),
            rows: vec![],
            seen: 0,
        }
    }
    fn offer(&mut self, make: impl FnOnce() -> Result<Vec<u8>>) -> Result<()> {
        self.seen += 1;
        let idx = if self.seen <= CAP {
            self.seen - 1
        } else {
            self.rng.index(self.seen)
        };
        if idx < CAP {
            let row = make().map_err(|e| format!("tape: view {e}"))?;
            if idx == self.rows.len() {
                self.rows.push(row)
            } else {
                self.rows[idx] = row
            }
        }
        Ok(())
    }
    fn keep(&mut self, n: usize) {
        if self.rows.len() > n {
            self.rng.shuffle(&mut self.rows);
            self.rows.truncate(n);
        }
    }
}

pub(crate) struct Views {
    priority: Reservoir,
    prompts: Reservoir,
    leaves: Reservoir,
    last: Option<u64>,
}
impl Views {
    fn new(seed: u64) -> Self {
        Self {
            priority: Reservoir::new(stream(seed, 0x707269)),
            prompts: Reservoir::new(stream(seed, 0x70726d)),
            leaves: Reservoir::new(stream(seed, 0x1eaf)),
            last: None,
        }
    }
    /// Same boundary and adjacent duplicate rule as rl::Positions.
    pub(crate) fn full(&mut self, p: &Projection, g: &Game, v: &Observation) -> Result<()> {
        if !leaf::boundary(v) {
            return Ok(());
        }
        let mut h = DefaultHasher::new();
        h.write(
            &serde_json::to_vec(&(
                v.turn,
                &v.step,
                v.stack.len(),
                v.players.each_ref().map(|p| {
                    (
                        p.life,
                        p.hand_count,
                        p.lands_entered_this_turn,
                        p.spells_cast_this_turn,
                    )
                }),
            ))
            .unwrap(),
        );
        let key = h.finish();
        if self.last == Some(key) {
            return Ok(());
        }
        self.last = Some(key);
        self.leaves.offer(|| p.training_row(g, v, true))
    }
    pub(crate) fn visible(&mut self, p: &Projection, g: &Game, v: &Observation) -> Result<()> {
        let rows = if v.decision == "priority" {
            &mut self.priority
        } else {
            &mut self.prompts
        };
        rows.offer(|| p.training_row(g, v, false))
    }
    fn balance(&mut self) {
        // Reserve 36 places for each stratum. Give unused places to the other.
        self.priority
            .keep(CAP - self.prompts.rows.len().min(CAP / 2));
        self.prompts.keep(CAP - self.priority.rows.len());
    }
    fn save(&mut self, path: &Path) -> Result<()> {
        self.balance();
        let mut out = std::io::BufWriter::new(File::create(path).map_err(io)?);
        for r in [&self.priority, &self.prompts, &self.leaves] {
            for row in &r.rows {
                out.write_all(row).map_err(io)?;
            }
        }
        out.flush().map_err(io)
    }
}

fn play(
    model: &Arc<Loaded>,
    catalog: &Catalog,
    cfg: &Settings,
    d: &Deal,
    path: &Path,
    plan_seed: u64,
) -> Result<Value> {
    let start = Instant::now();
    let (game, decks) = catalog.start(d)?;
    let seats = std::array::from_fn(|_| Seat::configured(model, cfg));
    let policy_seed = stream(d.seed, POLICY);
    // Keep planner randomness independent of the game's hidden seed.
    let game_index = stream(plan_seed, d.index as u64);
    let mut table = Table::start(game, decks, seats, policy_seed, game_index)?;
    let mut hash = DefaultHasher::new();
    let warmup = cfg.mode == Mode::Policy;
    let mut trace = Trace::default();
    trace.warmup = warmup;
    trace.views = Some(Views::new(d.seed));
    while let Some(player) = table.actor() {
        let revision = table.revision();
        hash.write_u64(revision);
        hash.write_usize(player.index());
        match table.step_training(player, revision, &mut trace)? {
            Transition::Paid { steps, native } => {
                hash.write_u32(steps);
                hash.write_u8(native as u8);
            }
            Transition::Played(action) => hash.write(&serde_json::to_vec(&action).unwrap()),
        }
    }
    let reward: i8 = match table.outcome().ok_or("missing outcome")? {
        Outcome::Winner(Player::P0) => 1,
        Outcome::Winner(Player::P1) => -1,
        Outcome::Draw => 0,
    };
    let mut stats = vec![];
    for seat in [Player::P0, Player::P1] {
        let st = table.stats(seat).ok_or("missing player stats")?;
        let mut errors = std::collections::BTreeMap::new();
        for error in st.attempts.iter().filter_map(|a| a.failure.as_ref()) {
            *errors.entry(error).or_insert(0usize) += 1;
        }
        stats.push(json!({"attempts":st.attempts.len(),
            "completed":st.attempts.iter().filter(|a|a.failure.is_none()).count(),
            "overrides":st.changed, "nonforced":st.nonforced, "errors":errors}));
    }
    let history = table.collection_history();
    if history.iter().any(|h| h["broken"] == "history_gap") {
        return Err("tape: history gap".into());
    }
    let (probe, controller, _) = table.finish(Player::P0);
    if warmup {
        if trace.decisions() != 0 || trace.signed() {
            return Err("tape: warmup unexpectedly recorded PPO".into());
        }
    } else {
        if !trace.signed() || trace.decisions() == 0 {
            return Err("tape: expected signed BSPPO002".into());
        }
        trace
            .save(&path.with_extension("ppo"), reward)
            .map_err(|e| format!("tape: PPO {e}"))?;
    }
    trace
        .belief
        .save(&path.with_extension("belief"))
        .map_err(|e| format!("tape: belief {e}"))?;
    let mut views = trace.views.take().unwrap();
    views
        .save(&path.with_extension("views"))
        .map_err(|e| format!("tape: values {e}"))?;
    let decisions = if warmup {
        controller.decisions
    } else {
        trace.decisions()
    };
    Ok(json!({
        "path":path, "reward":reward, "decisions":decisions, "policy_seed":policy_seed,
        "game_index":game_index, "transcript":hash.finish(), "probe":probe,
        "visible_rows":views.priority.rows.len()+views.prompts.rows.len(),
        "leaf_rows":views.leaves.rows.len(), "nonpriority_rows":views.prompts.rows.len(),
        "eligible_views":[views.priority.seen, views.prompts.seen, views.leaves.seen],
        "belief_revisions":trace.belief.revisions, "history":history, "controller":controller,
        "seats":stats, "peak_kib":crate::memory::peak(), "us":start.elapsed().as_micros() as u64
    }))
}

fn schedule_seed(warmup: bool, round: usize, domain: u64) -> u64 {
    let stage = if warmup { WARMUP } else { PPO };
    stream(stream(stream(42, stage), domain), round as u64)
}
fn schedule(c: &Catalog, seed: u64, n: usize) -> Vec<Deal> {
    c.sample(seed, n / 2)
        .into_iter()
        .filter(|d| d.learner_seat == 0)
        .enumerate()
        .map(|(i, mut d)| {
            d.index = i;
            d
        })
        .collect()
}
fn extensions(warmup: bool) -> &'static [&'static str] {
    if warmup {
        &["views", "belief"]
    } else {
        &["views", "belief", "ppo"]
    }
}

fn wave(
    model: &Arc<Loaded>,
    c: &Catalog,
    cfg: &Settings,
    schedule: &[Deal],
    jobs: &[usize],
    out: &Path,
    workers: usize,
    seconds: u64,
    plan_seed: u64,
) -> Result<Vec<Value>> {
    let warmup = cfg.mode == Mode::Policy;
    let timer = Instant::now();
    let records = out.join("games");
    let mut rows = vec![Value::Null; jobs.len()];
    let mut done = 0;
    crate::memory::trim();
    pool::run(
        jobs.len(),
        workers,
        seconds,
        &out.join("working"),
        |job| {
            let i = jobs[job];
            let row = play(
                model,
                c,
                cfg,
                &schedule[i],
                &records.join(i.to_string()),
                plan_seed,
            )?;
            serde_json::to_vec(&row).map_err(|e| e.to_string())
        },
        |job, result| {
            let i = jobs[job];
            let d = &schedule[i];
            let mut row: Value = match result {
                Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
                Err(e)
                    if e.starts_with("tape:")
                        || e.contains("training proposal")
                        || e.contains("baseline")
                        || e.contains("trajectory")
                        || e.contains("unrecorded") =>
                {
                    return Err(e);
                }
                Err(e) => json!({"error":e}),
            };
            row["index"] = json!(i);
            row["block"] = json!(d.block_id);
            row["split"] = json!(d.block_id % 10);
            row["seed"] = json!(d.seed);
            row["decks"] = json!(d.deck_variants);
            row["starter"] = json!(d.starting_player.index());
            if row.get("error").is_some() {
                // Only this worker could have created these files. The pool
                // reaped it before invoking finish, even after a timeout.
                for ext in extensions(warmup) {
                    let f = records.join(format!("{i}.{ext}"));
                    if f.try_exists().map_err(io)? {
                        fs::remove_file(f).map_err(io)?;
                    }
                }
            }
            rows[job] = row;
            done += 1;
            if done % 100 == 0 || done == jobs.len() {
                println!(
                    "collection {done}/{} {:.1}s",
                    jobs.len(),
                    timer.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    // Hash the finished files in one pass. Use local numerical names so
    // neither command length nor filename escaping depends on the run path.
    let mut names = vec![];
    for row in &mut rows {
        if row.get("error").is_some() {
            continue;
        }
        let i = row["index"].as_u64().unwrap();
        let mut n = 0;
        for ext in extensions(warmup) {
            let name = format!("{i}.{ext}");
            let size = fs::metadata(records.join(&name)).map_err(io)?.len();
            row["sizes"][ext] = json!(size);
            n += size;
            names.push(name);
        }
        row["bytes"] = json!(n);
    }
    if !names.is_empty() {
        let hashes = Command::new("sha256sum")
            .current_dir(&records)
            .args(&names)
            .output()
            .map_err(io)?;
        if !hashes.status.success() {
            return Err("could not hash tapes".into());
        }
        let hashes = String::from_utf8(hashes.stdout).map_err(|e| e.to_string())?;
        let mut hashes = hashes.lines();
        let mut names = names.iter();
        for row in &mut rows {
            if row.get("error").is_some() {
                continue;
            }
            for ext in extensions(warmup) {
                let (hash, name) = hashes
                    .next()
                    .and_then(|l| l.split_once("  "))
                    .ok_or("missing tape hash")?;
                if hash.len() != 64 || names.next().map(String::as_str) != Some(name) {
                    return Err("unexpected tape hash".into());
                }
                row["sha256"][ext] = json!(hash);
            }
        }
        if hashes.next().is_some() || names.next().is_some() {
            return Err("unexpected tape count".into());
        }
    }
    Ok(rows)
}

fn admit(warmup: bool, rows: &mut [Value]) -> [usize; 10] {
    let mut missing = [0; 10];
    for pair in rows.chunks_exact_mut(2) {
        let split = pair[0]["split"].as_u64().unwrap() as usize;
        let complete = pair.iter().all(|r| r.get("error").is_none());
        for row in pair {
            row["accepted"] = json!((warmup || complete) && row.get("error").is_none());
        }
        if !warmup && !complete {
            missing[split] += 1;
        }
    }
    missing
}

pub(super) fn identity(model: &Path) -> Result<Value> {
    let dir = model.join("assets");
    let assets = manifest(&dir)?;
    let graph = dir.join("graph.json");
    if graph.try_exists().map_err(io)? {
        if BUILD != "player" || assets["files"]["graph.json"] != digest(&graph)? {
            return Err("unverified or unsupported graph file".into());
        }
    } else if assets["files"].get("graph.json").is_some() {
        return Err("missing graph file".into());
    }
    let mut values = json!({});
    for file in ["board.json", "visible.json", "sampled.json"] {
        values[file] = json!(digest(&model.join("outcome-v1").join(file))?);
    }
    Ok(json!({"path":model,"model":assets,"values":values,
        "manifest_sha256":digest(&dir.join("manifest.json"))?}))
}

pub(super) fn collect(args: &[String]) -> Result<()> {
    let [control, model, out, mode, workers, games, round, domain] = args else {
        return Err(
            "rl unified-batch CONTROL MODEL NEW_BATCH warmup|ppo WORKERS GAMES ROUND DOMAIN".into(),
        );
    };
    let warmup = match mode.as_str() {
        "warmup" => true,
        "ppo" if BUILD == "player" => false,
        _ => return Err("expected warmup, or ppo with the player build".into()),
    };
    let workers = workers.parse::<usize>().map_err(|_| "workers")?;
    let target = games.parse::<usize>().map_err(|_| "games")?;
    let round = round.parse::<usize>().map_err(|_| "round")?;
    let domain = domain.parse::<u64>().map_err(|_| "domain")?;
    if !(1..=48).contains(&workers)
        || !(20..=1000).contains(&target)
        || !target.is_multiple_of(20)
        || !(1..=10000).contains(&round)
    {
        return Err("invalid collection size or round".into());
    }
    let control = Path::new(control).canonicalize().map_err(io)?;
    let model = Path::new(model).canonicalize().map_err(io)?;
    let mut cfg = profile(&control)?;
    let catalog = control.join("family-decks.json");
    let sets = Catalog::read(&catalog)?;
    let seed = schedule_seed(warmup, round, domain);
    let plan_seed = stream(seed, PLAN);
    let reserves = if warmup { 0 } else { (target / 2).max(200) };
    let schedule = schedule(&sets, seed, target + reserves);
    if warmup {
        cfg.player.mode = Mode::Policy;
        cfg.seconds = 180;
    }
    cfg.player.validate()?;
    let info = identity(&model)?;
    let assets = load(&model)?;
    fs::create_dir(out).map_err(io)?;
    let out = Path::new(out).canonicalize().map_err(io)?;
    fs::create_dir(out.join("games")).map_err(io)?;
    save(&out.join("schedule.json"), &json!(schedule))?;
    save(
        &out.join("protocol.json"),
        &json!({
            "build":BUILD, "mode":mode, "round":round, "domain":domain, "seed":42,
            "schedule_seed":seed, "planner_seed":plan_seed, "model_path":model,
            "model":info["model"], "values":info["values"], "manifest_sha256":info["manifest_sha256"],
            "catalog":digest(&catalog)?, "control":crate::control::identity(&control)?,
            "selection":"sampled","temperature":0.5,"both_seats":"self-play", "settings":cfg.player,
            "seconds":cfg.seconds,"target":target,"workers":workers,"reserves":reserves,
            "split":"block_id modulo 10, train 0-7, development 8, holdout 9",
            "schedule":digest(&out.join("schedule.json"))?,
            "binary":digest(&std::env::current_exe().map_err(io)?)?,
            "source":include_str!("sources.sha256")
        }),
    )?;
    let timer = Instant::now();
    let mut jobs: Vec<_> = (0..target).collect();
    let mut cursor: [usize; 10] = std::array::from_fn(|i| target + i * 2);
    let mut starts = File::create(out.join("starts.jsonl")).map_err(io)?;
    let mut all = vec![];
    while !jobs.is_empty() {
        let mut rows = wave(
            &assets,
            &sets,
            &cfg.player,
            &schedule,
            &jobs,
            &out,
            workers,
            cfg.seconds,
            plan_seed,
        )?;
        let missing = admit(warmup, &mut rows);
        for row in &rows {
            serde_json::to_writer(&mut starts, row).map_err(|e| e.to_string())?;
            writeln!(starts).map_err(io)?;
        }
        starts.sync_all().map_err(io)?;
        all.extend(rows);
        jobs.clear();
        if !warmup {
            if all.iter().filter(|g| g.get("error").is_some()).count() > (target / 10).max(10) {
                return Err("more than 10% failed starts".into());
            }
            for (i, n) in missing.into_iter().enumerate() {
                for _ in 0..n {
                    let j = cursor[i];
                    if j + 1 >= schedule.len() {
                        return Err("training reserves exhausted".into());
                    }
                    jobs.extend([j, j + 1]);
                    cursor[i] += 20;
                }
            }
            jobs.sort_unstable();
        }
    }
    let mut stats = batch_summary(&all, timer.elapsed().as_secs_f64());
    let games: Vec<_> = all.into_iter().filter(|g| g["accepted"] == true).collect();
    let mut counts = [0; 10];
    let mut beliefs = [0; 2];
    let mut visible = 0;
    let mut full = 0;
    for g in &games {
        counts[g["split"].as_u64().unwrap() as usize] += 1;
        for (i, revision) in g["belief_revisions"].as_array().unwrap().iter().enumerate() {
            beliefs[i / 5] += usize::from(!revision.is_null());
        }
        visible += g["visible_rows"].as_u64().unwrap();
        full += g["leaf_rows"].as_u64().unwrap();
    }
    stats["accepted"] = json!(games.len());
    stats["split_counts"] = json!(counts);
    stats["belief_rows"] = json!(beliefs);
    stats["visible_rows"] = json!(visible);
    stats["leaf_rows"] = json!(full);
    stats["starts_sha256"] = json!(digest(&out.join("starts.jsonl"))?);
    save(&out.join("summary.json"), &stats)?;
    if warmup {
        if stats["attempts"] != 0 || stats["starts"] != target {
            return Err("invalid warmup budget".into());
        }
    } else if counts != [target / 10; 10]
        || stats["completed"] == 0
        || stats["per_seat"].as_array().unwrap().iter().any(|n| n == 0)
    {
        return Err("incomplete PPO or inactive search".into());
    }
    if beliefs.contains(&0) || full == 0 || visible == 0 {
        return Err("missing training labels".into());
    }
    // Publish the admission list last. Unfinished starts and rejected
    // companions remain in the audit log, never in optimizer inputs.
    save(
        &out.join("batch.json"),
        &json!({"round":round, "games":games}),
    )?;
    println!("Round {round} {mode}: {stats}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage_and_round_separate_schedules() {
        let a = schedule_seed(true, 1, 5);
        assert_ne!(a, schedule_seed(false, 1, 5));
        assert_ne!(a, schedule_seed(true, 2, 5));
        assert_ne!(a, schedule_seed(true, 1, 6));
    }
    #[test]
    fn reservoirs_stratify_and_fill() {
        for (n, m, a, b) in [
            (100, 3, 69, 3),
            (4, 100, 4, 68),
            (500, 500, 36, 36),
            (10, 10, 10, 10),
        ] {
            let mut v = Views::new(42);
            for _ in 0..n {
                v.priority.offer(|| Ok(vec![])).unwrap();
            }
            for _ in 0..m {
                v.prompts.offer(|| Ok(vec![])).unwrap();
            }
            v.balance();
            assert_eq!((v.priority.rows.len(), v.prompts.rows.len()), (a, b));
        }
    }
    #[test]
    fn failed_pair_replaced_only_for_ppo() {
        let mut rows = [json!({"split":8}), json!({"split":8,"error":"test"})];
        assert_eq!(admit(true, &mut rows), [0; 10]);
        assert_eq!(rows[0]["accepted"], true);
        assert_eq!(rows[1]["accepted"], false);
        assert_eq!(admit(false, &mut rows)[8], 1);
        assert_eq!(rows[0]["accepted"], false);
        assert_eq!(rows[1]["accepted"], false);
    }
}
