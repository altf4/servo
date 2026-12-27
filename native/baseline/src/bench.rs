//! Head-to-head comparison. Only the host sees the deck catalog or deal seed.
use rustmage::{Action, Card, Config, DeckRules, Game, Outcome, Player};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use servo_baseline::{BASELINE_V2, Pilot, Stage};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

const USAGE: &str = "servo-baseline INPUT NEW_OUTPUT [--replay | --pairs 75 --seed 42] [--workers 48] [--cpu-seconds N] [--stage all|defense|combat|mana|tactics|combined]";
const MATCHES: [(&str, &str, [Stage; 2]); 5] = [
    ("defense", "smoke", [Stage::Defense, Stage::Smoke]),
    ("combat", "defense", [Stage::Combat, Stage::Defense]),
    ("mana", "combat", [Stage::Mana, Stage::Combat]),
    ("tactics", "mana", [Stage::Tactics, Stage::Mana]),
    ("combined", "smoke", [BASELINE_V2, Stage::Smoke]),
];
const MAX_STEPS: u32 = 2000;
const MAX_TURN: u32 = 40;
const STEP_WINDOW: u32 = 120;

// SplitMix64 for the schedule and bootstrap. Game randomness is RustMage's.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.index(i + 1));
        }
    }
}

#[derive(Deserialize)]
struct Catalog {
    families: Vec<Family>,
}
#[derive(Deserialize)]
struct Family {
    id: String,
    variants: Vec<Variant>,
}
#[derive(Deserialize)]
struct Variant {
    id: String,
    mainboard: Vec<Entry>,
}
#[derive(Deserialize)]
struct Entry {
    name: String,
    quantity: usize,
}

#[derive(Clone, Serialize, Deserialize)]
struct List {
    family: String,
    variant: String,
    cards: Vec<Card>,
}

fn load_cards(entries: &[Entry]) -> Result<Vec<Card>, String> {
    let mut cards = Vec::new();
    for e in entries {
        let card = Card::from_name(&e.name).ok_or_else(|| format!("unknown card: {}", e.name))?;
        if e.quantity == 0 || e.quantity > 65535 - cards.len() {
            return Err("invalid quantity".into());
        }
        cards.extend(std::iter::repeat_n(card, e.quantity));
    }
    // Ask the same rules engine used at play time. Never repair a list or
    // replace a missing identity with a different card.
    Game::new(Config {
        decks: [cards.clone(), cards.clone()],
        seed: 0,
        starting_player: Player::P0,
        deck_rules: DeckRules::Constructed,
    })
    .map_err(|e| e.to_string())?;
    Ok(cards)
}

#[derive(Serialize, Deserialize)]
struct Deal {
    seed: u64,
    decks: [List; 2],
}

fn schedule(catalog: Catalog, n: usize, seed: u64) -> Result<(Vec<Deal>, Value), String> {
    let mut rng = Rng(seed);
    let mut groups = BTreeMap::<String, Vec<Vec<List>>>::new();
    let mut rejected = BTreeMap::<String, usize>::new();
    let mut total = 0;
    let mut unresolved = 0;
    for family in catalog.families {
        let group = family.id.split(" / ").next().unwrap();
        let mut lists = Vec::new();
        for v in family.variants {
            total += 1;
            match load_cards(&v.mainboard) {
                Err(reason) => *rejected.entry(reason).or_default() += 1,
                Ok(_) if group == "Unresolved" => unresolved += 1,
                Ok(cards) => lists.push(List {
                    family: family.id.clone(),
                    variant: v.id,
                    cards,
                }),
            }
        }
        if !lists.is_empty() {
            rng.shuffle(&mut lists);
            groups.entry(group.to_owned()).or_default().push(lists);
        }
    }
    if groups.len() < 2 {
        return Err(format!(
            "need at least two eligible archetypes, rejected {rejected:?}"
        ));
    }
    let mut sizes = BTreeMap::new();
    // Round-robin within each archetype: visit every family before taking a
    // second list from one, and every list before repeating a deck.
    let mut pools = Vec::new();
    for (name, mut families) in groups {
        rng.shuffle(&mut families);
        let mut pool = Vec::new();
        while !families.is_empty() {
            for f in &mut families {
                pool.push(f.pop().unwrap());
            }
            families.retain(|f| !f.is_empty());
        }
        sizes.insert(name, pool.len());
        pools.push(pool.into_iter().cycle());
    }
    // Circle method for a balanced round robin across archetypes.
    let mut circle: Vec<_> = (0..pools.len()).collect();
    rng.shuffle(&mut circle);
    if circle.len() % 2 == 1 {
        circle.push(pools.len()); // bye
    }
    let mut deals = Vec::with_capacity(n);
    while deals.len() < n {
        for i in 0..circle.len() / 2 {
            let a = circle[i];
            let b = circle[circle.len() - 1 - i];
            if a < pools.len() && b < pools.len() {
                deals.push(Deal {
                    seed: rng.next(),
                    decks: [a, b].map(|j| pools[j].next().unwrap()),
                });
                if deals.len() == n {
                    break;
                }
            }
        }
        circle[1..].rotate_left(1);
    }
    let selected = deals.iter().flat_map(|d| &d.decks);
    let coverage = json!({
        "catalog_lists":total, "rejected":rejected, "unresolved_excluded":unresolved,
        "eligible_by_archetype":sizes,
        "selected_families":selected.clone().map(|d| &d.family).collect::<BTreeSet<_>>().len(),
        "selected_lists":selected.map(|d| (&d.family,&d.variant)).collect::<BTreeSet<_>>().len(),
    });
    Ok((deals, coverage))
}

#[derive(Serialize, Deserialize)]
struct Row {
    stage: String,
    pair: usize,
    candidate_seat: usize,
    starter: usize,
    turns: u32,
    steps: u32,
    guard_passes: usize,
    outcome: String,
    reason: Option<String>,
}

fn play(row: &mut Row, deal: &Deal, stages: [Stage; 2]) -> Result<&'static str, String> {
    let mut game = Game::new(Config {
        decks: deal.decks.each_ref().map(|d| d.cards.clone()),
        seed: deal.seed,
        starting_player: [Player::P0, Player::P1][row.starter],
        deck_rules: DeckRules::Constructed,
    })
    .map_err(|e| e.to_string())?;
    let mut seats = [Pilot::default(), Pilot::default()];
    let mut window = None;
    let mut since = 0;
    while let Some(actor) = game.actor() {
        if row.steps >= MAX_STEPS {
            return Err("step_limit".into());
        }
        let view = game.observe(actor);
        row.turns = view.turn;
        if window != Some((view.turn, view.step)) {
            window = Some((view.turn, view.step));
            since = row.steps;
        }
        if row.steps - since >= STEP_WINDOW {
            return Err(format!("stalled:{}", view.decision));
        }
        if view.turn > MAX_TURN {
            return Err("turn_limit".into());
        }
        if view.actions.is_empty() {
            return Err("empty_menu".into());
        }
        let stage = stages[usize::from(actor.index() != row.candidate_seat)];
        let i = seats[actor.index()].select(stage, &view);
        row.guard_passes = seats.iter().map(Pilot::guarded_passes).sum();
        let action = view.actions.get(i).ok_or("bad_index")?;
        if matches!(action, Action::Concede) {
            return Err("policy_concession".into());
        }
        game.apply(actor, action.clone())
            .map_err(|e| e.to_string())?;
        row.steps += 1;
    }
    Ok(match game.outcome().ok_or("missing_actor")? {
        Outcome::Winner(p) if p.index() == row.candidate_seat => "win",
        Outcome::Winner(_) => "loss",
        Outcome::Draw => "draw",
    })
}

fn run_game(row: &mut Row, deal: &Deal, stages: [Stage; 2]) {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| play(row, deal, stages))) {
        Ok(Ok(outcome)) => row.outcome = outcome.into(),
        Ok(Err(e)) => row.reason = Some(e),
        Err(_) => row.reason = Some("panic".to_owned()),
    }
}

// Some engine calls can take minutes before returning a single action menu.
// A limit on turn count or step count alone cannot bound these. Run each
// game separately so one such call never consumes the remaining schedule.
fn isolated_game(row: &mut Row, deal: &Deal, seconds: u32) -> Result<(), String> {
    use std::process::{Command, Stdio};
    let mut worker = Command::new("prlimit")
        .arg(format!("--cpu={seconds}:{}", seconds + 1))
        .arg("--core=0:0")
        .arg("--")
        .arg(env::current_exe().map_err(|e| e.to_string())?)
        .arg("--game")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("prlimit: {e}"))?;
    let sent = serde_json::to_writer(worker.stdin.take().unwrap(), &(&*row, deal));
    let result = worker.wait_with_output().map_err(|e| e.to_string())?;
    sent.map_err(|e| e.to_string())?;
    if result.status.success() {
        *row = serde_json::from_slice(&result.stdout).map_err(|e| e.to_string())?;
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::ExitStatusExt;
        if result.status.signal() == Some(24) {
            // SIGXCPU
            row.reason = Some("cpu_limit".into());
            return Ok(());
        }
    }
    Err(format!(
        "worker failed for pair {}: {}",
        row.pair, result.status
    ))
}

fn compare(
    name: &'static str,
    stages: [Stage; 2],
    deals: &[Deal],
    workers: usize,
    cpu: Option<u32>,
) -> Result<Vec<Row>, String> {
    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let mut rows = Vec::with_capacity(deals.len() * 4);
    thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::new();
        for _ in 0..workers.min(deals.len() * 4) {
            let worker = thread::Builder::new()
                .stack_size(16 * 1024 * 1024)
                .spawn_scoped(scope, || -> Result<Vec<Row>, String> {
                    let mut games = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(deal) = deals.get(i / 4) else { break };
                        let mut row = Row {
                            stage: name.to_owned(),
                            pair: i / 4,
                            candidate_seat: i % 2,
                            starter: i / 2 % 2,
                            turns: 0,
                            steps: 0,
                            guard_passes: 0,
                            outcome: "unfinished".into(),
                            reason: None,
                        };
                        if let Some(seconds) = cpu {
                            isolated_game(&mut row, deal, seconds)?;
                        } else {
                            run_game(&mut row, deal, stages);
                        }
                        games.push(row);
                        let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        if done.is_multiple_of(100) {
                            eprintln!("{name} {done}/{}", deals.len() * 4);
                        }
                    }
                    Ok(games)
                })
                .map_err(|e| e.to_string())?;
            handles.push(worker);
        }
        for worker in handles {
            rows.extend(worker.join().map_err(|_| "worker failed")??);
        }
        Ok(())
    })?;
    rows.sort_unstable_by_key(|r| (r.pair, r.starter, r.candidate_seat));
    Ok(rows)
}

fn summarize(rows: &[Row], seconds: f64) -> Value {
    let count = |label: &str| rows.iter().filter(|r| r.outcome == label).count();
    let wins = count("win");
    let losses = count("loss");
    let draws = count("draw");
    let finished = wins + losses + draws;
    let mut reasons = BTreeMap::new();
    for reason in rows.iter().filter_map(|r| r.reason.as_ref()) {
        *reasons.entry(reason).or_insert(0usize) += 1;
    }
    // Servo's convention: draw or unfinished = half credit. Resample entire
    // four-game deals to preserve seat, starter and shared shuffle dependence.
    let (blocks, leftover) = rows.as_chunks::<4>();
    assert!(leftover.is_empty());
    let scores: Vec<_> = blocks
        .iter()
        .map(|block| {
            block
                .iter()
                .map(|r| match r.outcome.as_str() {
                    "win" => 1.,
                    "loss" => 0.,
                    _ => 0.5,
                })
                .sum::<f64>()
                / 4.
        })
        .collect();
    let mut rng = Rng(42);
    let n = scores.len();
    let mut samples: Vec<f64> = (0..5000)
        .map(|_| (0..n).map(|_| scores[rng.index(n)]).sum::<f64>() / n as f64)
        .collect();
    samples.sort_unstable_by(f64::total_cmp);
    let steps = rows.iter().map(|r| r.steps as u64).sum::<u64>();
    json!({
        "games":rows.len(), "wins":wins, "losses":losses, "draws":draws,
        "unfinished":rows.len()-finished, "reasons":reasons,
        "guard_passes":rows.iter().map(|r| r.guard_passes).sum::<usize>(),
        "score_if_unfinished_lost":(wins as f64 + 0.5*draws as f64) / rows.len() as f64,
        "score_and_95pct":[scores.iter().sum::<f64>()/n as f64, samples[125], samples[4874]],
        "finished_score":(finished>0).then(|| (wins as f64 + 0.5*draws as f64) / finished as f64),
        "seconds":seconds, "steps":steps, "steps_per_second":steps as f64/seconds,
        "finished_games_per_second":finished as f64/seconds,
    })
}

pub fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let catalog = args.next().ok_or(USAGE)?;
    if catalog == "--game" {
        let (mut row, deal): (Row, Deal) =
            serde_json::from_reader(std::io::stdin().lock()).map_err(|e| e.to_string())?;
        let (_, _, stages) = MATCHES
            .into_iter()
            .find(|m| m.0 == row.stage)
            .ok_or(USAGE)?;
        run_game(&mut row, &deal, stages);
        return serde_json::to_writer(std::io::stdout().lock(), &row).map_err(|e| e.to_string());
    }
    if catalog == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let out = args.next().ok_or(USAGE)?;
    let out = Path::new(&out);
    let (mut n, mut workers, mut seed) = (75usize, 48usize, 42u64);
    let mut stage = "all".to_owned();
    let mut replay = false;
    let mut generated = false;
    let mut cpu = None;
    while let Some(key) = args.next() {
        if key == "--replay" {
            replay = true;
            continue;
        }
        generated |= key == "--pairs" || key == "--seed";
        let value = args.next().ok_or(USAGE)?;
        match key.as_str() {
            "--pairs" => n = value.parse().map_err(|_| USAGE)?,
            "--workers" => workers = value.parse().map_err(|_| USAGE)?,
            "--cpu-seconds" => cpu = Some(value.parse::<u32>().map_err(|_| USAGE)?),
            "--seed" => seed = value.parse().map_err(|_| USAGE)?,
            "--stage" => stage = value,
            _ => return Err(USAGE.into()),
        }
    }
    if (replay && generated)
        || !(1..=100_000).contains(&n)
        || !(1..=256).contains(&workers)
        || cpu.is_some_and(|n| !cfg!(target_os = "linux") || !(1..=3600).contains(&n))
        || !(stage == "all" || MATCHES.iter().any(|m| m.0 == stage))
    {
        return Err(USAGE.into());
    }
    let data = fs::read(&catalog).map_err(|e| format!("{catalog}: {e}"))?;
    let (deals, coverage) = if replay {
        let deals: Vec<Deal> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if !(1..=100_000).contains(&deals.len()) {
            return Err("invalid schedule size".into());
        }
        (deals, Value::Null)
    } else {
        schedule(
            serde_json::from_slice(&data).map_err(|e| e.to_string())?,
            n,
            seed,
        )?
    };
    fs::create_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let write = |file: &str, value: &Value| {
        fs::write(
            out.join(file),
            serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    };
    let mut schedule =
        BufWriter::new(fs::File::create(out.join("schedule.json")).map_err(|e| e.to_string())?);
    serde_json::to_writer(&mut schedule, &deals).map_err(|e| e.to_string())?;
    schedule.flush().map_err(|e| e.to_string())?;
    let mut games =
        BufWriter::new(fs::File::create(out.join("games.jsonl")).map_err(|e| e.to_string())?);
    let mut result = json!({
        "input":catalog, "coverage":coverage, "replay":replay, "seed":(!replay).then_some(seed), "pairs":deals.len(), "workers":workers, "cpu_seconds_per_game":cpu,
        "rustmage_catalog":rustmage::CATALOGUE_VERSION, "schema":rustmage::OBSERVATION_SCHEMA,
        "rules":"Constructed", "turn_limit":MAX_TURN,"step_limit":MAX_STEPS, "same_step_limit":STEP_WINDOW,
        "analysis":"Candidate wins 1, losses 0, draws and unfinished 0.5. 5000 four-game deal bootstraps, seed 42.",
    });
    for (name, opponent, stages) in MATCHES {
        if stage != "all" && stage != name {
            continue;
        }
        let now = Instant::now();
        let rows = compare(name, stages, &deals, workers, cpu)?;
        let mut stats = summarize(&rows, now.elapsed().as_secs_f64());
        stats["opponent"] = json!(opponent);
        for row in &rows {
            serde_json::to_writer(&mut games, row).map_err(|e| e.to_string())?;
            writeln!(games).map_err(|e| e.to_string())?;
        }
        games.flush().map_err(|e| e.to_string())?;
        let mut archetypes = BTreeMap::<&str, Vec<usize>>::new();
        for row in &rows {
            let deck = &deals[row.pair].decks[row.candidate_seat];
            let group = deck.family.split(" / ").next().unwrap();
            let counts = archetypes.entry(group).or_insert_with(|| vec![0; 4]);
            counts[match row.outcome.as_str() {
                "win" => 0,
                "loss" => 1,
                "draw" => 2,
                _ => 3,
            }] += 1;
        }
        println!("{name} vs {opponent}: {stats}");
        stats["archetype_w_l_d_unfinished"] = json!(archetypes);
        result[name] = stats;
        write("result.json", &result)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_catalog() -> Catalog {
        // Use legal basic-only lists to exercise selection without any games.
        let families = (0..6)
            .map(|i| Family {
                id: format!("{i} / family"),
                variants: (0..5)
                    .map(|j| Variant {
                        id: format!("{i}.{j}"),
                        mainboard: vec![Entry {
                            name: "Forest".into(),
                            quantity: 60,
                        }],
                    })
                    .collect(),
            })
            .collect();
        Catalog { families }
    }

    #[test]
    fn balanced_rounds_are_replayable_and_exhaust_distinct_variants_first() {
        let (deals, coverage) = schedule(sample_catalog(), 15, 42).unwrap();
        let pairs: BTreeSet<_> = deals
            .iter()
            .map(|d| {
                let mut pair = d.decks.each_ref().map(|l| &l.family);
                pair.sort();
                assert_ne!(pair[0], pair[1]);
                pair
            })
            .collect();
        assert_eq!(pairs.len(), 15);
        assert_eq!(coverage["selected_lists"], 30);
        let stored = serde_json::to_vec(&deals).unwrap();
        let decoded: Vec<Deal> = serde_json::from_slice(&stored).unwrap();
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), stored);
        assert_eq!(
            serde_json::to_vec(&schedule(sample_catalog(), 15, 42).unwrap().0).unwrap(),
            stored
        );
    }

    #[test]
    fn unfinished_games_are_neither_dropped_nor_counted_as_draws() {
        let rows = ["win", "loss", "draw", "unfinished"]
            .into_iter()
            .enumerate()
            .map(|(i, outcome)| Row {
                stage: "combat".into(),
                pair: 0,
                candidate_seat: i % 2,
                starter: i / 2,
                turns: 12,
                steps: 200,
                guard_passes: 1,
                outcome: outcome.into(),
                reason: (i == 3).then(|| "turn_limit".into()),
            })
            .collect::<Vec<_>>();
        let stats = summarize(&rows, 1.);
        assert_eq!(stats["draws"], 1);
        assert_eq!(stats["unfinished"], 1);
        assert_eq!(stats["reasons"]["turn_limit"], 1);
        assert_eq!(stats["score_and_95pct"], json!([0.5, 0.5, 0.5]));
        assert_eq!(stats["score_if_unfinished_lost"], 0.375);
    }
}
