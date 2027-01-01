//! Run direct comparisons on identical deals. In round-robin mode rotate
//! pair order at every start, preserving the same seats and RNG streams.
use super::{
    Catalog, File, Instant, Mode, Opponent, Path, Result, Value, Write, digest, fs, io, json, load,
    panel, profile, save, unified::identity,
};
use crate::pool;

fn assignment(job: usize, n: usize) -> (usize, usize) {
    let i = job / n;
    ((job % n + i) % n, i)
}
pub(super) fn run(round_robin: bool, args: &[String]) -> Result<()> {
    let names = if round_robin { 3 } else { 2 };
    if args.len() != names + 6 {
        return Err("rl unified-match CONTROL A B NEW_PANEL policy|search WORKERS DEALS SEED, or unified-round-robin with three models".into());
    }
    let control = Path::new(&args[0]).canonicalize().map_err(io)?;
    let paths = args[1..=names]
        .iter()
        .map(|s| Path::new(s).canonicalize().map_err(io))
        .collect::<Result<Vec<_>>>()?;
    let [folder, mode, workers, deals, seed] = &args[names + 1..] else {
        unreachable!()
    };
    let workers = workers.parse::<usize>().map_err(|_| "workers")?;
    let deals = deals.parse::<usize>().map_err(|_| "deals")?;
    let seed = seed.parse::<u64>().map_err(|_| "seed")?;
    if !(1..=48).contains(&workers) || !(1..=20000).contains(&deals) {
        return Err("invalid match budget".into());
    }
    let mut cfg = profile(&control)?;
    match mode.as_str() {
        "policy" => {
            cfg.player.mode = Mode::Policy;
            cfg.seconds = 180;
        }
        "search" => {}
        _ => return Err("expected policy or search".into()),
    }
    cfg.player.validate()?;
    let catalog = control.join("family-decks.json");
    let sets = Catalog::read(&catalog)?;
    let schedule = sets.sample(seed, deals);
    let meta = paths
        .iter()
        .map(|p| identity(p))
        .collect::<Result<Vec<_>>>()?;
    let models = paths.iter().map(|p| load(p)).collect::<Result<Vec<_>>>()?;
    let opponents = models
        .iter()
        .map(|m| Opponent::Child(m.clone(), Box::new(cfg.player.clone())))
        .collect::<Vec<_>>();
    let arms = if round_robin {
        vec![("CB", 2, 1), ("CA", 2, 0), ("BA", 1, 0)]
    } else {
        vec![("AB", 0, 1)]
    };
    let out = Path::new(folder);
    fs::create_dir(out).map_err(io)?;
    let mut logs = vec![];
    let mut dirs = vec![];
    let mut games = vec![];
    let mut opponent_searches = vec![0u64; arms.len()];
    let mut opponent_completions = vec![0u64; arms.len()];
    for &(label, left, right) in &arms {
        let dir = if round_robin {
            out.join(label)
        } else {
            out.to_owned()
        };
        if round_robin {
            fs::create_dir(&dir).map_err(io)?;
        }
        save(&dir.join("schedule.json"), &json!(schedule))?;
        save(
            &dir.join("protocol.json"),
            &json!({
                "pair":label,"round_robin":round_robin, "workers":workers, "deals":deals,
                "schedule_seed":seed,"selection":"sampled","temperature":0.5,
                "player":meta[left], "opponent":meta[right], "both_seats":cfg.player,
                "seconds":cfg.seconds, "mode":mode, "pinned_profile":crate::control::identity(&control)?,
                "catalog":digest(&catalog)?, "schedule":digest(&dir.join("schedule.json"))?,
                "binary":digest(&std::env::current_exe().map_err(io)?)?,
                "source":include_str!("sources.sha256"),
                "analysis":"all starts from first model perspective, draws and unfinished 0.5, 5000 deal bootstraps seed 42"
            }),
        )?;
        logs.push(File::create(dir.join("games.jsonl")).map_err(io)?);
        dirs.push(dir);
        games.push(Vec::with_capacity(schedule.len()));
    }
    let timer = Instant::now();
    let mut done = 0;
    let count = schedule.len() * arms.len();
    crate::memory::trim();
    pool::run(
        count,
        workers,
        cfg.seconds,
        &out.join("working"),
        |job| {
            let (arm, i) = assignment(job, arms.len());
            let (_, left, right) = arms[arm];
            let game = panel::game(
                &models[left],
                Some(&opponents[right]),
                &sets,
                &schedule[i],
                &cfg.player,
            )?;
            serde_json::to_vec(&game).map_err(|e| e.to_string())
        },
        |job, data| {
            let (arm, i) = assignment(job, arms.len());
            let row: panel::GameRow = match data {
                Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
                Err(reason) => panel::GameRow {
                    index: i,
                    outcome: "unfinished".into(),
                    reason: Some(reason),
                    ..Default::default()
                },
            };
            if row.index != i {
                return Err("match receipt index".into());
            }
            opponent_searches[arm] += row.opponent_attempts;
            opponent_completions[arm] += row.opponent_completed;
            serde_json::to_writer(&mut logs[arm], &row).map_err(|e| e.to_string())?;
            writeln!(&mut logs[arm]).map_err(io)?;
            games[arm].push(row);
            done += 1;
            if done % 100 == 0 || done == count {
                println!(
                    "matched {done}/{count} in {:.1}s",
                    timer.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    let elapsed = timer.elapsed().as_secs_f64();
    let mut results = json!({});
    for (arm, rows) in games.iter_mut().enumerate() {
        logs[arm].sync_all().map_err(io)?;
        rows.sort_unstable_by_key(|g| g.index);
        let mut result: Value = crate::report::summarize(rows, &schedule, elapsed)?;
        result["opponent_attempts"] = json!(opponent_searches[arm]);
        result["opponent_completed"] = json!(opponent_completions[arm]);
        result["games_sha256"] = json!(digest(&dirs[arm].join("games.jsonl"))?);
        result["protocol_sha256"] = json!(digest(&dirs[arm].join("protocol.json"))?);
        let name = arms[arm].0;
        results[name] = result["score_and_95pct"].clone();
        save(&dirs[arm].join("result.json"), &result)?;
        let a = result["search"]["completed"].as_u64().unwrap();
        let b = opponent_completions[arm];
        if (cfg.player.mode == Mode::Search && (a == 0 || b == 0))
            || (cfg.player.mode == Mode::Policy
                && (result["search"]["attempts"] != 0 || opponent_searches[arm] > 0))
        {
            return Err("wrong search activity".into());
        }
    }
    save(
        &out.join("complete.json"),
        &json!({"games":count,"deals":deals,"scores":results,
        "elapsed_seconds":elapsed,"games_per_hour":count as f64*3600./elapsed}),
    )?;
    println!("complete, {count} games: {results}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_robin_is_complete_and_interleaved() {
        let mut pairs = [vec![], vec![], vec![]];
        for job in 0..48 {
            let (arm, i) = assignment(job, 3);
            pairs[arm].push(i);
        }
        for pair in pairs {
            assert_eq!(pair, (0..16).collect::<Vec<_>>());
        }
    }
}
