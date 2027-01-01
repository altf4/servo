//! One exclusive, budgeted Verda fleet at a time. All workers are disposable.
//! The controller is the only provider client. The driver owns the workload.
mod trash;
mod verda;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    io::Write,
    os::unix::{io::AsRawFd, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const STUDY: &str = "servo-unified-rl-100k-20261227";
const LEDGER: &str = env!("SERVO_LEDGER");
const BALANCE_FLOOR: f64 = 0.10;
const MAX_RATE: f64 = 0.4746;
const CPUS: usize = 96;
const RESERVE: u64 = 600;
const STALE: Duration = Duration::from_secs(600);
static STOP: AtomicBool = AtomicBool::new(false);
fn stop() {
    STOP.store(true, Ordering::Relaxed)
}
fn cancelled() -> bool {
    STOP.load(Ordering::Relaxed)
}
extern "C" fn interrupt(_: libc::c_int) {
    stop()
}
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn save(path: &Path, v: &Value) -> Result<()> {
    // The original fleet module passes whole provider status responses here.
    // Only retain the accounting data required by the ledger and trash checks.
    let filtered;
    let v = if matches!(
        path.file_name().and_then(|p| p.to_str()),
        Some("before.json" | "after.json")
    ) {
        filtered = json!({
            "instances":{"total":v["instances"]["total"]},
            "volumes":{"total":v["volumes"]["total"]},
            "financials":{"currency":v["financials"]["currency"],
                          "burn_rate_hourly":v["financials"]["burn_rate_hourly"],
                          "balance":v["financials"]["balance"]},
            "checked":now()
        });
        &filtered
    } else {
        v
    };
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp)?;
    serde_json::to_writer(&mut f, v)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    fs::rename(tmp, path)?;
    File::open(path.parent().context("missing parent")?)?.sync_all()?;
    Ok(())
}
fn load(path: &Path) -> Result<Value> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "expected regular receipt"
    );
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn amount(v: &Value) -> Result<f64> {
    let x = v
        .as_f64()
        .or_else(|| v.as_str()?.parse().ok())
        .context("missing amount")?;
    ensure!(x.is_finite(), "invalid amount");
    Ok(x)
}
fn lock(root: &Path) -> Result<File> {
    let f = File::open(root)?;
    ensure!(
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0,
        "another fleet controller is active"
    );
    Ok(f)
}

fn ledger(root: &Path) -> Result<Value> {
    let x = load(&root.join("ledger.json"))?;
    ensure!(
        x["study"] == STUDY
            && ((x["version"] == 1 && x["cap_usd"] == 20.0)
                || (x["version"] == 2
                    && x.get("cap_usd") == Some(&Value::Null)
                    && x["funding"] == "prepaid"))
            && x["waves"].is_u64()
            && x.get("active").is_some(),
        "wrong ledger"
    );
    let estimated = amount(&x["estimated_usd"])?;
    let observed = amount(&x["observed_usd"])?;
    let used = amount(&x["used_usd"])?;
    ensure!(
        estimated >= 0. && observed >= 0. && used >= estimated && used >= observed,
        "invalid budget history"
    );
    Ok(x)
}
// The old owner only accepts version 1. Migration and all later operations
// use the same directory lock. A second call after a restart is idempotent.
fn migrate(root: &Path) -> Result<()> {
    let mut state = ledger(root)?;
    ensure!(
        state["active"].is_null(),
        "recover active fleet with its own binary before migrating"
    );
    let old = root.join("ledger-v1.json");
    let file = root.join("ledger.json");
    if state["version"] == 2 {
        ensure!(load(&old)?["version"] == 1, "missing migration backup");
        return Ok(());
    }
    let status = verda::status()?;
    ensure!(
        verda::idle(&status) && status["financials"]["currency"] == "usd",
        "migration requires an idle dollar account"
    );
    if old.try_exists()? {
        ensure!(
            old.symlink_metadata()?.is_file() && fs::read(&old)? == fs::read(&file)?,
            "unexpected prior ledger snapshot"
        );
    } else {
        fs::hard_link(&file, &old)?;
        File::open(root)?.sync_all()?;
    }
    state["version"] = json!(2);
    state["cap_usd"] = Value::Null;
    state["funding"] = json!("prepaid");
    state["migration"] =
        json!({"backup":"ledger-v1.json","prior_waves":state["waves"],"time":now()});
    account(&mut state, amount(&status["financials"]["balance"])?, 0.)?;
    save(&file, &state)?;
    println!("{state}");
    Ok(())
}
fn ceil_usd(x: f64) -> f64 {
    (x * 1e6).ceil() / 1e6
}
fn account(state: &mut Value, balance: f64, additional: f64) -> Result<()> {
    ensure!(
        balance.is_finite() && additional >= 0. && additional.is_finite(),
        "invalid price"
    );
    if state.get("opening_usd").is_none() {
        ensure!(balance > 0., "empty balance");
        state["opening_usd"] = json!(balance);
    }
    let opening = amount(&state["opening_usd"])?;
    let floor = BALANCE_FLOOR;
    let observed = amount(&state["observed_usd"])?.max(ceil_usd(opening - balance));
    let estimated = ceil_usd(amount(&state["estimated_usd"])? + additional);
    // Never subtract refunds or top-ups from cumulative spend. Never rely
    // on immediate settlement of the prior wave's charges.
    let used = ceil_usd(amount(&state["used_usd"])? + additional)
        .max(observed)
        .max(estimated);
    let margin = (opening - floor - used).min(balance - floor).max(0.);
    state["estimated_usd"] = json!(estimated);
    state["observed_usd"] = json!(observed);
    state["used_usd"] = json!(used);
    state["balance_usd"] = json!(balance);
    state["reserve_usd"] = json!(floor);
    state["remaining_usd"] = json!((margin * 1e6).floor() / 1e6);
    Ok(())
}
fn bounds(n: usize, seconds: u64) -> Result<()> {
    ensure!(
        (1..=5).contains(&n) && (180..=10800).contains(&seconds),
        "require 1–5 hosts, 180–10800 seconds"
    );
    Ok(())
}
fn reserve(state: &Value, n: usize, seconds: u64, hourly: f64) -> Result<f64> {
    bounds(n, seconds)?;
    ensure!(
        hourly > 0. && hourly <= MAX_RATE * n as f64,
        "bad hourly cost"
    );
    let cost = ceil_usd(hourly * (seconds + RESERVE) as f64 / 3600.);
    ensure!(
        amount(&state["remaining_usd"])? >= cost,
        "remaining prepaid balance {} USD cannot cover {cost} USD including teardown",
        state["remaining_usd"]
    );
    Ok(cost)
}

fn paused(root: &Path) -> bool {
    root.join("PAUSE").try_exists().unwrap_or(true)
}
fn drive(
    args: &[String],
    dir: &Path,
    workers: &[Value],
    end: Instant,
    deadline: f64,
) -> Result<()> {
    ensure!(
        !cancelled() && Instant::now() < end && now() < deadline,
        "cancelled before driver"
    );
    let heartbeat = dir.join("heartbeat");
    File::create(&heartbeat)?;
    let mut cmd = Command::new(&args[0]);
    cmd.args(&args[1..])
        .process_group(0)
        .stdin(Stdio::null())
        .env("WORKERS", serde_json::to_string(workers)?)
        .env("LEASE_JOURNAL", dir)
        .env("LEASE_DEADLINE", deadline.to_string())
        .env("LEASE_HEARTBEAT", &heartbeat);
    for (k, _) in env::vars_os() {
        if k.to_string_lossy().starts_with("VERDA") {
            cmd.env_remove(k);
        }
    }
    let parent = std::process::id();
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) < 0
                || libc::getppid() != parent as libc::pid_t
            {
                return Err(std::io::Error::other("controller stopped"));
            }
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;
    let group = -(child.id() as i32);
    let alive = || unsafe { libc::kill(group, 0) == 0 };
    let run = (|| -> Result<()> {
        loop {
            ensure!(
                !cancelled() && Instant::now() < end && now() < deadline,
                "interrupted or expired"
            );
            let m = heartbeat.symlink_metadata()?;
            ensure!(
                m.is_file() && m.modified()?.elapsed()? < STALE,
                "driver heartbeat expired"
            );
            if let Some(status) = child.try_wait()? {
                ensure!(
                    status.success() && !alive(),
                    "driver {status} or orphaned processes"
                );
                return Ok(());
            }
            thread::sleep(Duration::from_millis(500));
        }
    })();
    if run.is_err() {
        unsafe {
            libc::kill(group, libc::SIGTERM);
        }
        for _ in 0..50 {
            let _ = child.try_wait();
            if !alive() {
                break;
            }
            thread::sleep(Duration::from_millis(200))
        }
        if alive() {
            unsafe {
                libc::kill(group, libc::SIGKILL);
            }
        }
        child.wait()?;
    }
    run
}

// Markers are optional and originate from the local driver, never the
// worker. Only an exact match can retire the corresponding in-memory lease.
fn retirement(dir: &Path, host: &str) -> bool {
    let p = dir.join(format!("retire-{host}"));
    if !p
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() <= 128)
    {
        return false;
    }
    fs::read_to_string(p).is_ok_and(|s| s.trim_end_matches(['\r', '\n']) == host)
}

fn provision(
    dir: &Path,
    driver: &[String],
    leases: &mut [verda::Rental],
    plans: &[verda::Plan],
    end: Instant,
    deadline: f64,
) -> Result<()> {
    // All threads join before any release. Never retry a VM create on ambiguity.
    let workers = thread::scope(|s| {
        let jobs: Vec<_> = leases
            .iter_mut()
            .zip(plans)
            .map(|(l, p)| {
                s.spawn(move || -> Result<Value> {
                    let ip = l.order(p).inspect_err(|_| stop())?;
                    Ok(json!({"host":l.host(),"ip":ip.to_string(),"cpus":p.cpus}))
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| {
                j.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("provider thread")))
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let mut ips = std::collections::HashSet::new();
    ensure!(
        workers
            .iter()
            .all(|w| ips.insert(w["ip"].as_str().unwrap())),
        "duplicate IP"
    );
    save(&dir.join("workers.json"), &json!(workers))?;
    for lease in leases.iter_mut() {
        lease.started()?
    }
    let finished = AtomicBool::new(false);
    thread::scope(|s| {
        let mut jobs = Vec::new();
        for lease in leases {
            let done = &finished;
            jobs.push(s.spawn(move || {
                while !done.load(Ordering::Acquire) {
                    if retirement(dir, lease.host()) {
                        eprintln!("{} delivery acknowledged, retiring early", lease.host());
                        break;
                    }
                    thread::sleep(Duration::from_millis(250));
                }
                // A marker never carries a provider identifier. release()
                // checks this host, Spot type, VM, OS disk and attachments.
                lease.release()
            }));
        }
        let result = std::panic::catch_unwind(|| drive(driver, dir, &workers, end, deadline));
        finished.store(true, Ordering::Release);
        let ok = jobs
            .into_iter()
            .map(|j| matches!(j.join(), Ok(Ok(()))))
            .collect::<Vec<_>>();
        ensure!(ok.iter().all(|v| *v), "one or more release checks failed");
        result.unwrap_or_else(|_| Err(anyhow::anyhow!("driver failed unexpectedly")))
    })
}

fn journal(root: &Path, wave: &Value) -> Result<(PathBuf, Vec<PathBuf>)> {
    let id = wave["id"].as_str().context("missing active wave")?;
    ensure!(
        id.len() == 41
            && id.starts_with("wave-")
            && id[5..].bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'),
        "invalid wave id"
    );
    let dir = root.join(id);
    ensure!(
        dir.symlink_metadata()?.is_dir()
            && load(&dir.join("wave.json"))? == *wave
            && wave["study"] == STUDY,
        "unexpected wave"
    );
    let hosts = wave["hosts"].as_array().context("missing hosts")?;
    bounds(
        hosts.len(),
        wave["seconds"].as_u64().context("missing duration")?,
    )?;
    let mut files = vec![];
    for i in 0..8 {
        let p = dir.join(format!("lease-{i}.json"));
        if i >= hosts.len() {
            ensure!(!p.try_exists()?, "extra lease");
            continue;
        }
        let r = load(&p)?;
        let host = hosts[i].as_str().context("host")?;
        ensure!(
            r["host"] == host
                && host.starts_with("rl-")
                && host.ends_with(&format!("-96-{i}"))
                && r["name"] == format!("{host}-os")
                && r["region"] == "us-southwest-1"
                && r["cpus"] == CPUS
                && r["type"] == "CPU-TURIN.96V.384G"
                && amount(&r["rate"])? == amount(&wave["rate"])?,
            "refusing unrelated host or changed lease"
        );
        files.push(p);
    }
    Ok((dir, files))
}

fn cleanup(root: &Path, state: &mut Value, recovery: bool) -> Result<()> {
    if state["active"].is_null() {
        return Ok(());
    }
    let (dir, files) = journal(root, &state["active"])?;
    // The client's reconcile validates VM identity, region, Spot contract,
    // attached volumes and exact OS disk before removal. Skip closed orders.
    let ok = thread::scope(|s| {
        let jobs: Vec<_> = files
            .iter()
            .map(|p| s.spawn(move || verda::reconcile(p)))
            .collect();
        jobs.into_iter()
            .map(|j| matches!(j.join(), Ok(Ok(()))))
            .collect::<Vec<_>>()
    });
    ensure!(ok.iter().all(|v| *v), "unverified release, retry recover");
    for i in 0..9 {
        let status = verda::status()?;
        save(&dir.join("after.json"), &status)?;
        if verda::idle(&status) {
            break;
        }
        ensure!(i < 8, "provider still busy, retry recover");
        thread::sleep(Duration::from_secs(3));
    }
    trash::reclaim(&dir)?;
    let mut disks = 0;
    let mut cost = 0.;
    for p in files {
        let lease = load(&p)?;
        if let Some(start) = lease.get("order") {
            let seconds = amount(&lease["verified"])? - amount(start)?;
            ensure!(seconds >= 0., "invalid timestamp");
            cost += amount(&lease["rate"])? * seconds.ceil() / 3600.;
            if lease["disk"].is_string() {
                disks += 1
            }
        }
    }
    if disks > 0 {
        ensure!(
            load(&dir.join("disks.json"))?["checked"] == disks,
            "disk verification"
        )
    }
    let after = load(&dir.join("after.json"))?;
    ensure!(
        verda::idle(&after) && after["financials"]["currency"] == "usd",
        "expected idle dollar account"
    );
    account(
        state,
        amount(&after["financials"]["balance"])?,
        ceil_usd(cost),
    )?;
    let wave = state["active"].take();
    state["last"] = wave["id"].clone();
    state["waves"] = json!(state["waves"].as_u64().unwrap() + 1);
    let result = json!({"id":wave["id"],"recovered":recovery,"verified":now(),
        "estimated_usd":ceil_usd(cost),"disks_checked":disks,"ledger":state});
    // The ledger is committed last. A crash before this point simply runs
    // idempotent reconciliation again from the original active reservation.
    save(&dir.join("result.json"), &result)?;
    save(&root.join("ledger.json"), state)?;
    eprintln!("Verified no active instances, volumes or burn. Receipt {result}");
    Ok(())
}

fn run(root: &Path, args: &[String]) -> Result<()> {
    let [n, seconds, policy, driver @ ..] = args else {
        bail!("expected host count, seconds, balance, command")
    };
    let n = n.parse::<usize>()?;
    let seconds = seconds.parse::<u64>()?;
    bounds(n, seconds)?;
    ensure!(policy == "balance", "specify balance for prepaid funding");
    ensure!(
        driver.len() >= 3
            && driver[0] == "python3"
            && driver[1] == "-Bu"
            && Path::new(&driver[2]).is_absolute()
            && Path::new(&driver[2]).is_file(),
        "expected python3 -Bu /abs/driver.py [args...]"
    );
    let mut state = ledger(root)?;
    ensure!(
        state["version"] == 2 && load(&root.join("ledger-v1.json"))?["version"] == 1,
        "migrate the inactive v1 ledger first"
    );
    ensure!(
        state["active"].is_null(),
        "unreconciled wave, run recover first"
    );
    ensure!(!cancelled() && !paused(root), "launch paused");
    let file = root.join("ledger.json");
    // A preflight failure is safe to retry. An order always has a durable
    // active reservation and pre-created journals for every worker.
    save(&file, &state)?;
    let id = format!(
        "wave-{}",
        fs::read_to_string("/proc/sys/kernel/random/uuid")?.trim()
    );
    let dir = root.join(&id);
    fs::create_dir(&dir)?;
    let plans = verda::preflight(&dir, &vec![CPUS; n], seconds + RESERVE)?;
    let quote = load(&dir.join("quote.json"))?;
    account(&mut state, amount(&quote["balance"])?, 0.)?;
    save(&file, &state)?;
    let hourly = plans.iter().map(|p| p.hourly).sum::<f64>();
    let reserved = reserve(&state, n, seconds, hourly)?;
    let mut leases = plans
        .iter()
        .enumerate()
        .map(|(i, p)| verda::Rental::new(&dir, p, i))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!cancelled() && !paused(root), "cancelled before order");
    let deadline = now() + seconds as f64;
    let end = Instant::now() + Duration::from_secs(seconds);
    let wave = json!({"id":id,"study":STUDY,"seconds":seconds,"deadline":deadline,
        "hourly_usd":hourly,"rate":plans[0].hourly,"reserved_usd":reserved,
        "cleanup_seconds":RESERVE,"hosts":leases.iter().map(|l|l.host()).collect::<Vec<_>>()});
    save(&dir.join("wave.json"), &wave)?;
    state["active"] = wave;
    save(&file, &state)?;
    let (tx, rx) = mpsc::channel::<()>();
    let timer = thread::spawn(move || {
        loop {
            if Instant::now() >= end || now() >= deadline || paused(Path::new(LEDGER)) {
                stop();
                break;
            }
            if !matches!(
                rx.recv_timeout(Duration::from_millis(500)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                break;
            }
        }
    });
    let done = provision(&dir, driver, &mut leases, &plans, end, deadline);
    let _ = tx.send(());
    let _ = timer.join();
    let finished = now();
    if let Err(e) = &done {
        eprintln!("driver failed: {e}");
    }
    thread::scope(|s| {
        let jobs: Vec<_> = leases.iter_mut().map(|l| s.spawn(|| l.release())).collect();
        for j in jobs {
            let _ = j.join();
        }
    });
    drop(leases);
    let receipt = save(
        &dir.join("driver.json"),
        &json!({"ok":done.is_ok(),
        "finished":finished,"cancelled":cancelled()}),
    );
    cleanup(root, &mut state, false)?;
    receipt?;
    done?;
    ensure!(!cancelled(), "interrupted");
    Ok(())
}

fn main() -> Result<()> {
    unsafe {
        libc::umask(0o077);
        for sig in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
            libc::signal(sig, interrupt as *const () as libc::sighandler_t);
        }
        ensure!(
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == 0,
            "parent watcher"
        );
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let [cmd, path, rest @ ..] = &args[..] else {
        bail!("expected migrate|run|status|recover /abs/LEDGER")
    };
    let root = Path::new(path);
    ensure!(
        root.is_absolute() && root == Path::new(LEDGER),
        "unexpected ledger root"
    );
    ensure!(root.canonicalize()? == root, "unexpected ledger location");
    if cmd == "status" && rest.is_empty() {
        println!("{}", ledger(root)?);
        return Ok(());
    }
    let _owner = lock(root)?;
    match cmd.as_str() {
        "migrate" if rest.is_empty() => migrate(root),
        "recover" if rest.is_empty() => {
            let mut state = ledger(root)?;
            ensure!(
                state["version"] == 2 || state["active"].is_null(),
                "use the original lease owner for v1 recovery"
            );
            cleanup(root, &mut state, true)
        }
        "run" => run(root, rest),
        _ => bail!("unknown command"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Value {
        json!({"estimated_usd":0.,"used_usd":0.,"observed_usd":0.,"cap_usd":null})
    }
    #[test]
    fn prepaid_only() {
        let mut state = sample();
        account(&mut state, 31.94638, 0.).unwrap();
        account(&mut state, 31.94638, 21.).unwrap();
        assert!(reserve(&state, 5, 10800, 2.3725).is_ok());
        account(&mut state, 5., 0.).unwrap();
        assert!(reserve(&state, 5, 10800, 2.3725).is_err());
        account(&mut state, 70., 0.).unwrap();
        assert!(reserve(&state, 5, 10800, 2.3725).is_err());
        account(&mut state, 70., 5.).unwrap();
        assert!(reserve(&state, 1, 180, 0.4745).is_err());
    }
    #[test]
    fn safeguards() {
        let mut s = sample();
        account(&mut s, 5., 0.).unwrap();
        assert!((amount(&s["remaining_usd"]).unwrap() - 4.9).abs() < 2e-6);
        assert!(reserve(&s, 5, 7200, 2.3725).is_err());
        assert!(reserve(&s, 5, 3600, 2.3725).is_ok());
        for (n, t) in [(0, 500), (6, 900), (1, 179), (1, 10801)] {
            assert!(bounds(n, t).is_err());
        }
        assert!(reserve(&s, 5, 900, 2.38).is_err());
    }
}
