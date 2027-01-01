"""Wire the experimental collector into the pinned, digest-verified player."""
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve()
build = sys.argv[2]
if build not in ("warmup", "player") or not src.is_relative_to(Path(os.environ["TMPDIR"]).resolve()):
    raise ValueError("expected a private native build")


def replace(module, old, new, n=1):
    path = src / (module + ".rs")
    text = path.read_text()
    if text.count(old) != n:
        raise ValueError(f"unexpected {module} source near {old!r}")
    path.write_text(text.replace(old, new))


for name in ("unified.rs", "matches.rs"):
    with (src / name).open("x") as f:
        f.write((here / name).read_text().replace("@BUILD@", build))

entry = "pub fn command(cmd: &str, args: &[String]) -> Result<()> {"
replace("rl", entry, """#[path = "unified.rs"]
pub(crate) mod unified;
#[path = "matches.rs"]
mod matches;

""" + entry + """
    if let ("rl", [mode, tail @ ..]) = (cmd, args) {
        match mode.as_str() {
            "unified-batch" => return unified::collect(tail),
            "unified-match" => return matches::run(false, tail),
            "unified-round-robin" => return matches::run(true, tail),
            _ => {}
        }
    }""")
replace("cli", "  rl-charts WORK_DIR", """  rl unified-batch CONTROL MODEL NEW_BATCH warmup|ppo WORKERS GAMES ROUND DOMAIN
  rl unified-match CONTROL A B NEW_PANEL policy|search WORKERS DEALS SEED
  rl unified-round-robin CONTROL A B C NEW_PANEL policy|search WORKERS DEALS SEED
  rl-charts WORK_DIR""")
replace("trace_rl", "pub(crate) struct Trace {", """pub(crate) struct Trace {
    pub(crate) warmup: bool,
    pub(crate) views: Option<crate::rl::unified::Views>,""")
replace("trace_rl", "    pub(crate) fn decisions(", """    pub(crate) fn signed(&self) -> bool {
        self.unified
    }

    pub(crate) fn decisions(""")
# Only the host's training trace can request redacted observer tracking with
# planning disabled. Track both payment spans and the deciding seat's choices.
replace("live", "let real = self.game.observe(expected);", """let real = self.game.observe(expected);
        let collecting = trace.as_deref().is_some_and(|t| t.views.is_some());
        let warmup = trace.as_deref().is_some_and(|t| t.warmup);""")
replace("live", ".filter(|a| a.mode.plans())", ".filter(|a| collecting || a.mode.plans())", 2)
replace("live", "if a.mode.plans() {", "if collecting || a.mode.plans() {")
replace("live", "        let greedy = self.agents[i]", """        if let Some(views) = trace.as_deref_mut().and_then(|t| t.views.as_mut()) {
            let a = self.agents[i].as_ref().ok_or("missing_training_player")?;
            views.full(&a.assets.core.projection, &self.game, &real)?;
        }
        let greedy = self.agents[i]""")
replace("live", "trace.as_deref_mut().map(Trace::begin)", "trace.as_deref_mut().filter(|_| !warmup).map(Trace::begin)")
replace("live", "trace.as_deref_mut().map(|t| &mut t.pending)", "trace.as_deref_mut().filter(|_| !warmup).map(|t| &mut t.pending)")
replace("live", "if let Some(t) = trace {", "if let Some(t) = trace.filter(|_| !warmup) {")
replace("live", "                    t.belief.record(", """                    if (if warmup { menu.meaningful() } else { t.has_draw() })
                        && let Some(views) = &mut t.views
                    {
                        views.visible(&a.assets.core.projection, &self.game, &real)?;
                    }
                    t.belief.record(""")
# Preserve the exact Shard JSON and its sample order. Add a seat/revision
# index to the game receipt instead of putting metadata into model inputs.
replace("belief_rl", "pub(crate) struct Samples {", """pub(crate) struct Samples {
    pub(crate) revisions: [Option<u64>; 10],""")
replace("belief_rl", "        self.rows[j] = Some(sample);", """        self.revisions[j] = Some(g.revision());
        self.rows[j] = Some(sample);""")
replace("live", "    pub(crate) fn training_game(", """    pub(crate) fn collection_history(&self) -> Vec<serde_json::Value> {
        self.agents.iter().flatten().map(|a| {
            let k = &a.player.track;
            serde_json::json!({"events": k.events.len(), "broken": k.broken})
        }).collect()
    }

    pub(crate) fn training_game(""")
# Log work from both candidate models to detect a disabled search path.
replace("panel", "    pub opponent_changes: Option<u32>,", """    pub opponent_changes: Option<u32>,
    #[serde(default)]
    pub opponent_attempts: u64,
    #[serde(default)]
    pub opponent_completed: u64,""")
replace("panel", "    let (probe, actor, player) = table.finish(hero);", """    let mut opponent_attempts = 0;
    let mut opponent_completed = 0;
    if let Some(stats) = table.stats(hero.other()) {
        opponent_attempts = stats.attempts.len() as u64;
        opponent_completed = stats.attempts.iter().filter(|d| d.failure.is_none()).count() as u64;
    }
    let (probe, actor, player) = table.finish(hero);""")
replace("panel", "        opponent_changes,\n        us:", """        opponent_changes,
        opponent_attempts,
        opponent_completed,
        us:""")
