"""Instrument a separate copy of the staged native player in private scratch."""
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve()
tmp = Path(os.environ["TMPDIR"]).resolve()
if not tmp.name.startswith("servo-unified-profile.") or not src.is_relative_to(tmp):
    raise ValueError("expected a private profile build")


def after(module, line, code):
    path = src / (module + ".rs")
    text = path.read_text()
    if text.count(line) != 1:
        raise ValueError(f"unexpected {module} signature near {line!r}")
    path.write_text(text.replace(line, line + "\n" + code))


with (src / "timing.rs").open("x") as f:
    f.write((here / "timing.rs").read_text())
after("lib", "mod actor;", "mod timing;")
after("matches", "    cfg.player.validate()?;", """    if cfg.player.search.scoring_threads != 1 || cfg.player.search.time_ms != 0 {
        return Err("profiling requires synchronous single-threaded search".into());
    }""")
after("panel", "    pub opponent_completed: u64,", """    #[serde(default)]
    pub cpu: crate::timing::Counters,""")
after("panel", "        opponent_completed,", "        cpu: crate::timing::take(),")
after("panel", "        while let Some(actor) = table.actor() {",
      "            crate::timing::select(actor != hero);")


def instrument(module, signature, name, rows="1"):
    after(module, signature, f'        let _timer = crate::timing::start("{name}", {rows});')


instrument("player", "        self.used += 1;", "search")
instrument("policy", "    ) -> Result<crate::encoder::Record<'a>> {", "policy_encode")
instrument("actor", "    pub fn forward(&self, r: &Record, s: &mut Scratch) -> Vec<f32> {", "actor")
# Actor::batch delegates a singleton to forward. Empty cache-hit batches contribute no rows.
instrument("actor", """        if records.len() == 1 {
            return vec![self.forward(&records[0], s)];
        }""", "actor", "records.len()")
instrument("reader", "    ) -> Result<Z> {", "belief_read")
instrument("bank", "    ) -> Result<Law> {", "deck_predict")
instrument("sample", "    ) -> Result<Allocation> {", "world_draw")
instrument("leaf", "    pub fn pair(&self, g: &Game, v: &Observation) -> Pair {", "value_encode")
instrument("value", "    pub fn batch(&self, pairs: &[Pair], hero: Player) -> Result<Vec<f64>> {",
           "value", "pairs.len()")
