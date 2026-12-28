"""Stage diagnostic-only belief commands in a private Servo player build."""
import os
from pathlib import Path


def apply(src):
    src = Path(src).resolve()
    if not src.is_relative_to(Path(os.environ["TMPDIR"]).resolve()):
        raise ValueError("belief diagnostics require a private build")

    def edit(name, key, text):
        file = src / f"{name}.rs"
        old = file.read_text()
        if old.count(key) != 1:
            raise ValueError(f"unexpected {name} near {key!r}")
        file.write_text(old.replace(key, text))

    edit("cli", '  verify-control RELEASE_DIR',
         '  belief-calibrate ASSETS DEVELOPMENT_PATHS.json NEW_REPORT.json\n'
         '  belief-scores ASSETS EVALUATION_PATHS.json NEW_REPORT.json\n'
         '  verify-control RELEASE_DIR')
    hook = '        [cmd, dir] if cmd == "verify-control" => {'
    edit("cli", hook, '''        [cmd, a, p, o] if matches!(cmd.as_str(), "belief-scores" | "belief-calibrate") =>
            crate::belief_rl::diagnostics::run(Path::new(a), Path::new(p), Path::new(o), cmd=="belief-calibrate"),
''' + hook)
    # Narrow interfaces for the in-process calibration grid. No changes to the player itself.
    hook = '    pub fn pool(&self, deck: usize, known: &[Id])'
    edit("bank", hook, '''    pub(crate) fn calibration_basis(&mut self, pair: [f64; 2]) {
        self.corrections.fill(pair);
    }
    pub(crate) fn calibration_indices(&self, deck: usize) -> impl Iterator<Item=usize> + '_ {
        self.indices(deck)
    }
    pub(crate) fn copy_coordinate(&self, id: Id, count: usize) -> Option<usize> {
        let start = self.offsets[id as usize];
        let end = self.offsets[id as usize + 1];
        (start + count <= end).then_some(start + count - 1)
    }
''' + hook)
    # Reuse exactly the same public history and known-location filter as the original panel.
    s = (src / "belief_rl.rs").read_text()
    begin = s.index("    let state = x.state();", s.index("fn evaluate("))
    end = s.index("    let mut m = Memory::default();", begin)
    construct = s[begin:end]
    edit("belief_rl", construct, "    let v = diagnostic_evidence(x);\n")
    with (src / "belief_rl.rs").open("a") as f:
        f.write("\nfn diagnostic_evidence(x: &Prefix) -> Evidence {\n" + construct + "    v\n}\n")
        f.write("pub(crate) mod diagnostics {\n")
        f.write(Path(__file__).with_name("belief_scores.rs").read_text())
        f.write("\n}\n")
