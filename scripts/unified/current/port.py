"""Stage the evaluated graph on the current engine in an isolated build."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

here = Path(__file__).resolve().parent
src = Path("native/belief-search")
doc = here.parents[2] / "docs/benchmarks/unified-c-2026-12-28"
if not src.resolve().is_relative_to(Path(os.environ["TMPDIR"]).resolve()):
    raise RuntimeError("Use a private build directory")
for line in (doc / "sources.sha256").read_text().splitlines():
    sha, name = line.split("  ", 1)
    f = (Path(os.environ["RUNTIME"]) if name.endswith(".so") else src) / name
    if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Original release source mismatch: {name}")

raw = (here / "evaluation-protocol.json").read_bytes()
protocol = hashlib.sha256(raw).hexdigest()
p = json.loads(raw)
if protocol != "e56945a605b6c64c456f4bc8a3131d1fe66b12322b08a83c6705890897b8b7e6":
    raise ValueError("Unexpected schema 271 protocol")
old = p["original_evaluation"]

def change(name, before, after):
    path = src / name
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Unexpected input for {name}: {before!r}")
    path.write_text(text.replace(before, after))

change("build.sh", old["rules"], p["rules"])
change("src/lib.rs", old["rules"], p["rules"])
change("src/lib.rs", "pub const OBSERVATION_SCHEMA: u32 = 259;",
       """pub const OBSERVATION_SCHEMA: u32 = rustmage::OBSERVATION_SCHEMA;
const _: () = assert!(OBSERVATION_SCHEMA == 271);""")
# Preserve historical binaries and their protocols. The new loader accepts
# the active graph only with the matching engine, profile and schema.
change("src/control.rs", old["protocol_sha256"], protocol)
control = src / "src/control.rs"
text = control.read_text()
if text.count(p["previous_release"]) != 2:
    raise ValueError("Unexpected Control loader")
control.write_text(text.replace(p["previous_release"], p["release"]))
shutil.copyfile(here / "engine.patch", src / "engine.patch")
shutil.copyfile(here / "Cargo.lock", src / "Cargo.lock")
for name in ["policy.patch", "adapter.patch"]:
    subprocess.run(["patch", "--batch", "--fuzz=0", "-s", "-p1", "-i", str(here / name)], check=True)
