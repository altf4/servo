"""Build the CPU replay and v6 minibatch bridge against Servo's pinned Rust dependencies."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SERVO = HERE.parents[1]
GUARD = SERVO.parents[1] / "rustmage/scripts/resource_guard.py"


def build(out):
    out = Path(out).resolve()
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for sig in [signal.SIGHUP, signal.SIGTERM]:
        signal.signal(sig, interrupt)
    with tempfile.TemporaryDirectory(prefix="servo-policy.") as tmp:
        root = Path(tmp)
        target = root / "target"
        env = dict(os.environ, TMPDIR=tmp, CARGO_TARGET_DIR=str(target),
                   CARGO_ENCODED_RUSTFLAGS="-C\x1ftarget-cpu=x86-64-v3",
                   PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(["bash", str(HERE / "pins/stage.sh"), "bridge"],
                       env=env, cwd=root, check=True)
        sources = [HERE / f"policy_{k}.rs" for k in ("lib", "human", "batch")]
        digests = {str(p.relative_to(SERVO)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*sources, Path(__file__).resolve()]}
        for line in (HERE / "pins/bridge.sha256").read_text().splitlines():
            expected, name = line.split("  ", 1)
            path = root / name if name.startswith("native/") else SERVO / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed replay source {name}")
            digests[name] = expected
            if name.startswith("native/"):
                sources.append(path)
        for source in sources:
            shutil.copyfile(source, root / source.name)
        # The adapter is a child of data so it can build the same compact Graph
        # representation from BC arrays without making its internals public.
        with (root / "ppo_data.rs").open("a") as f:
            f.write('\n#[path="policy_human.rs"]\npub mod human;\n')
        cargo = root / "Cargo.toml"
        content = cargo.read_text().split("sha2 =")[0]
        cargo.write_text(content + '\n[lib]\nname = "policy"\ncrate-type = ["cdylib"]\npath = "policy_lib.rs"\n')
        # Resolve the subset of the learner lockfile left after dropping LibTorch.
        subprocess.run(["cargo", "metadata", "--format-version", "1", "--offline"],
                       env=env, cwd=root, stdout=subprocess.DEVNULL, check=True)
        guard = out.with_suffix(".guard.json")
        subprocess.run([sys.executable, "-B", str(GUARD), "--report", str(guard), "--",
                        "cargo", "build", "--offline", "--locked", "--release", "-j", "1"],
                       env=env, cwd=root, check=True)
        digests["pruned_Cargo.lock"] = hashlib.sha256((root / "Cargo.lock").read_bytes()).hexdigest()
        shutil.copyfile(target / "release/libpolicy.so", out)
    if root.exists():
        raise RuntimeError(f"scratch survived cleanup {root}")
    digests[out.name] = hashlib.sha256(out.read_bytes()).hexdigest()
    receipt = dict(sources=digests, removed=tmp, cleanup=True)
    out.with_suffix(".build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Built {out}, verified removal of {root}")


if __name__ == "__main__":
    build(sys.argv[1])
