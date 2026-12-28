"""Install a runtime-only successor of the sealed Unified C release."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SERVO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "release"))

import package
import registry as reg
import remote
from receipt import check, copy, read, save, sha

TARGET = reg.CURRENT
PARENT, PARENT_SHA, PROTOCOL = reg.PARENTS[TARGET]


def bundle(old, dest, tmp):
    """Regenerate only the runtime receipt and the portable file inventory."""
    receipt = HERE / "evaluation-protocol.json"
    check(sha(receipt) == PROTOCOL, "wrong runtime receipt")
    player = read(receipt)
    original = read(old / receipt.name)
    for key in ("player", "config", "control", "catalog", "values", "manifest_sha256",
                "training_checkpoint", "selection", "baseline_selection", "temperature"):
        check(player[key] == original[key], "changed " + key)
    check(player["original_evaluation"]["protocol_sha256"] == sha(old / receipt.name)
          and player["rules"] == reg.CURRENT_RULES and player["schema"] == 271,
          "incorrect provenance")
    for line in (old / "INFERENCE.sha256").read_text().splitlines():
        _, name = line.split("  ", 1)
        copy(receipt if name == receipt.name else old / name, dest / name)
    files = reg.inventory(dest)
    package.hashes(dest / "INFERENCE.sha256", files)
    reg.check_sums(dest, "INFERENCE.sha256")
    archive = tmp / "native-models.tar.xz"
    subprocess.run(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
                    "--numeric-owner", "-cJf", archive, "INFERENCE.sha256", *sorted(files)],
                   cwd=dest, env=dict(os.environ, XZ_OPT="-2 -T1"), check=True)
    package.hashes(tmp / "native-models.tar.xz.sha256", {archive.name: sha(archive)})
    return sha(archive)


def checks(root, old, registry, tmp):
    check(reg.run(root, "verify-control", root) == TARGET, "current loader")
    reg.run(root, "verify-control", old, reject=True)
    reg.run(old, "verify-control", root, reject=True)
    engine = json.loads(reg.run(root, "verify-engine"))
    rejected = package.negatives(root, tmp, model=tmp, target=TARGET)
    probes = read(old / "verify/verified.json")["probes"]
    reference = dict(fixture=probes["fixture"], probe_sha256=probes["outputs"],
                     runner=probes["matched_panel_runner"])
    neural = package.neural(root, tmp, previous=reference)
    print("Matched 132 neural probes and rejected cross-schema and corrupt packages.", flush=True)
    try:
        cases = json.loads(reg.run(root, "cases", root / "assets", root / "outcome-v1"))
    except subprocess.CalledProcessError as error:
        print(error.stdout, flush=True)
        raise
    check(not cases["failed"] and len(cases["passed"]) >= 26, "native case failure")
    mirror = package.mirror(root, tmp, target=TARGET)
    protocol = read(tmp / "mirror/protocol.json")
    check(protocol["schema"] == 271 and protocol["rules"] == reg.CURRENT_RULES
          and protocol["opponent"]["evaluation_protocol_sha256"] == PROTOCOL,
          "actual game schema or opponent mismatch")
    # Save four new full-search starts for deterministic replay on the second
    # host. Old transcripts stay attached to the engine that generated them.
    deals = read(tmp / "mirror/schedule.json")[:4]
    save(root / "verify/incumbent-seats.json", deals)
    games = sorted((json.loads(line) for line in (tmp / "mirror/games.jsonl").read_text().splitlines()),
                   key=lambda game: game["index"])
    expected = []
    for game in games[:4]:
        row = {k: game[k] for k in ("index", "outcome", "reason", "transcript", "future_draws",
                                    "actor", "opponent_changes")}
        row["changed"] = game["player"]["changed"]
        expected.append(row)
    save(root / "verify/expected.json", expected)
    reg.replay(root, root)
    package.test_switch(root, tmp, target=TARGET, old=old, registry=registry)
    save(root / "verify/verified.json", dict(
        release=TARGET, schema=protocol["schema"], rules=protocol["rules"],
        engine=engine, negative_checks=rejected, probes=neural, native_cases=cases,
        reproduced_control_games=4, rollback_verified=True, mirror=mirror,
        rejected_cross_schema=True, binary=sha(root / "bin/belief-search")))


def install(registry, build, archive_dir, tmp):
    old = registry / PARENT
    final = registry / TARGET
    check(not final.exists() and not final.is_symlink(), "already installed")
    reg.check_active(registry, PARENT)
    check(sha(old / "base-model.json") == PARENT_SHA, "wrong source player")
    reg.check_sums(old)
    reg.check_sums(old, "INFERENCE.sha256")
    reg.check_sums(build)
    check((build / "rules.txt").read_text().strip() == reg.CURRENT_RULES, "wrong engine build")
    with tempfile.TemporaryDirectory(dir=registry, prefix=".stage-s271-") as private:
        root = Path(private) / TARGET
        root.mkdir()
        archive = bundle(old, root, tmp)
        for name in ("belief-search", "sources.sha256"):
            copy(build / name, root / "bin" / name)
        copy(old / "bin/libpatchwork_replay_converter.so", root / "bin/libpatchwork_replay_converter.so")
        for f in (old / "training").iterdir():
            copy(f, root / "training" / f.name)
        copy(HERE / "CONTROL.md", root / "README.md")
        checks(root, old, registry, tmp)
        meta = read(old / "base-model.json")
        # Preserve the distinction between historical benchmark and live engine.
        original = meta.pop("evaluation")
        original.update(release=PARENT, schema=meta["schema"], rules=meta["rustmage_revision"])
        original["recipe"] = "../" + PARENT + "/evaluation-protocol.json"
        meta.update(release=TARGET, schema=271, rustmage_revision=reg.CURRENT_RULES,
                    previous_release=PARENT, previous_base_sha256=PARENT_SHA,
                    original_evaluation=original, archive_sha256=archive,
                    files=reg.inventory(root), runtime_sources="bin/sources.sha256")
        save(root / "base-model.json", meta)
        package.hashes(root / "SHA256SUMS", reg.inventory(root))
        reg.verify(root, registry, sha(root / "base-model.json"), TARGET)
        for name in ("native-models.tar.xz", "native-models.tar.xz.sha256"):
            copy(tmp / name, archive_dir / name)
        reg.check_sums(archive_dir, "native-models.tar.xz.sha256")
        for name in ("base-model.json", "INFERENCE.sha256", "bin/sources.sha256", "verify/verified.json"):
            copy(root / name, archive_dir / name)
        reg.check_active(registry, PARENT)
        root.rename(final)
    check(not Path(private).exists(), "unclean install staging")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "verify", "active", "select", "rollback",
                                          "remote-install", "remote-verify", "remote-active",
                                          "remote-select", "remote-rollback"])
    parser.add_argument("--registry", type=Path, default=SERVO.parent / "replays/numpy/base-models")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--archive", type=Path,
                        default=SERVO / "models/belief-search-unified-c-100k-20261228-s271")
    args = parser.parse_args()
    registry = args.registry.resolve(strict=True)
    if args.action == "install":
        if not args.build:
            parser.error("install requires --build")
        with tempfile.TemporaryDirectory(prefix="servo-schema-install-") as scratch:
            install(registry, args.build.resolve(strict=True), args.archive.resolve(), Path(scratch))
        check(not Path(scratch).exists(), "unclean package staging")
        return
    manifest = args.archive / "base-model.json"
    if not manifest.is_file():
        manifest = HERE / "base-model.json"
    if args.action.startswith("remote-"):
        remote.remote(args.action.removeprefix("remote-"), release=TARGET,
                      registry=registry, inventory=manifest)
    else:
        reg.main(registry, sha(manifest), args.action, TARGET)


if __name__ == "__main__":
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, reg.stop)
    main()
