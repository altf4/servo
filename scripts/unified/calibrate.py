"""Development-only reader calibration and matched native evaluation.

Pass games in canonical deal order. The native random streams depend on each
game's position in this list. Each call writes paths.json and report.json under
its own output directory. Only fit() returns settings for a new export.
"""
from pathlib import Path
import subprocess

import numpy as np

from assets import check, load, sha, write


def probe_row(row):
    """Convert a packed Prefix into the public input of graph::probe's Reader.

    The final event includes total opponent hand and library sizes at 5 and 7.
    Shown objects and the number of face-down slots complete the public count.
    Hidden card labels and the supplied deck are deliberately never consulted.
    """
    events = np.asarray(row["events"], dtype=np.int32).reshape(-1, 37)
    check(len(events) > 0, "missing reader history")
    hand, library = int(events[-1, 5]), int(events[-1, 7])
    check(min(hand, library) >= 0, "invalid public card count")
    size = len(row["shown"]) + len(row["faces"]) + hand + library
    return dict(events=events.tolist(), board=row["board"], size=size, exposed=row["shown"])


def _panel(command, model, paths, out):
    assets = Path(model).resolve(strict=True) / "assets"
    manifest = sha(assets / "manifest.json")
    schedule = [str(Path(path).resolve(strict=True)) for path in paths]
    check(schedule and len(schedule) == len(set(schedule)), "empty or duplicate reader schedule")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    games, report = out / "paths.json", out / "report.json"
    write(games, schedule)
    digest = sha(games)
    subprocess.run([Path.cwd() / "rl", command, assets, games, report], check=True)
    data = load(report)
    check(data["schedule_sha256"] == digest and data["manifest_sha256"] == manifest,
          "native reader inputs changed")
    check(data["games"] == len(schedule) == data["samples"] + sum(data["excluded"].values())
          and data["samples"] > 0, "native reader sample count")
    return data


def fit(model: Path, paths: list[Path], out: Path):
    """Select six [copy, family] coefficient pairs on the development split."""
    data = _panel("belief-calibrate", model, paths, out)
    pairs = data["corrections"]
    counts = data["counts"]
    check(len(pairs) == len(counts) == 6 and sum(counts) == data["samples"],
          "native calibration sample count")
    for n, pair in zip(counts, pairs):
        check(pair in data["grid"] and (n >= data["min_per_band"] or pair == [0., 0.]),
              "invalid native calibration")
    return pairs


def evaluate(model: Path, paths: list[Path], out: Path):
    """Return paired reader and uniform results, per-game rows and face scores."""
    data = _panel("belief-scores", model, paths, out)
    check(len(data["rows"]) == data["samples"] and data["draws"] == 64,
          "native reader evaluation sample count")
    return data
