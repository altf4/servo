#!/usr/bin/env bash
# Run inside a fresh, private job directory.
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
u=$(realpath "$study/..")
export PYTHONDONTWRITEBYTECODE=1
bash "$u/pins/stage.sh" release
src=native/belief-search/src
PYTHONPATH="$u" python3 -B -c 'import sys,graph_overlay;from pathlib import Path;graph_overlay.apply(Path(sys.argv[1]))' "$src"
python3 -B "$u/release/install_overlay.py"
rustfmt --edition 2024 "$src/control.rs" "$src/assets.rs" "$src/cli.rs"
python3 -B "$study/port.py"
