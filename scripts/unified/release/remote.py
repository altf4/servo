"""Install a preverified immutable local bundle on Raytracer or switch its alias."""
import shlex
import subprocess
import sys
from receipt import HERE, REG as REGISTRY, TARGET as RELEASE, MODEL, SERVO, sha
from registry import verify

SCRIPT = r"""
set -euo pipefail
umask 077
[[ $(hostname) = raytracer ]]
scratch=$(mktemp -d "${TMPDIR:-/tmp}/servo-control-c-registry.XXXXXXXX")
cleanup() {
    cd "$HOME"
    rm -rf -- "$scratch"
    test ! -e "$scratch" || exit 1
    echo "Verified wrapper cleanup $scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR=$scratch PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RUST_MIN_STACK=12582912
ulimit -s 65536
cd "$scratch"
python3 -B -c "$1" "$HOME/benchmarks/base-models" "$2" "$3" "$4"
"""


def remote(action, *, release=RELEASE, registry=REGISTRY, inventory=None):
    if action not in ("install", "verify", "select", "rollback", "active"):
        raise ValueError(action)
    root = registry / release
    if inventory is None:
        inventory = MODEL / "base-model.json"
    if not inventory.is_file() and release == RELEASE:
        inventory = SERVO / "docs/benchmarks/unified-c-2026-12-28/base-model.json"
    digest = sha(inventory)
    verify(root, registry, digest, release)
    command = shlex.join(["systemd-run", "--user", "--pipe", "--wait", "--collect", "--quiet",
                          "--expand-environment=no", "-p", "MemoryMax=6G", "-p", "LimitSTACK=67108864",
                          "bash", "-c", SCRIPT, "bash", (HERE / "registry.py").read_text(), digest, action, release])
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o",
           "ServerAliveInterval=25", "raytracer", command]
    if action == "install":
        with subprocess.Popen(["tar", "czf", "-", "."], cwd=root, stdout=subprocess.PIPE) as tar:
            subprocess.run(ssh, stdin=tar.stdout, check=True)
            if tar.wait():
                raise ValueError("Incomplete bundle transfer")
    else:
        subprocess.run(ssh, stdin=subprocess.DEVNULL, check=True)


if __name__ == "__main__":
    remote(sys.argv[1])
