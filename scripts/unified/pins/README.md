# Pinned native sources

The imitation and PPO player used RustMage schema 227. The final evaluation
and promoted Control used schema 259. The main development runner has its own
search settings. These source patches reproduce the study without changing it.

Use a full Servo checkout containing the two commits below. The build scripts
call [stage.sh](stage.sh) in a fresh private directory and remove that directory
on exit. Keep RustMage's resource guard and the isolated Cargo target in place.
The Control row links to the archived release.

| Component | Source in Servo history | Changes applied in scratch | Recorded checksums |
| --- | --- | --- | --- |
| Human action replay | `dd669a9fa8fdcc140dcc26944aeb1490f8be5668` | [Bridge](bridge.patch) and the three Rust policy files | [Replay sources](bridge.sha256) |
| Training player | `f7c3ae1c08905212c80eb1361ac5169b0e91bccc` | [December 25 parent](training.patch), [trace](trace.patch), sequencing and [training overlays](../native/build.sh) | [Player sources](training.sha256) |
| Evaluation player | `dd669a9fa8fdcc140dcc26944aeb1490f8be5668` | [Evaluation adapter](release.patch) and [shared graph](../graph_overlay.py) | [Evaluation sources](evaluation.sha256) |
| Control | Evaluation player | [Registration and paired replay](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/scripts/unified/release/install_overlay.py) | [Installed sources](https://github.com/altf4/servo/blob/9ae7c71d6e207775f79f09682051c5663f2635f9/docs/benchmarks/unified-c-2026-12-28/sources.sha256) |

The training base has the same belief-search tree as the original local
commit `aeedeb1`. The evaluation adapter includes the relevant changes from
`9058514` and the previous player. Both parent patches include the shared
card and value code used by the study. The original local commits are
unnecessary for reconstruction. The release build checks the complete
evaluation source list before adding the Control registration.

The scripts assume a workspace with Servo in `servo/`, the experiment inputs
in `outputs/`, and installed releases in `replays/numpy/base-models/`.
The RustMage checkout sits alongside the workspace. The replay converter
in `servo/.local/search-20261216/runtime/`, previous local model releases,
recordings and experiment outputs are external inputs. They remain necessary
for the corresponding training, verification and packaging commands.
