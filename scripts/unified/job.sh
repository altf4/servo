set -euo pipefail
umask 077
[[ $TMPDIR == /tmp/servo-unified-"$PHASE".???????? && $RESULTS == "$HOME/benchmarks/servo-unified-architecture-20261226/$PHASE" ]]
export BENCH="$HOME/benchmarks" STUDY="$(dirname "$RESULTS")"
export CONTROL=$BENCH/base-models/belief-search-unified-2026-12-25
export CARGO_TARGET_DIR=$TMPDIR/target PYTHONDONTWRITEBYTECODE=1
export KERAS_HOME=$TMPDIR/k XDG_CACHE_HOME=$TMPDIR/cache CUDA_CACHE_PATH=$TMPDIR/cuda
export TORCH_HOME=$TMPDIR/torch OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.80
export RUST_MIN_STACK=12582912 MALLOC_ARENA_MAX=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export LD_LIBRARY_PATH="$CONTROL/bin"
cd "$TMPDIR"
sha256sum -c --quiet inputs.sha256
echo "Start $PHASE at $(date -Is) on $(hostname)"
df -h /mnt/c /tmp
free -h
ulimit -s 65536
(cd "$CONTROL"; sha256sum --check --quiet SHA256SUMS; sha256sum base-model.json)
install -m755 belief-search "$RESULTS/belief-search"
cp native.sha256 "$RESULTS/"
"$RESULTS/belief-search" verify-engine
"$RESULTS/belief-search" verify-control "$CONTROL"
runtime=$BENCH/search-rl-100k-20261217/precision-v2/torch
python=$runtime/bin/python
extra=$TMPDIR/gpu
"$BENCH/mtgo-cpu-gpu-20261024/tools/uv" pip install --cache-dir "$BENCH/.cache/uv" --python "$python" \
  --target "$extra" --no-deps torch==2.9.0 nvidia-cublas-cu12==12.8.4.1 nvidia-cudnn-cu12==9.10.2.21
libs=$extra/torch/lib
for lib in "$extra"/nvidia/*/lib "$runtime"/lib/python*/site-packages/nvidia/*/lib; do
    if [[ -d $lib ]]; then libs="$libs:$lib"; fi
done
export PYTHONPATH="$extra" LD_LIBRARY_PATH="$libs:$CONTROL/bin:/usr/lib/wsl/lib"
export LIBPOLICY=$TMPDIR/libpolicy.so
ln -s "$RESULTS/belief-search" "$TMPDIR/rl"
mapfile -t opts < options
program=main.py
if [[ "$PHASE" == probe-device* ]]; then program=device_probe.py; opts=(); fi
"$python" -Bu telemetry.py "$RESULTS/telemetry.csv" -- "$python" -Bu "$program" "${opts[@]}"
(cd "$CONTROL"; sha256sum --check --quiet SHA256SUMS)
echo "Finished $PHASE at $(date -Is)"
