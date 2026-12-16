#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
stage=${1:-status}
if [[ "$stage" == status ]]; then
    exec python3 -B status.py
fi
case "$stage" in
  bench|train) ;;
  *) echo 'Use bash launch.sh bench|train|status [damped|schedule]'; exit 2 ;;
esac
if [[ $# -ge 2 ]]; then
    case "$2" in damped|schedule) arms=("$2");; *) exit 2;; esac
else
    arms=(damped schedule)
fi
exec 9> .pair.lock
flock -n 9 || { echo 'A launcher already holds the paired run lock'; exit 1; }
card=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
[[ "$card" == GPU-* && "$card" == "$(cat gpu2.uuid)" ]] || { echo 'GPU 2 identity changed'; exit 1; }
for sample in 1 2; do
    usage=$(nvidia-smi -i "$card" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    pids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    echo "$(date -Is) GPU 2 $card util%,MiB=$usage pids=$pids"
    [[ "$usage" =~ ^0,[[:space:]]*([0-9]+)$ && -z "$pids" ]] || { echo 'GPU 2 occupied'; exit 1; }
    (( BASH_REMATCH[1] < 128 )) || { echo 'GPU 2 occupied'; exit 1; }
    if [[ "$sample" == 1 ]]; then sleep 3; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card"
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda" MPLCONFIGDIR="$PWD/.cache/mpl"
export CUDA_ROOT="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_ROOT/bin:$PATH"
unset PYTHONPATH PYTHONOPTIMIZE
test -x "$CUDA_ROOT/bin/ptxas"
if [[ "$stage" == train ]]; then
    for name in damped schedule; do test -s "runs/$name/benchmark.json"; done
fi
pids=()
for name in "${arms[@]}"; do
    mkdir -p "runs/$name"
    .venv/bin/python -B -u train.py "$name" "$stage" >> "runs/$name/$stage.log" 2>&1 &
    pid=$!
    echo "$pid" > "runs/$name/$stage.pid"
    echo "$name $stage pid=$pid"
    pids+=("$pid")
done
trap 'for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; wait; exit 130' INT TERM
rc=0
for pid in "${pids[@]}"; do
    if wait "$pid"; then echo "pid=$pid finished"; else rc=$?; echo "pid=$pid exit=$rc"; fi
done
exit "$rc"
