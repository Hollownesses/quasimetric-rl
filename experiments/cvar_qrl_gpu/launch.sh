#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
stage=${1:-status}
seed=${2:-0}
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
if [[ "$stage" == status ]]; then
    for f in "runs/seed$seed"/{status,latest}.json; do
        if [[ -r "$f" ]]; then cat "$f"; fi
    done
    exit 0
fi
if [[ "$stage" != bench && "$stage" != train ]]; then
    echo 'Usage: bash launch.sh bench|train|status [seed]' >&2
    exit 2
fi
# Refuse to spill to cards 0 or 1, including if the PCI order changes after a reboot.
expected="GPU-96ac0895-70fe-9c4a-9a35-20b7207dc82f"
card=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
[[ "$card" == "$expected" ]] || { echo "GPU 2 identity changed: $card"; exit 1; }
for check in 1 2; do
    snapshot=$(nvidia-smi -i "$card" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    pids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    echo "$(date -Is) GPU 2 $card util%,MiB=$snapshot pids=$pids"
    [[ "$snapshot" =~ ^0,[[:space:]]*([0-9]+)$ && -z "$pids" ]] || { echo 'GPU 2 is occupied'; exit 1; }
    (( BASH_REMATCH[1] < 128 )) || { echo 'GPU 2 memory is in use'; exit 1; }
    if [[ "$check" == 1 ]]; then sleep 2; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card"
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export CUDA_ROOT="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_ROOT/bin:$PATH"
unset PYTHONPATH PYTHONOPTIMIZE
test -x "$CUDA_ROOT/bin/ptxas"
exec .venv/bin/python -B -u train.py "$stage" --seed "$seed"
