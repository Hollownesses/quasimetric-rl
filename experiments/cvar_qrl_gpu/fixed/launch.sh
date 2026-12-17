#!/usr/bin/env bash
# Only the matching primary run may already be on this card.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
stage=${1:-status}
if [[ "$stage" == status ]]; then
    for f in fixed/runs/seed0/{status,latest}.json; do
        if [[ -r "$f" ]]; then cat "$f"; fi
    done
    exit 0
fi
[[ "$stage" == bench || "$stage" == train ]] || exit 2
exec 8>fixed/launcher.lock
flock -n 8 || { echo 'Fixed control is already active'; exit 1; }
card=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
[[ "$card" == "GPU-96ac0895-70fe-9c4a-9a35-20b7207dc82f" ]] || { echo 'Physical GPU 2 changed'; exit 1; }
for pass in 1 2; do
    pids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits)
    used=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "$(date -Is) GPU 2 $card other PIDs=$pids memory MiB=$used"
    [[ "$used" =~ ^[0-9]+$ ]] && (( used < 4096 )) || exit 1
    if [[ -n "$pids" ]]; then
        primary=$(.venv/bin/python -B -c 'import json;print(json.load(open("runs/seed0/status.json"))["pid"])')
        [[ "$primary" =~ ^[0-9]+$ && "$pids" == "$primary" ]] || { echo 'Another GPU user is present'; exit 1; }
        [[ "$(readlink "/proc/$primary/cwd")" == "$PWD" ]] || exit 1
        [[ "$(tr '\0' ' ' < "/proc/$primary/cmdline")" == *"train.py train --seed 0 "* ]] || exit 1
    else
        (( used < 128 )) || exit 1
    fi
    if [[ "$pass" == 1 ]]; then sleep 2; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card"
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/fixed/.cache" CUDA_CACHE_PATH="$PWD/fixed/.cache/cuda"
export CUDA_ROOT="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_ROOT/bin:$PATH"
unset PYTHONPATH PYTHONOPTIMIZE
test -x "$CUDA_ROOT/bin/ptxas"
.venv/bin/python -B fixed/build.py
exec .venv/bin/python -B -u fixed/generated/train.py "$stage" --seed 0
