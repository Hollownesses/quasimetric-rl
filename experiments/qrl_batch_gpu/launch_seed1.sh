#!/usr/bin/env bash
# Repeat the four QRL/CVaR conditions with seed 1, reusing the seed-0 code.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=qrl_batch_seed1_20261215
venv="$HOME/cvar_qrl_gpu_20261215/.venv"
jobs=(qrl256 qrl1024 cvar256 cvar1024)
gpu_for() {
    case "$1" in
        qrl256|qrl1024) idx=0; uuid=GPU-822af9c7-f631-3824-b7d8-4a9b95b101c1 ;;
        cvar256|cvar1024) idx=1; uuid=GPU-e1c37517-efd5-9c43-093b-c6b9af8b6041 ;;
        *) exit 2 ;;
    esac
    [[ "$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
}
if [[ "${1:-status}" == status ]]; then
    for job in "${jobs[@]}"; do
        echo "$job"
        if [[ -r runs/$job/seed1/status.json ]]; then cat "runs/$job/seed1/status.json"; fi
    done
    exit 0
fi
if [[ "$1" == worker ]]; then
    job="$2"
    gpu_for "$job"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
    export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/seed1/$job" CUDA_CACHE_PATH="$PWD/.cache/seed1/$job/cuda"
    export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_ROOT/bin:$PATH"
    unset PYTHONPATH PYTHONOPTIMIZE
    test -x "$CUDA_ROOT/bin/ptxas"
    mkdir -p "$CUDA_CACHE_PATH"
    echo "start $(date -Is) $job seed=1 gpu=$idx uuid=$uuid"
    if [[ "$job" == cvar256 ]]; then
        # Keep the original B=256, M=1024, K=256 runner and its two-stage
        # resume check. Only redirect the output root after module import.
        entry='import sys, fcntl, signal, traceback
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "base"))
import train
folder = Path.cwd() / "runs" / "cvar256" / "seed1"
stage, flag, seed = sys.argv[1:]
assert flag == "--seed" and seed == "1"
with (folder/"writer.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stage == "train":
        signal.signal(signal.SIGTERM, train.interrupt)
        signal.signal(signal.SIGINT, train.interrupt)
    try:
        train.fit(folder, stage, int(seed))
    except Exception as exc:
        train.put(folder/"failure.json", dict(utc=train.timestamp(), reason=str(exc), trace=traceback.format_exc()))
        raise'
        if [[ ! -e runs/cvar256/seed1/benchmark.json ]]; then
            "$venv/bin/python" -B -u -c "$entry" bench --seed 1
        fi
        exec "$venv/bin/python" -B -u -c "$entry" train --seed 1
    fi
    exec "$venv/bin/python" -B -u run.py "$job" --seed 1
fi
[[ "$1" == start ]] || exit 2
shift
if (( $# )); then jobs=("$@"); fi
exec 9>start_seed1.lock
flock -n 9
for pass in 1 2; do
    for job in "${jobs[@]}"; do
        gpu_for "$job"
        if tmux -L "$socket" has-session -t "=$job" 2>/dev/null; then
            echo "Already running $job"
            exit 1
        fi
        pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
        read -r util used < <(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ,)
        echo "$(date -Is) GPU $idx $job util=$util MiB=$used pids=$pids"
        if [[ -z "$pids" ]]; then
            (( used < 128 && util < 5 )) || exit 1
        else
            for pid in $pids; do
                [[ "$(readlink "/proc/$pid/cwd")" == "$PWD" ]] || exit 1
                grep -qzx -- '--seed' "/proc/$pid/cmdline" || exit 1
                grep -qzx '1' "/proc/$pid/cmdline" || exit 1
            done
        fi
    done
    if [[ "$pass" == 1 ]]; then sleep 2; fi
done
for job in "${jobs[@]}"; do
    root=runs/$job/seed1
    mkdir -p "$root"
    tmux -L "$socket" new-session -d -s "$job" -c "$PWD" \
        "umask 077; bash launch_seed1.sh worker $job >> $root/train.log 2>&1; echo \$? > $root/train.exit" 9>&-
    echo "started $job seed=1"
done
