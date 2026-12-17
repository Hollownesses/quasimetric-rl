#!/usr/bin/env bash
# Only for the four B=256 cells. A common JAX cache, cross-checked by replay.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=cvar_causal_20261216
venv="$HOME/cvar_qrl_gpu_20261215/.venv"
uuid=GPU-e1c37517-efd5-9c43-093b-c6b9af8b6041
cells=(I0S0 I0S1 I1S0 I1S1)
if [[ "$1" == worker ]]; then
    job="$2"
    expt="shared/runs/$job"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/rep_$job" CUDA_CACHE_PATH="$PWD/.cache/rep_$job/cuda"
    export MPLCONFIGDIR="$PWD/.cache/rep_$job/mpl"
    export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_ROOT/bin:$PATH"
    export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/paired256"
    export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.25
    unset PYTHONPATH PYTHONOPTIMIZE
    mkdir -p "$CUDA_CACHE_PATH"
    if [[ "$job" != I0S0 ]]; then
        while [[ ! -r shared/canonical.json ]]; do
            [[ ! -f shared/runs/I0S0/failure.json ]] || exit 3
            sleep 2
        done
    fi
    [[ "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
    echo "start $(date -Is) $job common XLA cache on GPU 1"
    "$venv/bin/python" -B -u paired_cross.py train "$job"
    env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' nice -n 10 taskset -c "$3" \
        "$venv/bin/python" -B -u paired_cross.py cpu "$job" >> "$expt/cpu.log" 2>&1 &
    cpu=$!
    "$venv/bin/python" -B -u paired_cross.py eval "$job"
    wait "$cpu"
    exit 0
fi
[[ "$1" == start ]] || exit 2
shift
exec 9>shared.lock
flock -n 9
for pid in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do
    [[ "$(readlink /proc/$pid/cwd)" == "$PWD" ]] || { echo "GPU 1 busy pid $pid"; exit 3; }
done
n=0
for job in "${cells[@]}"; do
    cores=$((80+n*2))-$((81+n*2))
    ((++n))
    if [[ " $* " == *" $job "* ]]; then
        root=shared/runs/"$job"
        mkdir -p "$root"
        tmux -L "$socket" new-session -d -s "shared_$job" -c "$PWD" \
            "umask 077; bash shared.sh worker $job $cores >> $root/run.log 2>&1; echo \$? > $root/start.exit" 9>&-
        echo "started common-cache replication $job"
    fi
done
