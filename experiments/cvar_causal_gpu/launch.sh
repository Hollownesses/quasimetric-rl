#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=cvar_causal_20261216
venv="$HOME/cvar_qrl_gpu_20261215/.venv"
uuid=GPU-e1c37517-efd5-9c43-093b-c6b9af8b6041
[[ "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
action="$1"
shift
if [[ "$action" == worker ]]; then
    job="$1"
    mode="$2"
    root="$PWD/runs/$job"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
    export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/$job" CUDA_CACHE_PATH="$PWD/.cache/$job/cuda"
    export MPLCONFIGDIR="$PWD/.cache/$job/mpl"
    export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_ROOT/bin:$PATH"
    unset PYTHONPATH PYTHONOPTIMIZE
    test -x "$CUDA_ROOT/bin/ptxas"
    mkdir -p "$CUDA_CACHE_PATH"
    echo "start $(date -Is) $job gpu=1 uuid=$uuid mode=$mode"
    if [[ "$mode" == start ]]; then
        "$venv/bin/python" -B -u train_causal.py "$job"
    fi
    if [[ -f measure.py ]]; then
        "$venv/bin/python" -B -u measure.py "$job"
    fi
    echo "end $(date -Is) $job"
    exit 0
fi
[[ "$action" == start || "$action" == eval ]] || exit 2
exec 9>start.lock
flock -n 9
for job in "$@"; do
    case "$job" in I[01]S[01]|A|B|C|D) ;; *) exit 2 ;; esac
    if tmux -L "$socket" has-session -t "=$job" 2>/dev/null; then
        echo "already active $job"; exit 2
    fi
done
for pid in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do
    [[ "$(readlink /proc/$pid/cwd)" == "$PWD" ]] || { echo "GPU 1 busy pid $pid"; exit 3; }
done
nvidia-smi -i 1 --query-gpu=name,utilization.gpu,memory.used --format=csv
for job in "$@"; do
    root=runs/"$job"
    mkdir -p "$root"
    tmux -L "$socket" new-session -d -s "$job" -c "$PWD" \
        "umask 077; bash launch.sh worker $job $action >> $root/run.log 2>&1; echo \$? > $root/$action.exit" 9>&-
    echo "started $job ($action)"
done
