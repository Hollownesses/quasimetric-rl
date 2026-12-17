#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=qrl_batch_gpu_20261215
venv="$HOME/cvar_qrl_gpu_20261215/.venv"
jobs=(qrl256 qrl1024 cvar1024 fixed1024)
cards=(GPU-822af9c7-f631-3824-b7d8-4a9b95b101c1 GPU-e1c37517-efd5-9c43-093b-c6b9af8b6041)
select_card() {
    case "$1" in
        qrl256|qrl1024) idx=0 ;;
        cvar1024|fixed1024) idx=1 ;;
        *) exit 2 ;;
    esac
    card=${cards[$idx]}
    [[ "$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)" == "$card" ]]
}
check_card() {
    local pid used util
    read -r util used < <(nvidia-smi -i "$card" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ,)
    local pids
    pids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    echo "$(date -Is) gpu=$idx util=$util used_MiB=$used pids=$pids"
    for pid in $pids; do
        # A restart is allowed to share with this launcher's paired process.
        [[ "$(readlink "/proc/$pid/cwd")" == "$PWD" ]] || { echo "GPU $idx has another user or experiment"; exit 1; }
        grep -qzx 'run.py' "/proc/$pid/cmdline" || exit 1
    done
    if [[ -z "$pids" ]]; then
        (( used < 128 && util < 5 )) || exit 1
    fi
}
if [[ "${1:-status}" == status ]]; then
    for job in "${jobs[@]}"; do
        echo "$job"
        f="runs/$job/seed0/status.json"
        if [[ -f "$f" ]]; then cat "$f"; fi
    done
    exit 0
fi
if [[ "$1" == worker ]]; then
    select_card "$2"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card"
    export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/$2" CUDA_CACHE_PATH="$PWD/.cache/$2/cuda"
    export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_ROOT/bin:$PATH"
    unset PYTHONPATH PYTHONOPTIMIZE
    test -x "$CUDA_ROOT/bin/ptxas"
    mkdir -p "$CUDA_CACHE_PATH"
    echo "start $(date -Is) $2 gpu=$idx uuid=$card"
    exec "$venv/bin/python" -B -u run.py "$2" --seed 0
fi
[[ "$1" == start ]] || exit 2
shift
if (( $# )); then jobs=("$@"); fi
exec 9>start.lock
flock -n 9
for pass in 1 2; do
    for job in "${jobs[@]}"; do
        select_card "$job"
        if tmux -L "$socket" has-session -t "=$job" 2>/dev/null; then
            echo "$job already running"
            exit 1
        fi
        check_card
    done
    if [[ "$pass" == 1 ]]; then sleep 2; fi
done
for job in "${jobs[@]}"; do
    root=runs/$job/seed0
    mkdir -p "$root"
    tmux -L "$socket" new-session -d -s "$job" -c "$PWD" \
        "umask 077; bash launch.sh worker $job >> $root/train.log 2>&1; echo \$? > $root/train.exit" 9>&-
    echo "started $job"
done
