#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=qrl_paired_256
venv="$HOME/qrl_power_gpu_20261215/.venv"
if [[ "${1:-status}" == status ]]; then
    tmux -L "$socket" list-sessions 2>/dev/null || :
    exec python3 -B ../report.py --batch-size 256
fi
action=$1
case "$action:$#" in
    start:1) idx=1 ;;  # Original four-seed batch.
    start:2) idx=$2 ;;
    start:3|worker:4) idx=$3 ;;
    *) echo "Usage: bash launch.sh start [GPU | SEED GPU]" >&2; exit 2 ;;
esac
case "$idx" in
    0) seeds=(13 15 16); card=GPU-822af9c7-f631-3824-b7d8-4a9b95b101c1 ;;
    1) seeds=(10 11 12 14); card=GPU-e1c37517-efd5-9c43-093b-c6b9af8b6041 ;;
    2) seeds=(17 18 19); card=GPU-96ac0895-70fe-9c4a-9a35-20b7207dc82f ;;
    *) exit 2 ;;
esac
if (( $# >= 3 )); then
    seed=$2
    [[ "$seed" =~ ^1[0-9]$ && " ${seeds[*]} " == *" $seed "* ]] || exit 2
    seeds=("$seed")
fi
entry=train.py
test "$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)" = "$card"
if [[ "$action" == worker ]]; then
    method=$4
    case "$method" in qrl|damped) ;; *) exit 2 ;; esac
    root="runs/$method/seed$seed"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card"
    export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/$method/seed$seed"
    export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
    export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_ROOT/bin:$PATH"
    unset PYTHONPATH PYTHONOPTIMIZE
    test -x "$CUDA_ROOT/bin/ptxas"
    mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
    echo "$(date -Is) $method batch=256 seed=$seed gpu=$idx uuid=$card"
    if [[ ! -s "$root/benchmark.json" ]]; then
        "$venv/bin/python" -B -u "$entry" "$method" bench --seed "$seed"
    fi
    exec "$venv/bin/python" -B -u "$entry" "$method" train --seed "$seed"
fi
[[ "$action" == start ]] || exit 2
mkdir -p runs
exec 9>runs/.launch.lock
flock -n 9
jobs=()
for seed in "${seeds[@]}"; do
    for method in qrl damped; do
        name="${method}_$seed"
        if [[ -s "runs/$method/seed$seed/results.json" ]] || tmux -L "$socket" has-session -t "=$name" 2>/dev/null; then
            echo "Already complete or running $name"
        else
            jobs+=("$name")
        fi
    done
done
(( ${#jobs[@]} > 0 )) || exit 0
for pass in 1 2; do
    ids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    read -r util used total < <(nvidia-smi -i "$card" --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | tr -d ,)
    echo "$(date -Is) GPU $idx util=$util used=$used total=$total pids=$ids"
    if [[ -z "$ids" ]]; then
        (( used < 256 && util < 5 )) || exit 1
    else
        for pid in $ids; do
            [[ "$(readlink "/proc/$pid/cwd")" == "$PWD" ]] || exit 1
            grep -qzxF 'train.py' "/proc/$pid/cmdline" || exit 1
        done
        (( total-used > 12000 )) || exit 1
        # The two six-job groups also limit concurrent processes.
        if [[ "$idx" != 1 ]]; then
            (( $(wc -w <<< "$ids") + ${#jobs[@]} <= 6 )) || exit 1
        fi
    fi
    if [[ "$pass" == 1 ]]; then sleep 2; fi
done
for name in "${jobs[@]}"; do
    method="${name%_*}"
    seed="${name##*_}"
    root="runs/$method/seed$seed"
    mkdir -p "$root"
    tmux -L "$socket" new-session -d -s "${method}_$seed" -c "$PWD" \
        "umask 077; bash launch.sh worker $seed $idx $method >> $root/train.log 2>&1; echo \$? > $root/worker.exit" 9>&-
    echo "launched $method seed=$seed gpu=$idx"
done
