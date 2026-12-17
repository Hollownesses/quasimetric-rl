#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
socket=cvar_causal_20261216
if [[ "$1" == --worker ]]; then
    export CUDA_ROOT="$HOME/cvar_qrl_gpu_20261215/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    unset PYTHONPATH PYTHONOPTIMIZE JAX_COMPILATION_CACHE_DIR
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/cpu_$2" MPLCONFIGDIR="$PWD/.cache/cpu_$2/mpl"
    exec nice -n 10 taskset -c "$3" "$HOME/cvar_qrl_gpu_20261215/.venv/bin/python" -B -u trajectory.py "$2"
fi
n=0
for job in I0S0 I0S1 I1S0 I1S1 A B C D; do
    cores=$((64+n*2))-$((65+n*2))
    ((++n))
    if [[ " $* " == *" $job "* ]]; then
        tmux -L "$socket" new-session -d -s "probe_$job" -c "$PWD" \
            "umask 077; bash probes.sh --worker $job $cores >> runs/$job/cpu.log 2>&1; echo \$? > runs/$job/cpu.exit"
    fi
done
