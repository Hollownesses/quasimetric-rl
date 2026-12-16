#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
venv="$HOME/qrl_power_gpu_20261215/.venv"
base="$HOME/qrl_paired_256_extra_20261216"
socket=qrl_power_pc_100k_20261216
root=runs/power_pc/seed13
card=GPU-822af9c7-f631-3824-b7d8-4a9b95b101c1
export QRL_PC_REFERENCE="$base/runs"
export CUDA_ROOT="$venv/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_ROOT/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
unset PYTHONPATH PYTHONOPTIMIZE
case "${1:-status}" in
 status)
    if [[ -f "$root/status.json" ]]; then cat "$root/status.json"; fi
    tmux -L "$socket" list-sessions 2>/dev/null || :
    exit 0 ;;
 check)
    export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
    export XDG_CACHE_HOME="$PWD/.cache/cpu" MPLCONFIGDIR="$PWD/.cache/cpu/mpl"
    "$venv/bin/python" -B -u verify.py | tee check.log
    "$venv/bin/python" -B -u train.py test | tee check_cpu.log
    echo ok > checks_passed
    exit 0 ;;
 worker)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$card" JAX_PLATFORMS=cuda,cpu
    export XDG_CACHE_HOME="$PWD/.cache/gpu"
    export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
    mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
    echo "seed 13 gpu 0 $card $(date -Is)"
    if [[ ! -s "$root/benchmark.json" ]]; then
        "$venv/bin/python" -B -u train.py bench
    fi
    exec "$venv/bin/python" -B -u train.py train ;;
 start) ;;
 *) exit 2 ;;
esac
exec 9>.start.lock
flock -n 9
if [[ -s "$root/results.json" ]] || tmux -L "$socket" has-session -t '=pc13' 2>/dev/null; then
    echo 'Already complete or running'
    exit 0
fi
test "$(cat checks_passed)" = ok
python3 -B - <<'PY'
import json,hashlib,pathlib
p=pathlib.Path('tests/power_pc/seed13')
test=json.loads((p/'test.json').read_text())
assert test['resume']['exact'] and test['finite'] and test['step']==100 and test['smoke_episodes']==5
assert json.loads((p/'config.json').read_text())['config']['batch_size']==256
for name,h in test['identity']['scripts'].items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()==h,name
PY
test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$card"
for pass in 1 2; do
    pids=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    (( $(wc -w <<< "$pids") <= 6 ))
    for pid in $pids; do
        test "$(readlink "/proc/$pid/cwd")" = "$base"
        grep -qzxF 'train.py' "/proc/$pid/cmdline"
        grep -qzxE '13|15|16' "/proc/$pid/cmdline"
    done
    free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "GPU 0, free MiB=$free, existing PIDs: $pids"
    (( free > 5000 ))
    if [[ "$pass" == 1 ]]; then sleep 2; fi
done
mkdir -p "$root"
tmux -L "$socket" new-session -d -s pc13 -c "$PWD" \
    "umask 077; bash launch.sh worker >> $root/train.log 2>&1; echo \$? > $root/worker.exit" 9>&-
echo 'Launched GPU 0 preconditioned seed 13'
