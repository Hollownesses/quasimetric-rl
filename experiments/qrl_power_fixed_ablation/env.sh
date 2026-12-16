#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
umask 077
V="$HOME/qrl_power_gpu_20261215/.venv"
CARD=GPU-822af9c7-f631-3824-b7d8-4a9b95b101c1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CARD" JAX_PLATFORMS=cuda,cpu
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_ROOT="$V/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_ROOT/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.cache/${1:-prep}"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
unset PYTHONPATH PYTHONOPTIMIZE
mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
test -x "$CUDA_ROOT/bin/ptxas"
