#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export ALIBABA_ROOT="${ALIBABA_ROOT:-/home/buhan/Datasets/cluster-trace-gpu-v2026}"
export WORKLOAD_CACHE_DIR="${WORKLOAD_CACHE_DIR:-/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache}"
export HOURLY_CARBON_ROOT="${HOURLY_CARBON_ROOT:-/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ}"
export CONTINUITY_MIXED_CACHE="${CONTINUITY_MIXED_CACHE:-$PROJECT_DIR/results/revision_03_continuity_cache}"
export CONTINUITY_AB2_24_OUT="${CONTINUITY_AB2_24_OUT:-$PROJECT_DIR/results/revision_03_execution_continuity}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}python}"
exec "$PYTHON_BIN" -B -u "$SCRIPT_DIR/run.py" "$@"
