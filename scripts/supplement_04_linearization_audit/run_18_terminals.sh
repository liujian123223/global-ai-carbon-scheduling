#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORKLOAD_CACHE_DIR="${WORKLOAD_CACHE_DIR:-/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache}"
export ALIBABA_ROOT="${ALIBABA_ROOT:-/home/buhan/Datasets/cluster-trace-gpu-v2026}"
export HOURLY_CARBON_ROOT="${HOURLY_CARBON_ROOT:-/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}python}"
exec "$PYTHON_BIN" -B -u "$SCRIPT_DIR/run.py" --scope all36 --workers 18 "$@"
