#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

# Edit these paths or export them before running. Alibaba is a cache identity;
# this experiment never scans raw Alibaba data or rebuilds workload caches.
export WORKLOAD_CACHE_DIR="${WORKLOAD_CACHE_DIR:-/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache}"
export ALIBABA_ROOT="${ALIBABA_ROOT:-/home/buhan/Datasets/cluster-trace-gpu-v2026}"
export HOURLY_CARBON_ROOT="${HOURLY_CARBON_ROOT:-/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ}"
export PERMISSION_OUT="${PERMISSION_OUT:-$PROJECT_DIR/results/permission_2030_base_cp_18cases}"
export PYTHONDONTWRITEBYTECODE=1

# Same bounded worker-queue style as daynight_sensitivity/run_18_terminals.sh.
# Four methods run sequentially in each case; windows remain sequential.
exec "${PYTHON_BIN:-python}" -B -X utf8 "$SCRIPT_DIR/run.py" --workers 18 "$@"
