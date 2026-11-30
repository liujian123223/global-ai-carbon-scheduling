#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

# Change these paths here, or export the corresponding variables before running.
# ALIBABA_ROOT is the source identity recorded in the existing paired cache.
# This launcher reads the cache only; it never rebuilds it or scans raw Alibaba data.
export WORKLOAD_CACHE_DIR="${WORKLOAD_CACHE_DIR:-/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache}"
export ALIBABA_ROOT="${ALIBABA_ROOT:-/home/buhan/Datasets/cluster-trace-gpu-v2026}"
export HOURLY_CARBON_ROOT="${HOURLY_CARBON_ROOT:-/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ}"
export DAYNIGHT_OUT="${DAYNIGHT_OUT:-$PROJECT_DIR/results/daynight_2030_36_plus_3_controls_capacity_v2}"
export PYTHONDONTWRITEBYTECODE=1

# Up to 18 independent cases; the remaining cases queue automatically.
# Each case has its own logs and uses one solver thread. Original memory guards apply.
exec "${PYTHON_BIN:-python}" -B -X utf8 "$SCRIPT_DIR/run.py" --workers 18 --workload-path "$ALIBABA_ROOT" "$@"
