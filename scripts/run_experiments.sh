#!/usr/bin/env bash
# Select existing experiment entry points; no model or solver implementation here.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}python}"
OUTPUT_ROOT="${SUPPLEMENT_OUTPUT_ROOT:-$PROJECT_DIR/results}"
PREVIEW=0
SELECTORS=()
TASKS=()

usage() {
    cat <<'EOF'
Usage: bash scripts/run_experiments.sh [main|supplementary] [OPTIONS]

  main           All 180 primary configurations
  supplementary  All original and revision supplementary experiments

Options:
  --list / --help    Show this menu without running anything
  --preview         Print exact commands only; no Python, inputs or outputs
  --dry-run         Alias of --preview (dispatcher only)
  --workers N       Queue concurrency, 1..18; continuity keeps its six A/B2 jobs
  --out-root PATH   Parent output directory (default: project/results)

Choose exactly one option. No selection opens this two-option menu.
supplementary runs all nine supplementary groups sequentially and stops on failure.
Input preparation is separate. Experiment settings are unchanged.

Input environment (paths can be outside this repository):
  PYTHON_BIN              Python in the existing experiment environment
  WORKLOAD_CACHE_DIR      Existing paired workload PKL cache
  WORKLOAD_PATH / ALIBABA_ROOT  Original trace identity; ALIBABA_ROOT also raw input
  PROFILES_DIR            Alternative complete compact profiles (except continuity)
  HOURLY_CARBON_ROOT      Main EM-CPNDCNZ directory
  CARBON_DATASET_DIR      Parent of EM-CPNDCNZ, EM-CPNDCNZ-2023, EM-CPNDCNZ-2024
  CONTINUITY_MIXED_CACHE  Existing/imported mixed seven-day cache
  WORKERS                Optional queue concurrency (original groups: 4;
                         revision 1/2/4/5: 18, as in their original Bash launchers)
EOF
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }

while (($#)); do
    case "$1" in
        --help|-h|--list) usage; exit 0 ;;
        --preview|--dry-run) PREVIEW=1; shift ;;
        --workers)
            (($# >= 2)) || fail '--workers needs a value'
            WORKERS="$2"; shift 2 ;;
        --out-root)
            (($# >= 2)) || fail '--out-root needs a path'
            OUTPUT_ROOT="$2"; shift 2 ;;
        -*) fail "Unknown option: $1" ;;
        *) SELECTORS+=("$1"); shift ;;
    esac
done

if [[ -n "${WORKERS:-}" ]]; then
    [[ "$WORKERS" =~ ^([1-9]|1[0-8])$ ]] || fail '--workers / WORKERS must be 1..18'
fi
[[ -n "$OUTPUT_ROOT" ]] || fail 'Output root cannot be empty'
# Interpret a relative --out-root from the caller, not from the project directory.
if [[ "$OUTPUT_ROOT" != /* && ! "$OUTPUT_ROOT" =~ ^[A-Za-z]:[/\\] ]]; then
    OUTPUT_ROOT="$PWD/$OUTPUT_ROOT"
fi

if ((${#SELECTORS[@]} == 0)); then
    [[ -t 0 ]] || fail 'Choose main or supplementary; use --list for details'
    usage
    printf '\nSelect main or supplementary (q to quit): '
    read -r selection || exit 0
    [[ "$selection" != q && "$selection" != Q ]] || exit 0
    [[ -n "$selection" ]] || exit 0
    SELECTORS=("$selection")
fi

((${#SELECTORS[@]} == 1)) || fail 'Choose exactly one option: main or supplementary'
case "${SELECTORS[0]}" in
    main) TASKS=(main) ;;
    supplementary) TASKS=(foundation alpha-beta one-gbps country-accounting 1 2 3 4 5) ;;
    *) fail 'Supported selections: main or supplementary' ;;
esac

for task in "${TASKS[@]}"; do
    CMD=("$PYTHON_BIN" -B -X utf8 -u)
    case "$task" in
        main)
            CMD+=("$SCRIPT_DIR/main_180/run.py" --out "$OUTPUT_ROOT/main"
                  --workers "${WORKERS:-4}")
            [[ -z "${HOURLY_CARBON_ROOT:-}" ]] || CMD+=(--carbon-dir "$HOURLY_CARBON_ROOT")
            if [[ -n "${PROFILES_DIR:-}" ]]; then
                CMD+=(--profiles "$PROFILES_DIR")
            elif [[ -n "${WORKLOAD_CACHE_DIR:-}" ]]; then
                CMD+=(--workload-cache-dir "$WORKLOAD_CACHE_DIR")
            fi
            trace_identity="${WORKLOAD_PATH:-${ALIBABA_ROOT:-}}"
            [[ -z "$trace_identity" ]] || CMD+=(--workload-path "$trace_identity")
            ;;
        foundation|alpha-beta|one-gbps|country-accounting)
            case "$task" in
                foundation) entry=supplement_experiments.py ;;
                alpha-beta) entry=alpha_beta/experiments.py ;;
                one-gbps) entry=alpha_beta/one_gbps/run.py ;;
                country-accounting) entry=country_accounting/run.py ;;
            esac
            CMD+=("$SCRIPT_DIR/supplement_00_original/$entry"
                  --out "$OUTPUT_ROOT/supplement/$task" --workers "${WORKERS:-4}")
            carbon_dataset="${CARBON_DATASET_DIR:-}"
            if [[ -z "$carbon_dataset" && -n "${HOURLY_CARBON_ROOT:-}" ]]; then
                carbon_dataset="$(dirname -- "$HOURLY_CARBON_ROOT")"
            fi
            [[ -z "$carbon_dataset" ]] || CMD+=(--carbon-dataset-dir "$carbon_dataset")
            if [[ -n "${PROFILES_DIR:-}" ]]; then
                CMD+=(--profiles "$PROFILES_DIR")
            elif [[ -n "${WORKLOAD_CACHE_DIR:-}" ]]; then
                CMD+=(--workload-cache-dir "$WORKLOAD_CACHE_DIR")
            fi
            trace_identity="${WORKLOAD_PATH:-${ALIBABA_ROOT:-}}"
            [[ -z "$trace_identity" ]] || CMD+=(--workload-path "$trace_identity")
            ;;
        1) CMD+=("$SCRIPT_DIR/supplement_01_country_load/run.py"
                 --out "$OUTPUT_ROOT/daynight_2030_36_plus_3_controls_capacity_v2") ;;
        2) CMD+=("$SCRIPT_DIR/supplement_02_transfer_eligibility/run.py"
                 --out "$OUTPUT_ROOT/permission_2030_base_cp_18cases") ;;
        3)
            # Match run_6_terminals.sh BEFORE importing NumPy/SciPy in the parent.
            export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
            CMD+=("$SCRIPT_DIR/supplement_03_execution_continuity/run.py"
                  --launch process --out "$OUTPUT_ROOT/revision_03_execution_continuity")
            ;;
        4) CMD+=("$SCRIPT_DIR/supplement_04_linearization_audit/run.py" --scope all36
                 --out "$OUTPUT_ROOT/revision_04_linearization_all36") ;;
        5) CMD+=("$SCRIPT_DIR/supplement_05_pue_sensitivity/run.py" --scope base9
                 --out "$OUTPUT_ROOT/revision_05_pue_base9_annual") ;;
    esac
    case "$task" in
        1|2|4|5)
            [[ -z "${PROFILES_DIR:-}" ]] || CMD+=(--profiles "$PROFILES_DIR")
            trace_identity="${WORKLOAD_PATH:-${ALIBABA_ROOT:-}}"
            [[ -z "$trace_identity" ]] || CMD+=(--workload-path "$trace_identity")
            ;;
    esac
    case "$task" in
        1|2|4|5) CMD+=(--workers "${WORKERS:-18}") ;;
    esac
    printf '\n[%s] ' "$task"
    printf '%q ' "${CMD[@]}"
    printf '\n'
    if ((PREVIEW)); then
        continue
    fi
    if "${CMD[@]}"; then
        printf '[%s] Completed.\n' "$task"
    else
        code=$?
        printf '[%s] Stopped with exit %s. Subsequent experiments were not started.\n' "$task" "$code" >&2
        exit "$code"
    fi
done
