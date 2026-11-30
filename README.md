# Global AI Carbon-Aware Scheduling

Research code accompanying *Carbon-aware spatiotemporal workload scheduling for AI data centers across countries: Net emission reduction potential and operational impacts*. The model compares local immediate execution (LI), temporal migration (TM), spatial migration (SM), and joint spatiotemporal migration (JSM) across 24 countries.

## Code structure

| Path | Purpose |
| --- | --- |
| `core/` | Workload modeling, scheduling optimization, and energy and emissions accounting. |
| `dataset/` | Capacity, facility, and cross-border migration parameters. |
| `scripts/main_180/` | 180 configurations: five years × four demand pathways × three grid pathways × three governance scenarios. |
| `scripts/supplement_00_original/` | Workload, model, historical-profile, and network sensitivity analyses; national transmission-emissions accounting. |
| `scripts/supplement_01_country_load/` | Country-level workload allocation. |
| `scripts/supplement_02_transfer_eligibility/` | Cross-border migration eligibility. |
| `scripts/supplement_03_execution_continuity/` | Hourly aggregated scheduling versus continuous execution. |
| `scripts/supplement_04_linearization_audit/` | Linearized versus full-model emissions accounting. |
| `scripts/supplement_05_pue_sensitivity/` | Country-specific, uniform, and regional PUE sensitivity. |
| `scripts/preprocessing/` | Carbon scenarios using 2023 and 2024 reference profiles. |
| `scripts/requirements.yml` | Original Conda environment. |

The `_impl` directories and experiment 03's `original/` directory are required dependencies.

## Installation

Use Linux x86-64 and Bash. The recorded environment uses Python 3.10.20. Run all commands from the repository root.

```bash
conda env create -n apen-scheduling -f scripts/requirements.yml
conda activate apen-scheduling
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
```

## Data preparation

Raw third-party data and experimental outputs are excluded. Obtain [Alibaba GPU v2026 traces](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2026/docs/data_download.md) and [Electricity Maps](https://www.electricitymaps.com/) data under their access terms. Commercial [Data Center Map](https://www.datacentermap.com/) facility records are not redistributed; derived model parameters are provided in `dataset/` and the Supplementary Material.

Set absolute paths to the local inputs:

```bash
export ALIBABA_ROOT="/path/to/cluster-trace-gpu-v2026"
export WORKLOAD_PATH="$ALIBABA_ROOT"
export WORKLOAD_CACHE_DIR="/path/to/workload_profile_cache"
export CARBON_DATASET_DIR="/path/to/carbon_dataset"
export HOURLY_CARBON_ROOT="$CARBON_DATASET_DIR/EM-CPNDCNZ"
unset PROFILES_DIR
```

**Workloads.** Extract `asi_opensource_pod_hourly` and `asi_opensource_server_hourly` under `ALIBABA_ROOT` or its `data/` directory, preserving all `day=*/hour=*/*.parquet` partitions for days 0–184. Use a cache directory containing one compatible `workload_profile_*.pkl` and its same-named companion in `827_direct_offline_labels_v1/`. When reusing caches, retain their recorded `WORKLOAD_PATH` identity. Experiment 03 additionally requires the first seven days of raw pod data; compact profiles alone are insufficient for the full supplementary suite.

<details>
<summary>Build workload caches from extracted traces (first run only)</summary>

This invokes the existing preprocessing implementation without running scheduling experiments. Skip it when compatible caches are available.

```bash
python -B - <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts/main_180/lib").resolve()))
from project_adapter import load_runner

load_runner()._prepare_workload_profiles(
    workload_profile_path=Path(os.environ["ALIBABA_ROOT"]).resolve(),
    server_profile_path=None,
    network_profile_path=None,
    capacity_quantile=0.96,
    max_intervals=None,
    workload_cache_dir=Path(os.environ["WORKLOAD_CACHE_DIR"]).resolve(),
    refresh_workload_cache=False,
    workload_cache_workers=1,
    verbose=True,
)
PY
```

</details>

**Carbon intensity.** Prepare the main 2026–2030 CP/NDC/NZ scenarios following manuscript Section 3.4, Eqs. (8)–(12), using 2017–2025 annual direct intensities and the normalized 2025 hourly profile. Each target year contains 8,760 UTC hours, excluding 29 February. The main dataset generator is not included; its construction is specified in the manuscript. Historical-profile sensitivity analyses additionally use 2023 and 2024 hourly profiles.

<details>
<summary>Carbon input layout and historical-profile preprocessing</summary>

```text
carbon_dataset/
├── EM-download/<country>/*-<2023|2024>-hourly.csv
├── EM-CPNDCNZ/
│   ├── Factors-new.py
│   └── <country>/*-<CP|NDC|NZ>-<year>-hourly.csv
├── EM-CPNDCNZ-2023/    # generated
└── EM-CPNDCNZ-2024/    # generated
```

Each scenario directory contains 360 CSVs (24 countries × three pathways × 2026–2030). Use country identifiers from `dataset/Factors.py`, with `Great Britain` as the UK directory. Preserve Electricity Maps datetime and direct-intensity columns; the historical-profile generator also requires life-cycle intensity. Values in g CO2-eq/kWh equal those in kg CO2-eq/MWh.

Supply the external `Factors-new.py` with literal dictionaries `CF_CP_electricity_map`, `CF_NDC_electricity_map`, and `CF_NZ_electricity_map`, mapping country identifiers to annual values indexed by `year - 2017`, including the 2026–2030 targets. This file is not bundled and differs from `dataset/Factors.py`.

```bash
python scripts/preprocessing/generate_carbon_reference_years.py \
  --dataset-dir "$CARBON_DATASET_DIR" --base-years 2023 2024
```

This generates the two historical-reference datasets using unchanged annual targets. Skip it if these datasets already exist; existing output directories are not overwritten.

</details>

## Running the experiments

**Primary experiments (180 configurations):**

```bash
bash scripts/run_experiments.sh main
```

**All supplementary experiments:**

```bash
bash scripts/run_experiments.sh supplementary
```

Supplementary groups run sequentially, with parallel processing within supported groups. Outputs default to `results/`. Add `--preview` to display commands without running experiments or validating inputs.
