# global-ai-carbon-scheduling# Global AI Carbon-Aware Scheduling

Research code for hourly carbon-aware scheduling of AI workloads across 24 countries. The model compares local immediate execution (LI), temporal migration (TM), spatial migration (SM), and joint spatiotemporal migration (JSM), accounting for facility electricity consumption, network transmission, and cross-border governance constraints.

## Code structure

| Directory or file | Purpose |
| --- | --- |
| `core/` | Workload representation, facility power modeling, scheduling optimization, and emissions accounting. |
| `dataset/` | Computing-capacity parameters, facility parameters, and cross-border migration-permission matrices. |
| `scripts/main_180/` | The 180 primary configurations spanning 2026–2030, four demand pathways, three grid pathways, and three governance scenarios. |
| `scripts/supplement_00_original/` | Sensitivity analyses of workload flexibility, model parameters, historical carbon-intensity profiles, and network conditions, together with national transmission-emissions accounting. |
| `scripts/supplement_01_country_load/` | Sensitivity to country-level workload allocation based on local daily activity patterns. |
| `scripts/supplement_02_transfer_eligibility/` | Cross-border migration eligibility limits and their allocation across workload types. |
| `scripts/supplement_03_execution_continuity/` | Comparison of hourly aggregated scheduling and single-country continuous execution. |
| `scripts/supplement_04_linearization_audit/` | Comparison of linearized emission estimates with accounting using the full power model. |
| `scripts/supplement_05_pue_sensitivity/` | Sensitivity to country-specific, uniform, and regional power usage effectiveness (PUE). |
| `scripts/preprocessing/` | Preparation of hourly carbon-intensity scenarios using historical reference profiles. |
| `scripts/requirements.yml` | Recorded Conda environment. |

The `_impl` directories contain the implementations used by supplementary experiments 01 and 02. The `original/` directory within experiment 03 contains its required frozen model dependencies.

## Running the experiments

Run the following commands from the repository root in the configured Python environment. Supply external workload inputs and hourly carbon-intensity data through `WORKLOAD_CACHE_DIR` (or `PROFILES_DIR` where supported), `ALIBABA_ROOT`, `HOURLY_CARBON_ROOT`, and `CARBON_DATASET_DIR`. Raw datasets and experimental outputs are not included.

**Primary experiments (180 configurations):**

```bash
bash scripts/run_experiments.sh main
```

**All supplementary experiments:**

```bash
bash scripts/run_experiments.sh supplementary
```

Supplementary experiment groups run sequentially, with parallel configuration processing within supported groups. Results are written to `results/` by default.
