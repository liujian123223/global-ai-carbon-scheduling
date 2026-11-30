"""Supplementary experiments: model hooks, immutable case plan, and shared queue.

Only this module implements new scientific variants. Copied solver modules retain
original algorithms and receive explicit, small hooks; the original folder is read-only.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
from copy import copy
import csv
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import sys
from time import perf_counter
import zipfile

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'lib'))
import _bootstrap
import run_batch as batch
import numpy as np
PROJECT = _bootstrap.PROJECT
DEFAULT_GPU_IDLE_POWER_FRACTION = .10
DEFAULT_GPU_POWER_SHARE = .50
opt = None  # Bound to the copied annual runner in each isolated worker process.

def _sensitivity_hardware_config(
    gpu_idle_power_fraction: float,
    gpu_power_share: float,
):
    """Build the 831 sensitivity hardware configuration from unchanged 828 defaults."""
    if not np.isfinite(gpu_idle_power_fraction) or not 0.0 <= gpu_idle_power_fraction <= 1.0:
        raise ValueError("gpu-idle-power-fraction must be finite and in [0, 1].")
    if not np.isfinite(gpu_power_share) or not 0.0 < gpu_power_share < 1.0:
        raise ValueError("gpu-power-share must be finite and in (0, 1).")

    base = opt.HardwarePowerConfig()
    if (
        gpu_idle_power_fraction == DEFAULT_GPU_IDLE_POWER_FRACTION
        and gpu_power_share == DEFAULT_GPU_POWER_SHARE
    ):
        return base

    non_gpu_scale = (1.0 - gpu_power_share) / (1.0 - base.gpu_power_share)
    config = replace(
        base,
        cpu_power_share=base.cpu_power_share * non_gpu_scale,
        gpu_power_share=gpu_power_share,
        memory_power_share=base.memory_power_share * non_gpu_scale,
        storage_power_share=base.storage_power_share * non_gpu_scale,
        it_fan_power_share=base.it_fan_power_share * non_gpu_scale,
        gpu_idle_power_w=base.gpu_full_power_w * gpu_idle_power_fraction,
    )
    config.validate()
    return config

def _apply_831_workload_sensitivity(
    hourly_global_type_load: np.ndarray,
    direct_offline_hourly_type_load: np.ndarray,
    training_gpu_load_scale: float,
    offline_inference_gpu_load_scale: float,
    flexible_gpu_share_scale: float,
):
    """Apply GPU workload sensitivities while preserving the requested model boundary."""
    if (
        training_gpu_load_scale == 1.0
        and offline_inference_gpu_load_scale == 1.0
        and flexible_gpu_share_scale == 1.0
    ):
        return hourly_global_type_load, direct_offline_hourly_type_load

    adjusted = hourly_global_type_load.copy()
    adjusted_offline = direct_offline_hourly_type_load.copy()
    training_id = opt.TASK_TYPES.index("training")
    inference_id = opt.TASK_TYPES.index("inference")
    gpu_id = opt.RESOURCES.index("gpu")

    inference_gpu = adjusted[inference_id, gpu_id]
    offline_gpu = adjusted_offline[inference_id, gpu_id]
    online_gpu = inference_gpu - offline_gpu
    minimum_online = float(online_gpu.min())
    if minimum_online < -opt.CAPACITY_TOLERANCE:
        raise ValueError(
            "Direct offline-inference GPU load exceeds combined inference GPU load: "
            f"minimum online remainder={minimum_online:.6g}."
        )
    online_gpu = np.maximum(online_gpu, 0.0)

    adjusted[training_id, gpu_id] *= training_gpu_load_scale
    adjusted_offline[inference_id, gpu_id] *= offline_inference_gpu_load_scale
    adjusted[inference_id, gpu_id] = (
        online_gpu + adjusted_offline[inference_id, gpu_id]
    )

    if flexible_gpu_share_scale != 1.0:
        training_gpu = adjusted[training_id, gpu_id]
        offline_gpu = adjusted_offline[inference_id, gpu_id]
        online_gpu = adjusted[inference_id, gpu_id] - offline_gpu
        other_ids = [
            task_id
            for task_id, task_type in enumerate(opt.TASK_TYPES)
            if task_type not in {"training", "inference"}
        ]
        other_gpu = adjusted[other_ids, gpu_id].sum(axis=0)
        flexible_gpu = training_gpu + offline_gpu
        non_flexible_gpu = online_gpu + other_gpu
        total_gpu = flexible_gpu + non_flexible_gpu
        total_gpu_sum = float(total_gpu.sum())
        if total_gpu_sum <= 0:
            raise ValueError("Cannot change flexible GPU share when total GPU load is zero.")
        reference_share = float(flexible_gpu.sum()) / total_gpu_sum
        target_share = reference_share * flexible_gpu_share_scale
        if not 0.0 < target_share < 1.0:
            raise ValueError(
                "flexible-gpu-share-scale produces an invalid target: "
                f"reference={reference_share:.6f}, scale={flexible_gpu_share_scale:.6f}, "
                f"target={target_share:.6f}."
            )

        def share_for_odds(odds: float) -> tuple[float, np.ndarray]:
            weighted_flexible = odds * flexible_gpu
            denominator = weighted_flexible + non_flexible_gpu
            share = np.divide(
                weighted_flexible,
                denominator,
                out=np.where(
                    (flexible_gpu > 0) & (non_flexible_gpu <= 0),
                    1.0,
                    0.0,
                ),
                where=denominator > 0,
            )
            new_flexible = total_gpu * share
            return float(new_flexible.sum()) / total_gpu_sum, new_flexible

        lower_share, _ = share_for_odds(0.0)
        upper_odds = 1.0
        upper_share, _ = share_for_odds(upper_odds)
        while upper_share < target_share and upper_odds < 1.0e12:
            upper_odds *= 2.0
            upper_share, _ = share_for_odds(upper_odds)
        if target_share < lower_share - 1.0e-12 or target_share > upper_share + 1.0e-12:
            raise ValueError(
                "Requested flexible GPU share is outside the support of the hourly trace: "
                f"target={target_share:.6f}, attainable=[{lower_share:.6f}, {upper_share:.6f}]."
            )

        lower_odds = 0.0
        new_flexible = flexible_gpu.copy()
        for _ in range(100):
            midpoint = 0.5 * (lower_odds + upper_odds)
            midpoint_share, candidate = share_for_odds(midpoint)
            new_flexible = candidate
            if midpoint_share < target_share:
                lower_odds = midpoint
            else:
                upper_odds = midpoint
        new_non_flexible = total_gpu - new_flexible
        flexible_ratio = np.divide(
            new_flexible,
            flexible_gpu,
            out=np.zeros_like(new_flexible),
            where=flexible_gpu > 0,
        )
        non_flexible_ratio = np.divide(
            new_non_flexible,
            non_flexible_gpu,
            out=np.zeros_like(new_non_flexible),
            where=non_flexible_gpu > 0,
        )

        adjusted[training_id, gpu_id] *= flexible_ratio
        adjusted_offline[inference_id, gpu_id] *= flexible_ratio
        adjusted[inference_id, gpu_id] = (
            online_gpu * non_flexible_ratio
            + adjusted_offline[inference_id, gpu_id]
        )
        for task_id in other_ids:
            adjusted[task_id, gpu_id] *= non_flexible_ratio

        adjusted_total_gpu = adjusted[:, gpu_id].sum(axis=0)
        if not np.allclose(adjusted_total_gpu, total_gpu, rtol=1.0e-11, atol=1.0e-8):
            raise RuntimeError("Flexible GPU share adjustment did not preserve hourly total GPU load.")

    return adjusted, adjusted_offline

def _scale_831_hourly_carbon_variability(
    hourly_factors: np.ndarray,
    variability_scale: float,
) -> np.ndarray:
    """Scale hourly deviations while preserving each country's annual mean."""
    if variability_scale == 1.0:
        return hourly_factors
    annual_means = hourly_factors.mean(axis=1, keepdims=True)
    scaled = annual_means + variability_scale * (hourly_factors - annual_means)
    scaled = np.maximum(scaled, 0.0)
    scaled_means = scaled.mean(axis=1, keepdims=True)
    positive = annual_means[:, 0] > 0
    if np.any(positive):
        scaled[positive] *= annual_means[positive] / scaled_means[positive]
    scaled[~positive] = 0.0
    return scaled

def _scale_831_spatial_carbon_contrast(
    hourly_factors: np.ndarray,
    country_weights: np.ndarray,
    contrast_scale: float,
) -> np.ndarray:
    """Scale between-country annual-mean contrast without changing the global mean."""
    if contrast_scale == 1.0:
        return hourly_factors
    factors = np.asarray(hourly_factors, dtype=np.float64)
    weights = np.asarray(country_weights, dtype=np.float64)
    if factors.ndim != 2 or weights.shape != (factors.shape[0],):
        raise ValueError("Hourly carbon factors and country weights have incompatible shapes.")
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("country_weights must be finite, non-negative, and have positive sum.")
    if not np.isfinite(contrast_scale) or contrast_scale < 0:
        raise ValueError("spatial-carbon-contrast-scale must be finite and non-negative.")

    weights = weights / weights.sum()
    annual_means = factors.mean(axis=1)
    if np.any(annual_means <= 0) or not np.isfinite(annual_means).all():
        raise ValueError("Spatial carbon contrast requires positive finite country annual means.")
    reference_log_mean = float(np.dot(weights, np.log(annual_means)))
    raw_means = np.exp(
        reference_log_mean
        + contrast_scale * (np.log(annual_means) - reference_log_mean)
    )
    original_global_mean = float(np.dot(weights, annual_means))
    adjusted_global_mean = float(np.dot(weights, raw_means))
    target_means = raw_means * original_global_mean / adjusted_global_mean
    scaled = factors * (target_means / annual_means)[:, None]
    if not np.isclose(
        float(np.dot(weights, scaled.mean(axis=1))),
        original_global_mean,
        rtol=1.0e-12,
        atol=1.0e-12,
    ):
        raise RuntimeError("Spatial carbon contrast adjustment did not preserve the global mean.")
    return scaled

def _effective_capacity_limit_831(
    baseline_total_load: np.ndarray,
    resource_capacities: np.ndarray,
    max_resource_utilization: float,
    usable_residual_capacity_fraction: float,
) -> np.ndarray:
    """Restrict only headroom above the local-immediate baseline."""
    physical_limit = resource_capacities[:, :, None] * max_resource_utilization
    if usable_residual_capacity_fraction == 1.0:
        # Exact 828 capacity constraint at the neutral setting.
        return physical_limit
    # Preserve feasibility of the unchanged local-immediate allocation and vary
    # only the capacity headroom available to migration.  This also retains the
    # 828 treatment of trace peaks that can marginally exceed nominal capacity.
    residual = np.maximum(physical_limit - baseline_total_load, 0.0)
    return baseline_total_load + usable_residual_capacity_fraction * residual


class ModelHooks:
    """Identity at default; the same perturbed inputs feed all four methods."""

    def __init__(self, spec):
        self.spec = spec

    def hardware(self):
        return _sensitivity_hardware_config(self.spec['gipr'], self.spec['gpbs'])

    def workload(self, total, offline):
        return _apply_831_workload_sensitivity(total, offline, self.spec['tglf'],
                                               self.spec['oiglf'], self.spec['flsf'])

    def carbon(self, factors, weights):
        factors = _scale_831_hourly_carbon_variability(factors, self.spec['hcivf'])
        return _scale_831_spatial_carbon_contrast(factors, weights, self.spec['ccidf'])

    def fixed_types(self, training, offline, fixed_training, fixed_offline):
        scope = self.spec['scope']
        if scope == 'training':
            fixed_offline = offline.copy()
        elif scope == 'offline':
            fixed_training = training.copy()
        return fixed_training, fixed_offline

    def capacity(self, baseline, capacities, utilization):
        return _effective_capacity_limit_831(baseline, capacities, utilization, self.spec['rcr'])


DEFAULTS = dict(reference=2025, alpha=.1, rate=.11, objective='joint', window=24,
                training_delay=24, offline_delay=6, scope='both', network='finite', phase=0,
                gipr=.10, gpbs=.50, tglf=1., oiglf=1., flsf=1., hcivf=1., ccidf=1., rcr=1.)
PACKS = {'M1': 1, 'S1': 1, 'S2': 1, 'S8': 1, 'S3': 2, 'S5': 2, 'S6': 2,
         'S10': 2, 'S7': 3, 'S9': 3, 'S4': 4}
PARAMETERS = {'gipr': (.05, .15), 'gpbs': (.40, .60), 'tglf': (.8, 1.2),
              'oiglf': (.8, 1.2), 'flsf': (.8, 1.2), 'hcivf': (.5, 1.5),
              'ccidf': (.5, 1.5), 'rcr': (.5, .75)}
def case_plan():
    grid = batch.build_cases('full')
    end = [c for c in grid if c['year'] == 2030]
    five = [c for c in grid if c['scenario'] == 'Base' and c['policy'] == 'CP'
            and c['governance'] == 'global_transfer_with_safeguards']
    tech = [c for c in grid if c['scenario'] == 'Base' and c['policy'] == 'CP']
    specs = []

    def add(experiment, variant, cases, **changes):
        for case in cases:
            spec = dict(DEFAULTS, **case)
            spec.update(changes, experiment=experiment, pack=PACKS[experiment], variant=variant)
            spec['job_id'] = f'{experiment}/{variant}/{case["run_id"]}'
            specs.append(spec)

    add('M1', 'posthoc', end, objective='posthoc')
    for ref in (2023, 2024):
        add('S1', f'reference_{ref}', end, reference=ref)
    for alpha in (.05, .2):
        add('S2', f'alpha_{alpha:g}', end, alpha=alpha)
    for scope in ('training', 'offline'):
        add('S3', scope, five, scope=scope)
    for window in (12, 48, 96):
        add('S4', f'window_{window}', five, window=window)
    for delay in (0, 12, 48):
        add('S5', f'training_delay_{delay}', five, training_delay=delay)
    for delay in (0, 2, 12):
        add('S6', f'offline_delay_{delay}', five, offline_delay=delay)
    for parameter, levels in PARAMETERS.items():
        for level in levels:
            add('S7', f'{parameter}_{level:g}', [c for c in five if c['year'] == 2030], **{parameter: level})
    add('S8', 'decline_0', tech, rate=0.)
    add('S9', 'ideal_network', end, network='no_network')
    for phase in (6, 12, 18):
        add('S10', f'phase_{phase}', five, phase=phase)
    for spec in specs:
        spec['reuse'] = None
    assert len(specs) == len({s['job_id'] for s in specs}) == 317
    assert Counter(s['pack'] for s in specs) == {1: 195, 2: 55, 3: 52, 4: 15}
    return specs




def interleave(specs):
    """Mix packs, variants and governance; ordering never creates a batch barrier."""
    pools = defaultdict(deque)
    for s in specs:
        pools[(s['experiment'], s['variant'], s['governance'])].append(s)
    groups = {g: deque(sorted(k for k in pools if k[2] == g)) for g in batch.GOVERNANCE}
    result = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                key = group.popleft()
                result.append(pools[key].popleft())
                if pools[key]:
                    group.append(key)
    return result




def check_summaries(directory):
    files = list(directory.glob('Training_Migration_Annual_Summary_*.csv'))
    if len(files) != 1:
        raise RuntimeError(f'Missing or ambiguous annual summary: {directory}')
    with files[0].open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if len(rows) != 4 or {r['method'] for r in rows} != {batch.METHODS[k] for k in ('JSM', 'SM', 'TM', 'LI')}:
        raise RuntimeError('Expected four independent method results')
    for row in rows:
        if float(row['solver_status']) != 0:
            raise RuntimeError('A method failed; result is not complete')
        for key in ('optimized_carbon_tco2', 'transmission_carbon_tco2',
                    'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2'):
            if not math.isfinite(float(row[key])):
                raise RuntimeError(f'Invalid final accounting: {key}')
        if not math.isclose(float(row['optimized_total_carbon_tco2']),
                            float(row['optimized_carbon_tco2']) + float(row['transmission_carbon_tco2']),
                            rel_tol=1e-10, abs_tol=1e-8):
            raise RuntimeError('DC + WAN accounting mismatch')
    return fields, rows


def worker(job_file):
    global opt
    job = json.loads(Path(job_file).read_text(encoding='utf-8'))
    spec, output = job['spec'], Path(job['output'])
    child = output / 'all_methods'
    child.mkdir(parents=True, exist_ok=True)
    from project_adapter import load_runner
    import run_network_experiments as network
    runner = load_runner()
    opt = runner.opt
    runner.SUPPLEMENT_HOOKS = ModelHooks(spec)
    runner.TimezoneContext.phase_hours = spec['phase']
    args = list(job['annual_argv'])
    pos = args.index('--transmission-delay')
    del args[pos:pos + 2]
    args[args.index('--output-dir') + 1] = str(child)
    args += ['--network-mode', spec['network']]
    sys.argv = [network.__file__, *args]
    batch.write_json(child / 'supplement_protocol.json', dict(spec=spec,
        input_scope='hourly_aggregated_divisible_work', disabled_task_types='fixed_local_execution',
        reference_year_changes_hourly_shape_only=True, global_phase_positive='load occurs later in UTC',
        original_model_directory_untouched=True))
    started, succeeded = perf_counter(), False
    try:
        network.main()
        fields, rows = check_summaries(child)
        fields += ['schedulable_scope', 'scope_eligible_gpu_hours', 'migrated_share_of_scope_pct']
        for row in rows:
            training = float(row['baseline_training_gpu_hours'])
            offline = float(row['baseline_offline_inference_gpu_hours'])
            eligible = training if spec['scope'] == 'training' else offline if spec['scope'] == 'offline' else training + offline
            moved_training = float(row['migrated_training_gpu_hours'])
            moved_offline = float(row['migrated_offline_inference_gpu_hours'])
            if ((spec['scope'] == 'training' and abs(moved_offline) > 1e-8)
                    or (spec['scope'] == 'offline' and abs(moved_training) > 1e-8)):
                raise RuntimeError('A fixed-local task type was migrated')
            row.update(schedulable_scope=spec['scope'], scope_eligible_gpu_hours=eligible,
                       migrated_share_of_scope_pct=100*(moved_training+moved_offline)/eligible if eligible else 0.)
        with (output / 'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        succeeded = True
    finally:
        with (output / 'Phase_Timing.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['phase','wall_seconds','success','scope'])
            writer.writeheader()
            writer.writerow(dict(phase='all_methods',wall_seconds=perf_counter()-started,
                success=succeeded,scope='input loading + shared preprocessing + four methods + validation + reports'))


def child_args(options, spec):
    directory = options.carbon_dataset_dir / ('EM-CPNDCNZ' if spec['reference'] == 2025
                                               else f'EM-CPNDCNZ-{spec["reference"]}')
    argv = ['--suite', 'smoke' if options.smoke_hours else 'full', '--out', str(options.out),
            '--cpus', str(options.workers), '--carbon-reference-year', str(spec['reference']),
            '--carbon-dir', str(directory), '--input-factor', str(spec['alpha']),
            '--network-energy-decline-rate', str(spec['rate']),
            '--transmission-carbon-mode', spec['objective'],
            '--max-intervals', str(options.smoke_hours or 8760), '--resume',
            '--memory-budget-gb', str(options.memory_budget_gb),
            '--memory-reserve-gib', str(options.memory_reserve_gib)]
    for key in ('profiles', 'workload_cache_dir', 'workload_path'):
        value = getattr(options, key)
        if value is not None:
            argv += ['--' + key.replace('_', '-'), str(value)]
    # Do not add a default field to historical specs or change their argv.
    if 'workload_timezone' in spec:
        argv += ['--workload-timezone', spec['workload_timezone']]
    result = batch.parse_args(argv)
    result.commit_hours = min(spec['window'], result.max_intervals)
    result.max_global_jobs = None
    return result


def make_job(options, spec, profile_arguments):
    args = child_args(options, spec)
    args.profile_hours = getattr(options, 'profile_hours', 4440)
    case = {k: spec[k] for k in ('run_id', 'year', 'scenario', 'policy', 'governance')}
    job = batch.build_jobs(args, [case], profile_arguments)[0]
    out = options.out / 'cases' / spec['job_id']
    annual = job['argv'][5:]
    for key, value in (('--delay-hours', spec['training_delay']),
                       ('--offline-inference-delay-hours', spec['offline_delay']),
                       ('--output-dir', out)):
        annual[annual.index(key) + 1] = str(value)
    job_file = options.out / 'job_specs' / (spec['job_id'].replace('/', '__') + '.json')
    job.update(job_id=spec['job_id'], output=str(out), spec=spec, annual_argv=annual,
               window=args.commit_hours, training_delay=spec['training_delay'], offline_delay=spec['offline_delay'])
    job['argv'] = [sys.executable, '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                   'worker', '--job-file', str(job_file)]
    job_file.parent.mkdir(parents=True, exist_ok=True)
    batch.write_json(job_file, job)
    return args, case, job


def validate_hourly_inputs(args, case):
    """Load with the same production reader before admitting any annual jobs."""
    from project_adapter import load_runner
    engine = load_runner().opt
    batch.validate_carbon_reference(args)
    # Match the annual runner's reference-directory binding: the shared core
    # resolves both annual tables and hourly files by EM_CPNDCNZ_DIR.name.
    # Preflight checks several references in one process, so restore on error too.
    previous_directory = engine.EM_CPNDCNZ_DIR
    try:
        engine.EM_CPNDCNZ_DIR = args.carbon_dir
        timestamps, factors, used = engine._hourly_emission_factors(
            countries=list(engine.DEFAULT_COUNTRIES), renewable_energy_policy=case['policy'],
            year=case['year'], year_idx=case['year'] - engine.DATA_YEAR_START,
            hourly_carbon_factors_dir=args.carbon_dir, hourly_carbon_scope='direct',
            hourly_carbon_fallback_to_annual=False)
    finally:
        engine.EM_CPNDCNZ_DIR = previous_directory
    if (len(timestamps) != 8760 or not timestamps.is_unique or not timestamps.is_monotonic_increasing
            or not np.all(used) or factors.shape != (24, 8760) or not np.isfinite(factors).all()
            or np.any(factors < 0)):
        raise ValueError(f'Invalid hourly reference input: {args.carbon_dir}, {case["year"]}, {case["policy"]}')


def collect_results(options, specs, successful=()):
    records = []
    for spec in specs:
        base = {k: v for k, v in spec.items() if k != 'reuse'}
        path = options.out / 'cases' / spec['job_id'] / 'Training_Migration_Annual_Summary_hourly.csv'
        if spec['job_id'] in successful and path.is_file() and (path.parent / 'completed.json').is_file():
            with path.open(encoding='utf-8-sig', newline='') as f:
                records.extend(dict(base, result_source=str(path), **r) for r in csv.DictReader(f))
    if records:
        fields = list(dict.fromkeys(k for r in records for k in r))
        with (options.queue_out / 'combined_results.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def main():
    invocation_started, invocation_time = perf_counter(), datetime.now().isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', choices=['all', '1', '2', '3', '4'], default='all')
    parser.add_argument('--experiments', nargs='+', choices=list(PACKS))
    parser.add_argument('--case-ids', nargs='+')
    parser.add_argument('--workers', '--cpus', type=int, default=20)
    parser.add_argument('--out', type=Path, default=PROJECT / 'results/JS_network_carbon_timezone_supplement/foundation')
    parser.add_argument('--carbon-dataset-dir', type=Path, default=PROJECT / 'data/external')
    caches = parser.add_mutually_exclusive_group()
    caches.add_argument('--profiles', type=Path)
    caches.add_argument('--workload-cache-dir', type=Path)
    parser.add_argument('--workload-path')
    parser.add_argument('--memory-budget-gb', type=float, default=200.)
    parser.add_argument('--memory-reserve-gib', type=float, default=48.)
    parser.add_argument('--dry-run', action='store_true', help='Write the case plan only; no datasets or solver needed')
    parser.add_argument('--prepare-only', action='store_true', help='Validate inputs and commands; no solver')
    parser.add_argument('--smoke-hours', type=int, help='Explicit short diagnostic run, separate from annual outputs')
    options = parser.parse_args()
    if not 1 <= options.workers <= 20:
        parser.error('Use 1..20 concurrent configuration processes')
    if options.smoke_hours is not None and not 1 <= options.smoke_hours <= 168:
        parser.error('Smoke hours must be between 1 and 168')
    options.out = options.out.expanduser().resolve()
    protected = (PROJECT / 'results/JS_network_carbon_timezone').resolve()
    if options.out == protected or options.out.is_relative_to(protected) or any(
            part.startswith('main180_') for part in options.out.parts):
        parser.error('Supplement outputs must be outside the existing main-study result directory')
    options.carbon_dataset_dir = options.carbon_dataset_dir.expanduser().resolve()
    if options.smoke_hours:
        options.out = options.out / f'debug_{options.smoke_hours}h'
    specs = [s for s in case_plan() if (options.pack == 'all' or s['pack'] == int(options.pack))
             and (not options.experiments or s['experiment'] in options.experiments)
             and (not options.case_ids or s['run_id'] in options.case_ids)]
    if not specs:
        parser.error('No cases match the selected filters')
    if options.case_ids and set(options.case_ids) - {s['run_id'] for s in specs}:
        parser.error('Some requested case IDs are absent from this experiment pack')
    selected = interleave([s for s in specs if options.smoke_hours or not s['reuse']])
    options.queue_out = options.out / 'queues' / ('pack_' + options.pack +
        ('_' + '_'.join(options.experiments) if options.experiments else '') +
        ('_' + batch.signature(options.case_ids)[:10] if options.case_ids else ''))
    options.queue_out.mkdir(parents=True, exist_ok=True)
    # A common root lock also prevents simultaneous pack/all runs targeting the same jobs.
    with batch.output_lock(options.out):
        batch.write_json(options.queue_out / 'plan.json', dict(total_selected=len(specs),
            new_runs=len(selected), reused=len(specs) - len(selected), workers=options.workers,
            annual=options.smoke_hours is None, no_batch_barriers=True, separate_gt_limit=False,
            counts=dict(Counter(s['experiment'] for s in selected)), cases=specs))
        with (options.queue_out / 'run_plan.tsv').open('w', encoding='utf-8', newline='') as f:
            fields = list(dict.fromkeys(k for s in specs for k in s if k != 'reuse')) + ['action']
            writer = csv.DictWriter(f, delimiter='\t', fieldnames=fields)
            writer.writeheader()
            for s in [*selected, *(s for s in specs if s not in selected)]:
                writer.writerow(dict({k: v for k, v in s.items() if k != 'reuse'},
                    action='run' if s in selected else 'reuse_archive'))
        batch.log(f'Pack {options.pack}: {len(selected)} new configurations, {len(specs)-len(selected)} archive reuses, workers <= {options.workers}')
        if options.dry_run:
            return 0
        records = []
        jobs, fingerprints = [], {}
        cache = {}
        real_hash = batch.sha256
        def memo_hash(path):
            path = Path(path)
            st = path.stat()
            key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
            if key not in cache:
                cache[key] = real_hash(path)
            return cache[key]
        batch.sha256 = memo_hash
        seed = child_args(options, selected[0] if selected else specs[0])
        profile_args, workload_files = batch.profile_inputs(seed)
        options.profile_hours = seed.profile_hours
        from annual_resources import write_memory_plan
        checked_inputs = set()
        for spec in selected:
            args, case, job = make_job(options, spec, profile_args)
            input_key = (spec['reference'], spec['year'], spec['policy'])
            if input_key not in checked_inputs:
                validate_hourly_inputs(args, case)
                checked_inputs.add(input_key)
            # A per-job fingerprint is stable across separate packs and the all-pack launcher.
            inputs = batch.input_fingerprint(args, [case], workload_files)
            inputs['spec'] = spec
            fingerprints[job['job_id']] = inputs
            jobs.append(job)
        batch.sha256 = real_hash
        queue = copy(seed)
        queue.out = options.queue_out
        queue.cpus, queue.max_global_jobs = options.workers, None
        memory = write_memory_plan(queue, jobs)
        batch.write_json(queue.out / 'input_manifest.json', fingerprints)
        with (queue.out / 'commands.sh').open('w', encoding='utf-8', newline='\n') as f:
            f.write('#!/usr/bin/env bash\nset -Eeuo pipefail\n')
            f.write('export ' + ' '.join(f'{k}={v}' for k,v in batch.THREAD_ENV.items()) + '\n')
            for job in jobs:
                f.write(shlex.join(job['argv']) + '\n')
        if options.prepare_only:
            return 0
        processes = batch.Processes()
        def run_group(args, group, unused_fingerprint, processes):
            job = group['jobs'][0]
            try:
                status = batch.run_job(args, job, fingerprints[job['job_id']], processes)
                return {job['job_id']: dict(status=status)}
            except Exception as exc:
                batch.log(f'FAIL {job["job_id"]}: {exc}')
                return {job['job_id']: dict(status='failed', detail=str(exc))}
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        from resource_queue import run_queue
        groups = [dict(group_id=j['job_id'], jobs=[j]) for j in jobs]
        outcomes = run_queue(queue, groups, None, processes, memory, run_group, batch.log, batch.write_json)
        collect_results(options, specs, {k for k,v in outcomes.items() if v['status'] in ('completed', 'skipped')})
        failed = {k:v for k,v in outcomes.items() if v['status'] not in ('completed', 'skipped')}
        batch.write_json(queue.out / 'failed_cases.json', failed)
        batch.write_json(queue.out / 'run_summary.json', dict(started_at=invocation_time,
            finished_at=datetime.now().isoformat(), wall_seconds=perf_counter()-invocation_started,
            workers_limit=options.workers, cpu_count_reported=os.cpu_count(),
            statuses=dict(Counter(v['status'] for v in outcomes.values())),
            reused=len(records), new_requested=len(selected), annual=options.smoke_hours is None))
        batch.log(f'Finished: {len(outcomes)-len(failed)} successful/skipped, {len(failed)} failed/not started')
        return 1 if failed else 0


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1 and sys.argv[1] == 'worker':
            p = argparse.ArgumentParser()
            p.add_argument('worker')
            p.add_argument('--job-file', required=True)
            worker(p.parse_args().job_file)
        else:
            sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; resume the same output directory to continue.', file=sys.stderr)
        sys.exit(130)
