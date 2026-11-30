"""Annual timezone/network experiments with sequential 24-hour windows."""
import _bootstrap
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from itertools import product
from method_registry import METHODS

PROJECT = _bootstrap.PROJECT
NETWORK = _bootstrap.NETWORK_DIR
RUNNER = NETWORK / 'lib/run_state.py'
WORKLOAD_PATH = str(PROJECT / 'data/external/alibaba')
SCENARIOS = {'Base': 'base', 'Lift-Off': 'lift_off', 'High Efficiency': 'high_efficiency', 'Headwinds': 'headwinds'}
GOVERNANCE = {'global_transfer_with_safeguards': 'global', 'eea_adequacy_trusted_zone': 'trusted',
              'eea_only_regional_residency': 'eea_only'}
# All nine occur in reference_2025/jsm_check_plan.tsv. Select configurations, not favourable results.
QUICK_IDS = tuple(f'{prefix}_{zone}' for prefix in
    ('2026_base_cp', '2029_lift_off_ndc', '2030_high_efficiency_nz') for zone in GOVERNANCE.values())
REFERENCE = None  # Unshifted historical results are not a timezone baseline.
THREAD_ENV = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS')}


def log(message):
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}', flush=True)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def build_cases(suite, requested=None):
    cases = []
    for year, scenario, policy, governance in product(range(2026, 2031), SCENARIOS, ('CP', 'NDC', 'NZ'), GOVERNANCE):
        run_id = f'{year}_{SCENARIOS[scenario]}_{policy.lower()}_{GOVERNANCE[governance]}'
        cases.append(dict(run_id=run_id, year=year, scenario=scenario, policy=policy, governance=governance))
    ids = requested or (QUICK_IDS if suite == 'quick' else None)
    if ids:
        lookup = {case['run_id']: case for case in cases}
        if len(set(ids)) != len(ids) or any(key not in lookup for key in ids):
            raise ValueError('--case-ids contains duplicates or an unknown configuration')
        return [lookup[key] for key in ids]
    return cases


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['full', 'smoke', 'daynight2030'], default='full')
    parser.add_argument('--year', type=int, choices=range(2026, 2031), default=2030)
    parser.add_argument('--scenario', choices=list(SCENARIOS), default='Base')
    parser.add_argument('--policy', choices=['CP', 'NDC', 'NZ'], default='CP')
    parser.add_argument('--governance', choices=list(GOVERNANCE), default='global_transfer_with_safeguards')
    parser.add_argument('--cpus', '--workers', type=positive, default=4,
                        help='Maximum simultaneous experiment combinations; one numerical thread each (default: 4)')
    parser.add_argument('--max-global-jobs', type=positive, default=2,
                        help='Maximum simultaneous GT combinations within the worker limit (default: 2)')
    parser.add_argument('--memory-reserve-gib', type=float, default=48.,
                        help='Keep this much available memory when admitting new jobs (default: 48 GiB)')
    parser.add_argument('--transmission-delay', choices=['on'], default='on')
    parser.add_argument('--methods', nargs='+', choices=['JSM', 'SM', 'TM', 'LI'])
    parser.add_argument('--case-ids', nargs='+', help='Optional explicit IDs from the selected suite, e.g. failed cases to rerun')
    parser.add_argument('--out', '--output-dir', type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--profiles', type=Path, help='Complete 185-day compact cache, if used instead of old PKLs')
    inputs.add_argument('--workload-cache-dir', type=Path)
    parser.add_argument('--workload-path', default=os.environ.get('WORKLOAD_PATH', WORKLOAD_PATH))
    parser.add_argument('--carbon-reference-year', type=int, choices=[2025], default=2025,
                        help='Historical hourly shape; simulation years and annual targets stay unchanged')
    parser.add_argument('--carbon-dir', type=Path, default=os.environ.get('HOURLY_CARBON_DIR') or
                        os.environ.get('CP_HOURLY_CARBON_DIR'),
                        help='Defaults to data/external/EM-CPNDCNZ[-REFERENCE_YEAR]')
    parser.add_argument('--network-config', type=Path, default=NETWORK / 'config/network_config.json')
    parser.add_argument('--transmission-carbon-config', type=Path, default=NETWORK / 'config/transmission_carbon.json')
    parser.add_argument('--transmission-carbon-mode', choices=['joint'], default='joint')
    parser.add_argument('--transmission-energy-scale', type=float, choices=[1.], default=1.)
    parser.add_argument('--network-energy-decline-rate', type=float, choices=[.11], default=.11,
                        help='Annual decrease of WAN kWh/GB; 0 for fixed-technology control (default: .11)')
    parser.add_argument('--network-technology-base-year', type=int, choices=[2021], default=2021)
    parser.add_argument('--transmission-distance-model', choices=['linear'], default='linear')
    parser.add_argument('--transmission-ci-model', choices=['hourly'], default='hourly')
    parser.add_argument('--network-step-minutes', type=int, choices=[60], default=60,
                        help='LTD-TD-2 uses only the hourly grid')
    parser.add_argument('--exclude-rtt', action='store_true', help='Optional RTT ablation; default includes the 24-country RTT matrix')
    parser.add_argument('--input-factor', type=float, choices=[.1], default=.1)
    parser.add_argument('--bandwidth-factor', type=float, choices=[1.], default=1.)
    parser.add_argument('--sensitivity', choices=['custom'], default='custom',
                        help='Main alpha=.1; input sensitivity .01/.05/.2; beta=1')
    parser.add_argument('--max-intervals', type=positive,
                        help='8760 for annual comparison; smaller values are explicitly short debugging runs')
    parser.add_argument('--commit-hours', type=positive,
                        help='Source-window length and advance; default 24, deadlines remain 24/6 hours')
    parser.add_argument('--variable-limit', type=positive, default=200000000)
    parser.add_argument('--lp-method', choices=['highs'], default='highs')
    parser.add_argument('--resume', action='store_true', help='Skip completed jobs with matching inputs and code')
    parser.add_argument('--dry-run', action='store_true', help='Write commands only; do not load data or solve')
    parser.add_argument('--prepare-only', action='store_true', help='Validate inputs and prepare job plans; do not solve')
    parser.add_argument('--memory-budget-gb', type=float, default=200.,
                        help='Planning allowance for active experiments, not a hard limit (default: 200 decimal GB)')
    parser.add_argument('--workload-timezone', choices=['capital-standard'], default='capital-standard',
                        help='Capital standard offsets; carbon timestamps remain UTC')
    parser.add_argument('--timezone-config', type=Path, default=NETWORK / 'config/capital_timezones.json')
    args = parser.parse_args(argv)
    if args.exclude_rtt:
        parser.error('The primary study includes RTT. Sensitivity analyses belong to the supplementary entry.')
    expected_carbon_name = ('EM-CPNDCNZ' if args.carbon_reference_year == 2025
                            else f'EM-CPNDCNZ-{args.carbon_reference_year}')
    args.carbon_dir = args.carbon_dir or PROJECT / 'data/external' / expected_carbon_name
    if args.carbon_dir.expanduser().resolve().name != expected_carbon_name:
        parser.error(f'Reference year {args.carbon_reference_year} requires directory {expected_carbon_name}; '
                     'check --carbon-dir and HOURLY_CARBON_DIR/CP_HOURLY_CARBON_DIR')
    custom_factors = args.input_factor is not None or args.bandwidth_factor is not None
    args.sensitivity = args.sensitivity or ('custom' if custom_factors else 'three' if args.suite == 'quick' else 'reference')
    if custom_factors and args.sensitivity != 'custom':
        parser.error('Explicit factors require --sensitivity custom; three/reference have fixed factors')
    args.input_factor = 1. if args.input_factor is None else args.input_factor
    args.bandwidth_factor = 1. if args.bandwidth_factor is None else args.bandwidth_factor
    args.max_intervals = args.max_intervals or {'smoke': 4, 'week': 168}.get(args.suite, 8760)
    args.commit_hours = args.commit_hours or min(24, args.max_intervals)
    if args.commit_hours != min(24, args.max_intervals):
        parser.error('This study fixes 24h source windows; short smoke runs use their full length')
    if not math.isfinite(args.transmission_energy_scale) or args.transmission_energy_scale < 0:
        parser.error('--transmission-energy-scale must be finite and nonnegative')
    if not math.isfinite(args.network_energy_decline_rate) or not 0 <= args.network_energy_decline_rate < 1:
        parser.error('--network-energy-decline-rate must be in [0, 1)')
    if args.network_technology_base_year != 2021:
        parser.error('The cited network energy baseline is for 2021')
    if args.commit_hours > args.max_intervals:
        parser.error('--commit-hours must not exceed --max-intervals')
    if args.suite in ('quick', 'full', 'daynight2030') and args.max_intervals != 8760:
        parser.error('Formal experiments must use all 8760 hours; use --suite smoke for validation')
    if args.exclude_rtt or args.input_factor not in (.01, .05, .1, .2) or args.bandwidth_factor != 1.:
        parser.error('Use alpha in {.01,.05,.1,.2}, beta=1, with RTT enabled')
    if args.cpus > 20:
        parser.error('At most twenty simultaneous experiment processes')
    if args.memory_budget_gb is not None and (not math.isfinite(args.memory_budget_gb) or args.memory_budget_gb <= 0):
        parser.error('--memory-budget-gb must be finite and positive')
    if not math.isfinite(args.memory_reserve_gib) or args.memory_reserve_gib < 0:
        parser.error('--memory-reserve-gib must be finite and nonnegative')
    args.profile_hours = 168 if args.suite == 'smoke' else 4440
    if args.suite == 'smoke' and not args.profiles and not args.workload_cache_dir:
        args.profiles = PROJECT / 'data/external/workload_profiles'
    if args.suite == 'smoke' and args.max_intervals > 168:
        parser.error('Subset smoke runs are limited to 168 hours')
    if args.suite in ('annual', 'week', 'smoke') and args.case_ids:
        parser.error('--case-ids applies to quick/full; use --year/--scenario/--policy/--governance for a single case')
    args.methods = args.methods or ['JSM', 'SM', 'TM', 'LI']
    if set(args.methods) != {'JSM', 'SM', 'TM', 'LI'}:
        parser.error('Exactly JSM SM TM LI are required')
    if len(set(args.methods)) != len(args.methods):
        parser.error('Duplicate methods')
    if args.max_intervals > 8760:
        parser.error('--max-intervals must be <=8760')
    if any(not math.isfinite(x) or x < 0 for x in (args.input_factor, args.bandwidth_factor)):
        parser.error('Network factors must be finite and nonnegative')
    args.out = args.out or PROJECT / 'results/JS_network_carbon_timezone' / (
        args.suite + f'_window{args.commit_hours}_{args.transmission_carbon_mode}_e{args.transmission_energy_scale:g}'
        + f'_{args.transmission_distance_model}_{args.transmission_ci_model}_alpha{args.input_factor:g}'
        + f'_decline{args.network_energy_decline_rate:g}_base{args.network_technology_base_year}_v2'
        + (f'_reference{args.carbon_reference_year}' if args.carbon_reference_year != 2025 else ''))
    for key in ('out', 'carbon_dir', 'network_config', 'timezone_config', 'profiles', 'workload_cache_dir', 'transmission_carbon_config'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    for old_name in ('network_delay', 'network_delay_timezone', 'JS_network_delay_timezone', 'timezone_comparison_20261109'):
        old_outputs = (PROJECT / 'results' / old_name).resolve()
        if args.out == old_outputs or old_outputs in args.out.parents:
            parser.error('Use a new output directory outside preserved result folders')
    return args


def profile_inputs(args):
    # No cache conversion/rebuild and no raw trace scan. Actual runs validate before starting workers.
    if args.profiles:
        files = [args.profiles / 'profile_metadata.json', args.profiles / 'workload_profiles.npz']
        if not args.dry_run:
            metadata = json.loads(files[0].read_text(encoding='utf-8'))
            args.profile_hours = metadata['hours']
            if args.suite != 'smoke' and (not metadata.get('full_paper_trace') or
                    (metadata['hours'], metadata['day_start'], metadata['day_end']) != (4440, 0, 184)):
                raise ValueError('Batch runs require the complete 185-day cache, including short debugging runs')
        arguments = ['--compact-profiles', str(args.profiles)]
        if args.suite == 'smoke':
            arguments.append('--allow-subset-profile')
        return arguments, files
    from existing_cache import default_cache_locations, select_existing_cache
    if args.dry_run:
        locations = default_cache_locations()
        location = args.workload_cache_dir or next((p for p in locations if p.is_dir()), locations[0])
        return ['--legacy-workload-cache', str(location)], []
    from project_adapter import load_runner
    profiles, metadata = select_existing_cache(load_runner(), args.workload_path, args.workload_cache_dir)
    args.profile_hours = metadata['hours']
    del profiles
    log('Reusing original paired caches; no raw Alibaba scan: ' + metadata['files'][0])
    return ['--legacy-workload-cache', metadata['files'][0]], list(map(Path, metadata['files']))


def build_jobs(args, cases, profile_arguments):
    jobs = []
    network_cases = [('reference', 1., 1.)]
    if args.sensitivity == 'three':
        network_cases = [('low', .1, 1.), ('reference', 1., 1.), ('high', 1., .1)]
    elif args.sensitivity == 'custom':
        network_cases = [('light', args.input_factor, args.bandwidth_factor)]
    variants = []
    if args.transmission_delay in ('off', 'compare'):
        variants.append(('off', 'off', 1., 1.))
    if args.transmission_delay in ('on', 'compare'):
        variants.extend(('on', name, alpha, beta) for name, alpha, beta in network_cases)
    for case in cases:
        for state, sensitivity, alpha, beta in variants:
            suffix = 'off' if state == 'off' else 'on/' + sensitivity
            output = args.out / 'cases' / case['run_id'] / suffix
            command = [sys.executable, '-X', 'utf8', '-u', str(RUNNER), *profile_arguments,
                '--workload-path', args.workload_path, '--transmission-delay', state,
                '--workload-timezone', args.workload_timezone, '--timezone-config', str(args.timezone_config),
                '--network-config', str(args.network_config), '--network-step-minutes', str(args.network_step_minutes),
                '--transmission-carbon-config', str(args.transmission_carbon_config),
                '--transmission-carbon-mode', args.transmission_carbon_mode,
                '--transmission-energy-scale', str(args.transmission_energy_scale),
                '--network-energy-decline-rate', str(args.network_energy_decline_rate),
                '--network-technology-base-year', str(args.network_technology_base_year),
                '--transmission-distance-model', args.transmission_distance_model,
                '--transmission-ci-model', args.transmission_ci_model,
                '--bandwidth-factor', str(beta), '--input-factor', str(alpha),
                '--network-variable-limit', str(args.variable_limit), '--network-lp-method', args.lp_method,
                '--network-solver-threads', '1',
                '--carbon-reference-year', str(args.carbon_reference_year), '--policy', case['policy'], '--scenarios', case['scenario'],
                '--years', '1', '--year-start', str(case['year']), '--constraint', 'global',
                '--delay-hours', '24', '--offline-inference-delay-hours', '6',
                '--solve-mode', 'windowed', '--commit-hours', str(args.commit_hours),
                '--baseline-scheduling-mode', 'matched_window', '--baseline-protocol', 'common_lp',
                '--solver', 'scipy', '--max-intervals', str(args.max_intervals), '--execution-policy', 'capacity',
                '--inference-origin-fraction', '.75', '--other-origin-fraction', '.50',
                '--capacity-quantile', '.96', '--max-resource-utilization', '1',
                '--hourly-carbon-dir', str(args.carbon_dir), '--hourly-carbon-scope', 'direct', '--strict-hourly-carbon',
                '--azure-transmission-policy', case['governance'], '--azure-transmission-dir', str(PROJECT / 'dataset/Azure'),
                '--methods', *(METHODS[key] for key in args.methods), '--ramping-trace-cycle-hours', str(args.profile_hours),
                '--output-dir', str(output)]
            if args.exclude_rtt:
                command.append('--exclude-rtt')
            # Original controls use the unmodified argument list and input path.
            if case.get('workload_allocation') == 'daynight':
                command += ['--workload-allocation', 'daynight']
            jobs.append(dict(**case, state=state, sensitivity=sensitivity, alpha=alpha, beta=beta,
                             carbon_reference_year=args.carbon_reference_year, carbon_dir=str(args.carbon_dir),
                             network_energy_decline_rate=args.network_energy_decline_rate,
                             network_technology_base_year=args.network_technology_base_year,
                             job_id=case['run_id'] + '/' + suffix,
                             methods=args.methods, output=str(output), argv=command))
    return jobs


def build_groups(jobs):
    # Independent combinations; each child advances its own windows sequentially.
    if jobs and all(job['state'] == 'on' for job in jobs):
        return [dict(group_id=job['job_id'], jobs=[job]) for job in jobs]
    grouped = {}
    for job in jobs:
        grouped.setdefault(job['run_id'], {})[job['sensitivity']] = job
    groups = []
    for run_id, variants in grouped.items():
        for name, keys in (('reference_pair', ('off', 'reference', 'custom')),
                           ('sensitivity_pair', ('low', 'high'))):
            selected = [variants[k] for k in keys if k in variants]
            if selected:
                groups.append(dict(group_id=run_id + '/' + name, jobs=selected))
    return groups


def run_group(args, group, fingerprint, processes):
    outcomes = {}
    for job in group['jobs']:
        if processes.stopped:
            break
        try:
            outcomes[job['job_id']] = dict(status=run_job(args, job, fingerprint, processes))
        except Exception as exc:
            outcomes[job['job_id']] = dict(status='failed', detail=str(exc))
            log(f'FAIL {job["job_id"]}: {exc}')
    return outcomes


def write_plan(args, cases, jobs):
    groups = build_groups(jobs)
    write_json(args.out / 'plan.json', dict(suite=args.suite, configurations=len(cases), jobs=len(jobs),
        method_runs=len(jobs) * len(args.methods), methods=args.methods, cpus=args.cpus,
        workload_allocation_cases={mode: sum(c.get('workload_allocation', 'original') == mode for c in cases)
                                   for mode in ('original', 'daynight')},
        concurrent_jobs=min(args.cpus, len(groups)), max_global_jobs=args.max_global_jobs,
        memory_reserve_gib=args.memory_reserve_gib, numerical_threads=1, hours=args.max_intervals,
        groups=[dict(group_id=g['group_id'], sequential_jobs=[j['job_id'] for j in g['jobs']]) for g in groups],
        commit_hours=args.commit_hours,
        transmission_objective_mode=args.transmission_carbon_mode,
        transmission_energy_scale=args.transmission_energy_scale,
        network_energy_decline_rate=args.network_energy_decline_rate,
        network_technology_base_year=args.network_technology_base_year,
        transmission_distance_model=args.transmission_distance_model,
        transmission_ci_model=args.transmission_ci_model,
        planning_mode='single_horizon' if args.commit_hours >= args.max_intervals else 'rolling_windows',
        planning_windows=math.ceil(args.max_intervals / args.commit_hours), execution_tail_hours=24,
        shared_preprocessing=True, carbon_reference_year=args.carbon_reference_year,
        carbon_dir=str(args.carbon_dir),
        grid_minutes=60, workload_timezone=args.workload_timezone, timezone_config=str(args.timezone_config),
        annual_workload_alignment_hours=8760, historical_unshifted_results_reused=False,
        on_kernel='common_hourly_fixed_bandwidth_LP', local_baseline_kernel='preserved_original_TM_LI',
        sensitivity=args.sensitivity, include_rtt=not args.exclude_rtt,
        short_debug_run=args.max_intervals != 8760, automatic_result_comparison=False,
        network_summaries='annual_transfer_moments_and_country_port_utilization_v1',
        off_jobs_run=any(job['state'] == 'off' for job in jobs),
        off_comparison_source='not_part_of_this_study',
        historical_reference=REFERENCE, cases=jobs))
    with (args.out / 'run_plan.tsv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['job_id', 'year', 'scenario', 'policy', 'governance', 'state', 'sensitivity', 'alpha', 'beta',
                  'workload_allocation', 'original_case_id',
                  'methods', 'hours', 'output', 'workload_timezone', 'carbon_reference_year', 'carbon_dir',
                  'network_energy_decline_rate', 'network_technology_base_year']
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for job in jobs:
            row = {key: job[key] for key in fields if key in job}
            row.update(methods=','.join(args.methods), hours=args.max_intervals,
                       workload_timezone=args.workload_timezone)
            writer.writerow(row)
    with (args.out / 'commands.sh').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write('#!/usr/bin/env bash\n# Recorded commands; use run_quick.sh/run_main.sh for bounded parallel execution.\n')
        stream.write('export ' + ' '.join(f'{key}={value}' for key, value in THREAD_ENV.items()) + '\n')
        for job in jobs:
            stream.write(shlex.join(job['argv']) + '\n')


@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / '.batch.lock'
    try:
        with lock.open('x', encoding='utf-8') as stream:
            stream.write(f'pid={os.getpid()}\n')
    except FileExistsError:
        raise RuntimeError(f'Another batch may be active: {lock}. Remove only this lock after confirming its process has stopped.') from None
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class Processes:
    def __init__(self):
        self.mutex = threading.Lock()
        self.active = set()
        self.outputs = {}
        self.stopped = False

    def run(self, command, log_path):
        with log_path.open('w', encoding='utf-8') as stream:
            with self.mutex:
                if self.stopped:
                    return 130
                process = subprocess.Popen(command, cwd=PROJECT, env=dict(os.environ, **THREAD_ENV),
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=(os.name != 'nt'))
                self.active.add(process)
                self.outputs[process] = log_path.parent
            try:
                return process.wait()
            finally:
                with self.mutex:
                    self.active.discard(process)
                    self.outputs.pop(process, None)

    def roots(self):
        with self.mutex:
            return {p.pid: str(path) for p, path in self.outputs.items()}

    def stop(self):
        with self.mutex:
            self.stopped = True
            active = list(self.active)
        for process in active:
            if process.poll() is None:
                if os.name == 'nt':
                    process.terminate()
                else:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        for process in active:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def run_job(args, job, fingerprint, processes):
    with output_lock(Path(job['output'])):
        return _run_job(args, job, fingerprint, processes)


def _run_job(args, job, fingerprint, processes):
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=True)
    identity = signature(dict(argv=job['argv'], inputs=fingerprint))
    record, complete = output / 'command.json', output / 'completed.json'
    if record.exists() and json.loads(record.read_text(encoding='utf-8'))['signature'] != identity:
        raise ValueError(f'Code/inputs/arguments changed for {job["job_id"]}; use a new --out directory')
    if not record.exists() and any(output.glob('*.csv')):
        raise ValueError(f'Untracked CSVs in {output}; use a new --out directory')
    if args.resume and complete.exists():
        saved = json.loads(complete.read_text(encoding='utf-8'))
        summary = output / saved['summary_file']
        if saved['signature'] == identity and summary.is_file() and sha256(summary) == saved['summary_sha256']:
            log('SKIP ' + job['job_id'])
            return 'skipped'
    complete.unlink(missing_ok=True)
    write_json(record, dict(signature=identity, argv=job['argv']))
    # A failed legacy method may leave an old summary; never accept it as a new success.
    for previous in output.glob('Training_Migration_Annual_Summary_*.csv'):
        previous.rename(previous.with_name(previous.name + f'.previous_{datetime.now():%Y%m%d_%H%M%S_%f}'))
    log('RUN  ' + job['job_id'])
    code = processes.run(job['argv'], output / 'console.log')
    if code:
        raise RuntimeError(f'Process exit {code}; see {output / "console.log"}')
    # Execution-status check only. No comparison with old results, off/on values, or method rankings.
    summaries = list(output.glob('Training_Migration_Annual_Summary_*.csv'))
    if len(summaries) != 1:
        raise RuntimeError(f'Missing/ambiguous annual summary: {output}')
    with summaries[0].open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(args.methods) or {r['method'] for r in rows} != {METHODS[k] for k in args.methods}:
        raise RuntimeError(f'Incomplete method outputs: {output}')
    if any(float(r['solver_status']) != 0 or not math.isfinite(float(r['optimized_carbon_tco2'])) for r in rows):
        raise RuntimeError(f'A method failed despite process exit 0; see {output / "console.log"}')
    write_json(complete, dict(signature=identity, summary_file=summaries[0].name,
        summary_sha256=sha256(summaries[0]), completed_at=datetime.now().isoformat()))
    log('DONE ' + job['job_id'])
    return 'completed'


def validate_carbon_reference(args):
    expected = ('EM-CPNDCNZ' if args.carbon_reference_year == 2025
                else f'EM-CPNDCNZ-{args.carbon_reference_year}')
    if args.carbon_dir.name != expected:
        raise ValueError(f'Reference year {args.carbon_reference_year} requires directory {expected}')
    selected = args.carbon_dir / 'Factors-new.py'
    if not selected.is_file():
        raise FileNotFoundError(f'Missing selected carbon data: {selected}; no fallback or data generation is performed')
    reference = args.carbon_dir.parent / 'EM-CPNDCNZ/Factors-new.py'
    if args.carbon_reference_year != 2025:
        if not reference.is_file():
            raise FileNotFoundError(f'Missing 2025 annual-target reference: {reference}')
        if sha256(selected) != sha256(reference):
            raise ValueError('Reference-year comparison requires identical Factors-new.py annual targets')
    return list(dict.fromkeys([selected, reference]))


def input_fingerprint(args, cases, workload_files):
    from importlib.metadata import version
    annual_factor_files = validate_carbon_reference(args)
    carbon_configuration = json.loads(args.transmission_carbon_config.read_text(encoding='utf-8'))
    files = [*NETWORK.glob('*.py'), *NETWORK.glob('*.sh'), *NETWORK.glob('lib/*.py'), args.network_config, args.timezone_config,
             args.transmission_carbon_config, args.transmission_carbon_config.parent / carbon_configuration['distance_file'],
             NETWORK / 'config/capital_coordinates.json',
             *workload_files, *PROJECT.glob('core/*.py'), *PROJECT.glob('dataset/*.py'),
             *PROJECT.glob('dataset/Azure/*.csv'), *annual_factor_files]
    for year, policy in sorted({(c['year'], c['policy']) for c in cases}):
        files.extend(args.carbon_dir.glob(f'*/*-{policy}-{year}-hourly.csv'))
    if args.suite == 'daynight2030':
        files.extend((PROJECT / 'scripts/supplement_01_country_load_impl').glob('*.py'))
        files.extend((PROJECT / 'scripts/supplement_01_country_load_impl').glob('*.sh'))
    packages = {key: version(key) for key in ('numpy', 'pandas', 'scipy', 'pyarrow')}
    return dict(files={str(p): sha256(p) for p in sorted(set(files))}, python=sys.version,
                packages=packages,
                numerical_threads=1)


def build_daynight_cases(requested=None):
    """36 annual activity cases, plus Base x CP/NDC/NZ x EOR original controls."""
    annual = [case for case in build_cases('full') if case['year'] == 2030]
    controls = [case for case in annual if case['scenario'] == 'Base'
                and case['governance'] == 'eea_only_regional_residency']
    # Controls first, so users can check original results early in a long batch.
    cases = [dict(case, original_case_id=case['run_id'],
                 run_id=allocation + '__' + case['run_id'], workload_allocation=allocation)
            for allocation, cases in [('original', controls), ('daynight', annual)]
            for case in cases]
    if requested:
        lookup = {case['run_id']: case for case in cases}
        if len(set(requested)) != len(requested) or any(key not in lookup for key in requested):
            raise ValueError('--case-ids contains duplicates or an unknown day/night configuration')
        return [lookup[key] for key in requested]
    return cases


def main(argv=None):
    args = parse_args(argv)
    if args.suite == 'daynight2030':
        cases = build_daynight_cases(args.case_ids)
    elif args.suite in ('annual', 'week', 'smoke'):
        run_id = f'{args.year}_{SCENARIOS[args.scenario]}_{args.policy.lower()}_{GOVERNANCE[args.governance]}'
        cases = [dict(run_id=run_id, year=args.year, scenario=args.scenario,
                      policy=args.policy, governance=args.governance)]
    else:
        cases = build_cases(args.suite, args.case_ids)
    with output_lock(args.out):
        profile_arguments, workload_files = profile_inputs(args)
        jobs = build_jobs(args, cases, profile_arguments)
        groups = build_groups(jobs)
        write_plan(args, cases, jobs)
        from annual_resources import write_memory_plan
        memory_plan = write_memory_plan(args, jobs)
        log(f'{args.suite}: {len(cases)} configurations, {len(groups)} groups, {len(jobs)} jobs, methods={args.methods}, '
            f'{args.max_intervals} hours/job, concurrent groups={min(args.cpus, len(groups))}')
        log(f'Output: {args.out}; result comparison is left to the user')
        if args.dry_run:
            log('Plan only; no datasets loaded and no scheduling runs started')
            return 0
        fingerprint = input_fingerprint(args, cases, workload_files)
        write_json(args.out / 'input_manifest.json', fingerprint)
        from terminal_jobs import prepare_terminal_jobs
        prepare_terminal_jobs(args, jobs, fingerprint)
        if args.prepare_only:
            log('Prepared terminal launchers; no scheduling solve has started')
            return 0
        processes = Processes()
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        previous_term = signal.signal(signal.SIGTERM, interrupt)
        outcomes = {}
        try:
            from resource_queue import run_queue
            outcomes = run_queue(args, groups, fingerprint, processes, memory_plan, run_group, log, write_json)
        finally:
            processes.stop()
            signal.signal(signal.SIGTERM, previous_term)
        failures = sum(row['status'] not in ('completed', 'skipped') for row in outcomes.values())
        log(f'Finished: {len(jobs) - failures} successful/skipped, {failures} failed')
        return 1 if failures else 0
