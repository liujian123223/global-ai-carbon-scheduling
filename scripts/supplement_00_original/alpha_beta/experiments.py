"""Isolated 2030/CP alpha-beta grid: 72 additions, or all 108 configurations."""
from collections import Counter
from copy import copy
from datetime import datetime
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import signal
import sys
from time import perf_counter

ADDON = Path(__file__).resolve().parent
ROOT = ADDON.parent
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
sys.path.insert(0, str(ROOT))
import supplement_experiments as supplement
batch = supplement.batch
PROJECT = supplement.PROJECT
# Import the isolated kernels BEFORE the annual runner changes sys.path.
sys.path.insert(0, str(ADDON))
import network_run as network
import network_lp
import network_sm
import transmission_carbon
if (Path(network_lp.__file__).resolve().parent != ADDON
        or Path(transmission_carbon.__file__).resolve().parent != ADDON
        or network_sm.solve_network_window is not network_lp.solve_network_window):
    raise RuntimeError('Alpha-beta kernels must run in an isolated Python process')

ALPHAS = (.05, .1, .2)
BETAS = (.5, 1., 2.)


def case_plan(include_reference=False):
    cases = [c for c in batch.build_cases('full') if c['year'] == 2030 and c['policy'] == 'CP']
    specs = []
    for alpha in ALPHAS:
        for beta in BETAS:
            if beta == 1. and not include_reference:
                continue
            variant = f'alpha_{alpha:g}_beta_{beta:g}'
            for case in cases:
                specs.append(dict(supplement.DEFAULTS, **case, beta=beta,
                    experiment='alpha_beta', variant=variant,
                    job_id=f'{variant}/{case["run_id"]}', reuse=None))
                specs[-1]['alpha'] = alpha
    return specs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--include-reference', action='store_true', help='Run beta=1 too: 108 instead of 72')
    p.add_argument('--alphas', type=float, nargs='+', choices=ALPHAS)
    p.add_argument('--betas', type=float, nargs='+', choices=BETAS,
                   help='An explicit beta=1 selection also enables reference runs')
    p.add_argument('--case-ids', nargs='+')
    p.add_argument('--workers', '--cpus', type=int, default=20)
    p.add_argument('--out', type=Path,
                   default=PROJECT / 'results/JS_network_carbon_timezone_supplement/alpha_beta2030_cp_v1')
    p.add_argument('--carbon-dataset-dir', type=Path, default=PROJECT / 'data/external')
    caches = p.add_mutually_exclusive_group()
    caches.add_argument('--profiles', type=Path, help='Complete 185-day compact workload profiles')
    caches.add_argument('--workload-cache-dir', type=Path, help='Existing paired workload cache')
    p.add_argument('--workload-path', default=batch.WORKLOAD_PATH)
    p.add_argument('--memory-budget-gb', type=float, default=200.)
    p.add_argument('--memory-reserve-gib', type=float, default=48.)
    p.add_argument('--dry-run', action='store_true', help='Write the grid only; no input data or solver')
    p.add_argument('--prepare-only', action='store_true', help='Validate inputs and create commands; no solver')
    p.add_argument('--smoke-hours', type=int, help='1..168 diagnostic hours in a separate debug directory')
    options = p.parse_args(argv)
    if not 1 <= options.workers <= 20:
        p.error('Use 1..20 configuration workers')
    if options.smoke_hours is not None and not 1 <= options.smoke_hours <= 168:
        p.error('Smoke hours must be 1..168')
    if (not math.isfinite(options.memory_budget_gb) or options.memory_budget_gb <= 0
            or not math.isfinite(options.memory_reserve_gib) or options.memory_reserve_gib < 0):
        p.error('Memory budget must be positive and reserve nonnegative, both finite')
    for key in ('alphas', 'betas', 'case_ids'):
        values = getattr(options, key)
        if values and len(set(values)) != len(values):
            p.error(f'Duplicate --{key.replace("_", "-")} values')
    options.out = options.out.expanduser().resolve()
    protected = (PROJECT / 'results/JS_network_carbon_timezone').resolve()
    if (options.out == protected or options.out.is_relative_to(protected)
            or any(part.startswith('main180_') or part == '180组主实验设置' for part in options.out.parts)):
        p.error('Choose a separate output directory outside existing main experiments')
    options.carbon_dataset_dir = options.carbon_dataset_dir.expanduser().resolve()
    for key in ('profiles', 'workload_cache_dir'):
        value = getattr(options, key)
        if value is not None:
            setattr(options, key, value.expanduser().resolve())
    if options.smoke_hours:
        options.out /= f'debug_{options.smoke_hours}h'
    reference = options.include_reference or bool(options.betas and 1. in options.betas)
    specs = [s for s in case_plan(reference)
             if (not options.alphas or s['alpha'] in options.alphas)
             and (not options.betas or s['beta'] in options.betas)
             and (not options.case_ids or s['run_id'] in options.case_ids)]
    if not specs or (options.case_ids and set(options.case_ids) - {s['run_id'] for s in specs}):
        p.error('Case IDs must belong to the 12 configurations for 2030/CP')
    return options, supplement.interleave(specs)


def child_args(options, spec):
    # The old parser supplies unchanged defaults and only accepts beta=1.
    # Apply the separately validated beta before building any new worker command.
    args = supplement.child_args(options, spec)
    args.bandwidth_factor = spec['beta']
    args.profile_hours = getattr(options, 'profile_hours', 4440)
    return args


def make_job(options, spec, profile_arguments):
    args = child_args(options, spec)
    case = {k: spec[k] for k in ('run_id', 'year', 'scenario', 'policy', 'governance')}
    job = batch.build_jobs(args, [case], profile_arguments)[0]
    output = options.out / 'cases' / spec['job_id']
    annual = job['argv'][5:]
    annual[annual.index('--output-dir') + 1] = str(output)
    job_file = options.out / 'job_specs' / (spec['job_id'].replace('/', '__') + '.json')
    job.update(job_id=spec['job_id'], output=str(output), spec=spec, annual_argv=annual,
               window=args.commit_hours, training_delay=spec['training_delay'], offline_delay=spec['offline_delay'])
    job['argv'] = [sys.executable, '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                   'worker', '--job-file', str(job_file)]
    if spec['job_id'] == 'alpha_0.1_beta_0.5/2030_high_efficiency_cp_trusted':
        job['argv'][5] = str(ADDON / 'retry_one/retry_high_efficiency.py')
    job_file.parent.mkdir(parents=True, exist_ok=True)
    batch.write_json(job_file, job)
    return args, case, job


def worker(job_file):
    job = json.loads(Path(job_file).read_text(encoding='utf-8'))
    spec, output = job['spec'], Path(job['output'])
    if spec not in case_plan(True):
        raise ValueError('Worker spec differs from the approved alpha-beta grid')
    child = output / 'all_methods'
    child.mkdir(parents=True, exist_ok=True)
    runner = network.load_runner()
    supplement.opt = runner.opt
    runner.SUPPLEMENT_HOOKS = supplement.ModelHooks(spec)
    runner.TimezoneContext.phase_hours = 0
    annual = list(job['annual_argv'])
    if (float(annual[annual.index('--input-factor') + 1]) != spec['alpha']
            or float(annual[annual.index('--bandwidth-factor') + 1]) != spec['beta']):
        raise ValueError('Worker parameters and plan disagree')
    pos = annual.index('--transmission-delay')
    del annual[pos:pos + 2]
    annual[annual.index('--output-dir') + 1] = str(child)
    sys.argv = [network.__file__, *annual, '--network-mode', 'finite']
    batch.write_json(child / 'alpha_beta_protocol.json', dict(spec=spec,
        carbon_protocol=transmission_carbon.PROTOCOL,
        beta_scales='per_GPU_reserved_service_and_both_national_endpoint_budgets',
        alpha_scales='incremental_input_GB_per_GPU_equivalent_hour',
        original_files_untouched=True))
    start, success = perf_counter(), False
    try:
        network.main()
        fields, rows = supplement.check_summaries(child)
        with (output / 'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        success = True
    finally:
        with (output / 'Phase_Timing.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['phase', 'wall_seconds', 'success', 'scope'])
            writer.writeheader()
            writer.writerow(dict(phase='all_methods', wall_seconds=perf_counter()-start, success=success,
                scope='loading + shared preprocessing + four methods + validation + reporting'))


def main(argv=None):
    start, started_at = perf_counter(), datetime.now().isoformat()
    options, specs = parse_args(argv)
    selection_id = batch.signature([s['job_id'] for s in specs])[:12]
    options.queue_out = options.out / 'queues' / f'selection_{selection_id}'
    options.queue_out.mkdir(parents=True, exist_ok=True)
    with batch.output_lock(options.out):
        batch.write_json(options.queue_out / 'plan.json', dict(total_selected=len(specs),
            complete_design=108, default_new_configurations=72, methods_per_configuration=4,
            annual=options.smoke_hours is None, workers=options.workers, cases=specs))
        selected = {s['job_id'] for s in specs}
        batch.write_json(options.queue_out / 'reference_plan.json', [dict(s,
            status='scheduled_here' if s['job_id'] in selected else 'existing_reference_not_verified',
            intended_source='main180' if s['alpha'] == .1 else 'supplement_S2')
            for s in case_plan(True) if s['beta'] == 1.])
        with (options.queue_out / 'run_plan.tsv').open('w', encoding='utf-8', newline='') as f:
            fields = [k for k in specs[0] if k != 'reuse']
            writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t', extrasaction='ignore')
            writer.writeheader()
            writer.writerows(specs)
        batch.log(f'Alpha-beta: {len(specs)} configurations x 4 methods, workers <= {options.workers}')
        if options.dry_run:
            return 0
        seed = child_args(options, specs[0])
        profile_args, workload_files = batch.profile_inputs(seed)
        options.profile_hours = seed.profile_hours
        jobs, fingerprints, checked = [], {}, set()
        memo, real_hash = {}, batch.sha256
        def memo_hash(path):
            path = Path(path)
            stat = path.stat()
            key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
            if key not in memo:
                memo[key] = real_hash(path)
            return memo[key]
        batch.sha256 = memo_hash
        try:
            addon_hashes = {str(p): memo_hash(p) for p in sorted(ADDON.rglob('*.py'))}
            for spec in specs:
                args, case, job = make_job(options, spec, profile_args)
                key = (spec['reference'], spec['year'], spec['policy'])
                if key not in checked:
                    supplement.validate_hourly_inputs(args, case)
                    checked.add(key)
                inputs = batch.input_fingerprint(args, [case], workload_files)
                inputs.update(spec=spec, alpha_beta_extension=addon_hashes,
                              transmission_carbon_protocol=transmission_carbon.PROTOCOL)
                fingerprints[job['job_id']] = inputs
                jobs.append(job)
        finally:
            batch.sha256 = real_hash
        queue = copy(seed)
        queue.out, queue.cpus, queue.max_global_jobs = options.queue_out, options.workers, None
        from annual_resources import write_memory_plan
        memory = write_memory_plan(queue, jobs)
        batch.write_json(queue.out / 'input_manifest.json', fingerprints)
        with (queue.out / 'commands.sh').open('w', encoding='utf-8', newline='\n') as f:
            f.write('#!/usr/bin/env bash\nset -Eeuo pipefail\n')
            f.write('export ' + ' '.join(f'{k}={v}' for k, v in batch.THREAD_ENV.items()) + '\n')
            for job in jobs:
                f.write(shlex.join(job['argv']) + '\n')
        if options.prepare_only:
            return 0
        processes = batch.Processes()
        def run_group(args, group, unused, processes):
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
        outcomes = run_queue(queue, [dict(group_id=j['job_id'], jobs=[j]) for j in jobs],
                             None, processes, memory, run_group, batch.log, batch.write_json)
        successful = {k for k, v in outcomes.items() if v['status'] in ('completed', 'skipped')}
        supplement.collect_results(options, specs, successful)
        failed = {k: v for k, v in outcomes.items() if k not in successful}
        batch.write_json(queue.out / 'failed_cases.json', failed)
        batch.write_json(queue.out / 'run_summary.json', dict(started_at=started_at,
            finished_at=datetime.now().isoformat(), wall_seconds=perf_counter()-start,
            statuses=dict(Counter(v['status'] for v in outcomes.values())),
            requested=len(specs), reference_reuse_verified=0, annual=options.smoke_hours is None))
        batch.log(f'Finished: {len(successful)} completed/skipped, {len(failed)} failed/not started')
        return 1 if failed else 0


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1 and sys.argv[1] == 'worker':
            parser = argparse.ArgumentParser()
            parser.add_argument('worker')
            parser.add_argument('--job-file', required=True)
            worker(parser.parse_args().job_file)
        else:
            sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; rerun the same command to resume verified jobs.', file=sys.stderr)
        sys.exit(130)
