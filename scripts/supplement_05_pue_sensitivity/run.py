"""2030 Base: nine carbon/governance combinations, three PUE inputs, four methods."""
import pue_bootstrap
from pue_bootstrap import HERE, PROJECT
import argparse
import json
import os
from pathlib import Path
import signal
import sys

import run_batch as batch
from design import VERSION, VARIANTS, SOURCE, select_cases


def default_inputs():
    # Prefer the user's explicit environment. Existing local inputs are read only.
    code_root = PROJECT.parent
    local_cache = code_root/'LTD/results/workload_profile_cache'
    local_carbon = code_root/'LTD/dataset/EM-CPNDCNZ'
    cache = os.environ.get('WORKLOAD_CACHE_DIR') or (str(local_cache) if local_cache.is_dir() else
        '/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache')
    carbon = os.environ.get('HOURLY_CARBON_ROOT') or (str(local_carbon) if local_carbon.is_dir() else
        '/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ')
    return cache, carbon


def expand_jobs(args, cases, profile_args, parameter_path):
    original_runner = batch.RUNNER
    batch.RUNNER = HERE/'worker.py'
    try:
        seeds = batch.build_jobs(args, cases, profile_args)
    finally:
        batch.RUNNER = original_runner
    jobs = []
    for seed in seeds:
        for variant in VARIANTS:
            job = dict(seed)
            job['pue_variant'] = variant
            job['job_id'] = seed['run_id'] + '/' + variant
            job['output'] = str(args.out/'cases'/seed['run_id']/variant)
            argv = list(seed['argv'])
            argv[argv.index('--output-dir') + 1] = job['output']
            argv += ['--pue-variant', variant, '--pue-parameters', str(parameter_path)]
            job['argv'] = argv
            jobs.append(job)
    return jobs


def main(argv=None):
    cache, carbon = default_inputs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=['base3', 'base9'], default='base9')
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument('--profiles', type=Path)
    inputs.add_argument('--workload-cache-dir', type=Path)
    p.add_argument('--workload-path', default=os.environ.get('WORKLOAD_PATH') or os.environ.get('ALIBABA_ROOT') or
                   '/home/buhan/Datasets/cluster-trace-gpu-v2026')
    p.add_argument('--carbon-dir', type=Path, default=carbon)
    p.add_argument('--out', type=Path)
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--memory-budget-gb', type=float, default=200.)
    p.add_argument('--memory-reserve-gib', type=float, default=48.)
    p.add_argument('--smoke-hours', type=int, help='1..168 diagnostic prefix; uniform PUE still uses annual weights')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--launch-terminals', action='store_true', help='Prepare and open independent terminal slots')
    p.add_argument('--summarize-only', action='store_true')
    o = p.parse_args(argv)
    if not 1 <= o.workers <= 18:
        p.error('--workers must be 1..18')
    if o.smoke_hours is not None and not 1 <= o.smoke_hours <= 168:
        p.error('--smoke-hours must be 1..168')
    mode = f'smoke{o.smoke_hours}h' if o.smoke_hours else 'annual'
    o.out = (o.out or PROJECT/f'results/revision_05_pue_{o.scope}_{mode}').resolve()
    # Never write a PUE experiment over another experiment family.
    results = (PROJECT/'results').resolve()
    if o.out == results or (results in o.out.parents and not o.out.relative_to(results).parts[0].startswith('revision_05_pue_')):
        p.error('Use a new results/revision_05_pue_* output directory')
    if o.summarize_only:
        from summarize import summarize
        return summarize(o.out)
    if not o.profiles and not o.workload_cache_dir:
        o.workload_cache_dir = Path(cache)
    command = ['--suite', 'smoke' if o.smoke_hours else 'full', '--resume', '--cpus', str(o.workers),
        '--max-global-jobs', str(o.workers), '--out', str(o.out), '--carbon-dir', str(o.carbon_dir),
        '--workload-path', o.workload_path, '--memory-budget-gb', str(o.memory_budget_gb),
        '--memory-reserve-gib', str(o.memory_reserve_gib)]
    if o.smoke_hours:
        command += ['--max-intervals', str(o.smoke_hours)]
    for key in ('profiles', 'workload_cache_dir'):
        if getattr(o, key):
            command += ['--'+key.replace('_', '-'), str(getattr(o, key))]
    if o.dry_run:
        command.append('--dry-run')
    args = batch.parse_args(command)
    # Require the complete cache also in diagnostics; never derive PUE from a seven-day subset.
    args.suite = 'pue2030'
    cases = select_cases(batch, o.scope)
    with batch.output_lock(args.out):
        existing = args.out/'pue_design.json'
        design = dict(protocol=VERSION, scope=o.scope, countries=24, simulation_year=2030,
            demand_path='Base', grid_paths=sorted({c['policy'] for c in cases}),
            scenario_combinations=len(cases), pue_variants=list(VARIANTS), jobs=len(cases)*3,
            added_counterfactual_jobs=len(cases)*2, method_runs=len(cases)*12,
            evaluation_hours=args.max_intervals, annual_weighting_hours=8760,
            regional_values='Direct IEA 2030 Base values only; no non-Base extrapolation',
            workload_and_capacities_fixed=True, pue_enters_objective_and_final_accounting=True,
            uniform_rule='Annual LI IT-energy-weighted original country PUE',
            numerical_threads_per_job=1)
        if existing.exists() and json.loads(existing.read_text(encoding='utf-8')) != design:
            raise ValueError('Existing output has another design; choose a new --out')
        batch.write_json(existing, design)
        profile_args, files = batch.profile_inputs(args)
        parameter_path = args.out/'pue_parameters.json'
        if not o.dry_run:
            from project_adapter import load_runner
            runner = load_runner()
            if args.profiles:
                from build_zip_profiles import load_profiles
                profiles = load_profiles(args.profiles, runner, allow_subset=False)
            else:
                from existing_cache import load_existing_profiles
                profiles, _ = load_existing_profiles(Path(profile_args[1]), runner, args.workload_path)
            from parameters import prepare
            prepare(runner, profiles, ['Base'], args.timezone_config, args.out, args.max_intervals)
            del profiles
        jobs = expand_jobs(args, cases, profile_args, parameter_path)
        batch.write_plan(args, cases, jobs)
        from annual_resources import write_memory_plan
        memory = write_memory_plan(args, jobs)
        batch.log(f'PUE: {len(cases)} combinations x 3 PUE inputs = {len(jobs)} jobs; four methods each.')
        if o.dry_run:
            batch.log('Plan only. No profile loading or solver execution.')
            return 0
        fingerprint = batch.input_fingerprint(args, cases, files)
        fingerprint['files'].update({str(f): batch.sha256(f) for f in
            [*HERE.glob('*.py'), *HERE.glob('*.json'), parameter_path]})
        fingerprint['pue_protocol'] = VERSION
        prior = args.out/'input_manifest.json'
        if prior.exists() and json.loads(prior.read_text(encoding='utf-8')) != fingerprint:
            if (args.out/'cases').exists():
                raise ValueError('Inputs/code changed after execution; use a new output directory')
            # An unexecuted preparation can be refreshed; retain its prior input record.
            from datetime import datetime
            prior.rename(prior.with_name(f'input_manifest.preparation_{datetime.now():%Y%m%d_%H%M%S_%f}.json'))
        batch.write_json(prior, fingerprint)
        from terminals import prepare_terminals
        prepare_terminals(args, jobs, fingerprint, memory)
        if o.launch_terminals:
            import subprocess
            return subprocess.call([sys.executable, str(HERE/'launch_terminals.py'), '--out', str(args.out)])
        if o.prepare_only:
            batch.log('PUE inputs and 18 terminal slots prepared; no solver started.')
            return 0
        processes = batch.Processes()
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            from resource_queue import run_queue
            outcomes = run_queue(args, batch.build_groups(jobs), fingerprint, processes, memory,
                                 batch.run_group, batch.log, batch.write_json)
        finally:
            processes.stop()
            signal.signal(signal.SIGTERM, previous)
        from summarize import summarize
        code = summarize(args.out)
        return max(code, int(any(x['status'] not in ('completed', 'skipped') for x in outcomes.values())))


if __name__ == '__main__':
    sys.exit(main())
