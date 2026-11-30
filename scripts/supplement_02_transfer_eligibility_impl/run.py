"""18 permission sensitivity cases; original preprocessing and bounded queue."""
import argparse
import os
from pathlib import Path
import signal
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
DIRECTORY = Path(__file__).resolve().parent
PROJECT = DIRECTORY.parents[1]
sys.path.insert(0, str(PROJECT / 'scripts/main_180/lib'))
import run_batch as batch
from design import VERSION, build_cases

DEFAULT_CACHE = '/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache'
DEFAULT_CARBON = '/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ'
DEFAULT_ALIBABA = '/home/buhan/Datasets/cluster-trace-gpu-v2026'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--profiles', type=Path, help='Existing complete 185-day compact cache')
    source.add_argument('--workload-cache-dir', type=Path, help='Existing paired original PKLs')
    parser.add_argument('--workload-path', default=os.environ.get('ALIBABA_ROOT') or DEFAULT_ALIBABA)
    parser.add_argument('--carbon-dir', type=Path, default=os.environ.get('HOURLY_CARBON_ROOT') or DEFAULT_CARBON)
    parser.add_argument('--out', type=Path, default=os.environ.get('PERMISSION_OUT') or
                        PROJECT / 'results/permission_2030_base_cp_18cases')
    parser.add_argument('--workers', type=int, default=18)
    parser.add_argument('--memory-budget-gb', type=float, default=200.)
    parser.add_argument('--memory-reserve-gib', type=float, default=48.)
    parser.add_argument('--case-ids', nargs='+')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    options = parser.parse_args(argv)
    if not 1 <= options.workers <= 20:
        parser.error('--workers must be in 1..20')
    if not options.profiles and not options.workload_cache_dir:
        options.workload_cache_dir = Path(os.environ.get('WORKLOAD_CACHE_DIR') or DEFAULT_CACHE)
    command = ['--suite', 'full', '--resume', '--cpus', str(options.workers),
               '--max-global-jobs', str(options.workers), '--out', str(options.out),
               '--carbon-dir', str(options.carbon_dir), '--workload-path', options.workload_path,
               '--memory-budget-gb', str(options.memory_budget_gb),
               '--memory-reserve-gib', str(options.memory_reserve_gib)]
    for key in ('profiles', 'workload_cache_dir'):
        if getattr(options, key):
            command += ['--' + key.replace('_', '-'), str(getattr(options, key))]
    if options.dry_run:
        command.append('--dry-run')
    args = batch.parse_args(command)
    args.suite = 'permission2030'
    cases = build_cases(options.case_ids)
    with batch.output_lock(args.out):
        profile_arguments, workload_files = batch.profile_inputs(args)
        # Reuse all primary-study arguments, replacing only the independent entry.
        original_runner = batch.RUNNER
        batch.RUNNER = DIRECTORY / 'worker.py'
        try:
            jobs = batch.build_jobs(args, cases, profile_arguments)
        finally:
            batch.RUNNER = original_runner
        for job in jobs:
            job['argv'] += ['--eligibility-profile', job['eligibility_profile']]
        groups = batch.build_groups(jobs)
        batch.write_plan(args, cases, jobs)
        batch.write_json(args.out / 'permission_design.json', dict(protocol=VERSION,
            planned_cases=len(jobs), method_runs=4 * len(jobs), full_default_cases=18,
            full_default_controls=3, full_default_new_cases=15,
            settings='2030 Base CP; 24 countries; 8760 hours; original allocation',
            caps='foreign allocation summed over all destinations and execution hours per arrival group',
            heterogeneity='delta=.25*min(w_training,w_offline); weighted eligible GPU work fixed at .5'))
        from annual_resources import write_memory_plan
        memory_plan = write_memory_plan(args, jobs)
        # Extra sparse rows require no new variables. Include extra matrix copies
        # and solve storage in the same transparent planning allowance.
        for row in memory_plan['cases']:
            row['planning_peak_gb'] += row['candidate_upper_bound'] * 32 * 8 / 1e9
        memory_plan['aggregate_planning_peak_gb'] = sum(sorted(
            (r['planning_peak_gb'] for r in memory_plan['cases']), reverse=True)[:args.cpus])
        memory_plan['eligibility_additional_allowance'] = '32 bytes per original candidate times 8; no additional variables'
        if any(r['planning_peak_gb'] > args.memory_budget_gb for r in memory_plan['cases']):
            raise ValueError('Eligibility LP planning allowance exceeds the per-batch memory budget')
        batch.write_json(args.out / 'memory_estimate.json', memory_plan)
        batch.log(f'Permission: {len(jobs)} configurations, four methods each, '
                  f'up to {min(options.workers, len(jobs))} workers; 1 numerical thread each.')
        batch.log('Existing cache only; no raw scan; no day/night reallocation. Output: ' + str(args.out))
        if args.dry_run:
            return 0
        fingerprint = batch.input_fingerprint(args, cases, workload_files)
        fingerprint['files'].update({str(p): batch.sha256(p) for p in sorted(DIRECTORY.iterdir())
                                     if p.suffix in ('.py', '.sh')})
        fingerprint['permission_protocol'] = VERSION
        batch.write_json(args.out / 'input_manifest.json', fingerprint)
        from terminal_jobs import prepare_terminal_jobs
        prepare_terminal_jobs(args, jobs, fingerprint)
        if options.prepare_only:
            batch.log('Prepared terminal scripts; no solver started.')
            return 0
        processes = batch.Processes()
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        previous_term = signal.signal(signal.SIGTERM, interrupted)
        try:
            from resource_queue import run_queue
            outcomes = run_queue(args, groups, fingerprint, processes, memory_plan,
                                 batch.run_group, batch.log, batch.write_json)
        finally:
            processes.stop()
            signal.signal(signal.SIGTERM, previous_term)
        from summarize import summarize
        summarize(args.out, jobs)
        failures = sum(r['status'] not in ('completed', 'skipped') for r in outcomes.values())
        batch.log(f'Finished: {len(outcomes) - failures} completed/skipped, {failures} failed/incomplete.')
        return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
