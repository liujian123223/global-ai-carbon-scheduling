"""2030: 36 day/night cases and 3 unchanged Base/CP-NDC-NZ/EOR controls."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'scripts/main_180/lib'))
import run_batch as batch

DEFAULT_CACHE = '/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache'
DEFAULT_CARBON = '/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ'
DEFAULT_ALIBABA = '/home/buhan/Datasets/cluster-trace-gpu-v2026'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--profiles', type=Path, help='Alternative complete compact 185-day cache')
    inputs.add_argument('--workload-cache-dir', type=Path, help='Existing paired PKL cache; never rebuilt')
    parser.add_argument('--workload-path', default=os.environ.get('WORKLOAD_PATH') or
                        os.environ.get('ALIBABA_ROOT') or DEFAULT_ALIBABA,
                        help='Original source identity recorded in PKLs; raw data are not read')
    parser.add_argument('--carbon-dir', type=Path,
                        default=os.environ.get('HOURLY_CARBON_ROOT') or DEFAULT_CARBON)
    parser.add_argument('--out', type=Path, default=os.environ.get('DAYNIGHT_OUT') or
                        PROJECT / 'results/daynight_2030_36_plus_3_controls_capacity_v2')
    parser.add_argument('--workers', type=int, default=4)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--case-ids', nargs='+', help='Rerun specified cases into a new output directory')
    selection.add_argument('--retry-incomplete-from', type=Path,
                           help='Scan a stopped prior batch and rerun all cases without verified completion')
    parser.add_argument('--memory-budget-gb', type=float, default=200.)
    parser.add_argument('--memory-reserve-gib', type=float, default=48.)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 20:
        parser.error('--workers must be in 1..20')
    inherited_configs = []
    if args.retry_incomplete_from:
        from retry_incomplete import scan_previous
        report = scan_previous(args.retry_incomplete_from, args.out,
                               batch.build_daynight_cases(), batch.METHODS.values())
        args.case_ids = report['selected_case_ids']
        saved = report['saved_inputs']
        args.profiles = Path(saved['--compact-profiles']) if '--compact-profiles' in saved else None
        args.workload_cache_dir = (Path(saved['--legacy-workload-cache'])
                                   if '--legacy-workload-cache' in saved else None)
        args.workload_path = saved['--workload-path']
        args.carbon_dir = Path(saved['--hourly-carbon-dir'])
        for flag in ('--network-config', '--timezone-config', '--transmission-carbon-config'):
            inherited_configs += [flag, saved[flag]]
        args.out.mkdir(parents=True, exist_ok=True)
        batch.write_json(args.out / 'retry_selection.json', report)
        print(f'Previous batch: {report["planned_cases"]} cases; '
              f'{report["preserved_completed_cases"]} verified complete and preserved; '
              f'{report["retry_cases"]} failed/incomplete/not-started cases selected.', flush=True)
        print('Original cache, workload identity, carbon and configuration paths restored from its plan.', flush=True)
        if not args.case_ids:
            print('All prior cases are complete. Nothing to rerun.', flush=True)
            return 0
    if not args.profiles and not args.workload_cache_dir:
        args.workload_cache_dir = Path(os.environ.get('WORKLOAD_CACHE_DIR') or DEFAULT_CACHE)
    command = ['--suite', 'daynight2030', '--resume', '--cpus', str(args.workers),
               '--max-global-jobs', str(args.workers), '--out', str(args.out),
               '--carbon-dir', str(args.carbon_dir), '--workload-path', args.workload_path,
               '--memory-budget-gb', str(args.memory_budget_gb),
               '--memory-reserve-gib', str(args.memory_reserve_gib)]
    command += inherited_configs
    for key in ('profiles', 'workload_cache_dir'):
        if getattr(args, key):
            command += ['--' + key.replace('_', '-'), str(getattr(args, key))]
    if args.dry_run:
        command.append('--dry-run')
    if args.prepare_only:
        command.append('--prepare-only')
    if args.case_ids:
        command += ['--case-ids', *args.case_ids]
    scope = (f'{len(args.case_ids)} selected cases' if args.case_ids else
             '36 activity cases + 3 original Base x CP/NDC/NZ x EOR controls')
    print(scope + '; 24 countries, 8760 hours, 4 methods each.', flush=True)
    print('Capacity-bounded day/night origin allocation: hourly work and original capacities preserved; '
          'all four methods share the same input. Original caches are read-only.', flush=True)
    return batch.main(command)


if __name__ == '__main__':
    sys.exit(main())
