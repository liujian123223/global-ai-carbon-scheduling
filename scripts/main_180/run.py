"""Run the 180 primary configurations with the published scientific settings."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'lib'))
import run_batch as batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-ids', nargs='+', help='Optional subset of the 180 primary configurations')
    parser.add_argument('--carbon-dir', type=Path, default=batch.PROJECT / 'data/external/EM-CPNDCNZ')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--profiles', type=Path, help='Complete compact 185-day workload profiles')
    inputs.add_argument('--workload-cache-dir', type=Path, help='Complete paired workload PKL cache')
    parser.add_argument('--workload-path', default=os.environ.get('WORKLOAD_PATH', batch.WORKLOAD_PATH))
    parser.add_argument('--workers', '--cpus', type=int, default=4)
    parser.add_argument('--memory-budget-gb', type=float, default=200.)
    parser.add_argument('--memory-reserve-gib', type=float, default=48.)
    parser.add_argument('--out', type=Path, default=batch.PROJECT / 'results/main')
    parser.add_argument('--dry-run', action='store_true', help='Create the plan without loading data or solving')
    parser.add_argument('--prepare-only', action='store_true', help='Validate inputs and prepare commands without solving')
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 20:
        parser.error('--workers must be in 1..20')
    if not args.dry_run and not (args.profiles or args.workload_cache_dir):
        parser.error('Provide --profiles or --workload-cache-dir. Alibaba data are not bundled.')
    command = ['--suite', 'full', '--resume', '--cpus', str(args.workers),
               '--max-global-jobs', str(args.workers), '--out', str(args.out),
               '--carbon-dir', str(args.carbon_dir), '--workload-path', args.workload_path,
               '--memory-budget-gb', str(args.memory_budget_gb),
               '--memory-reserve-gib', str(args.memory_reserve_gib)]
    for key in ('profiles', 'workload_cache_dir'):
        value = getattr(args, key)
        if value:
            command += ['--' + key.replace('_', '-'), str(value)]
    if args.case_ids:
        command += ['--case-ids', *args.case_ids]
    if args.dry_run:
        command.append('--dry-run')
    if args.prepare_only:
        command.append('--prepare-only')
    return batch.main(command)


if __name__ == '__main__':
    sys.exit(main())
