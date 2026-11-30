"""Run the valid supplementary experiments in isolated Python processes."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
ENTRIES = {
    'foundation': ROOT / 'supplement_experiments.py',
    'alpha-beta': ROOT / 'alpha_beta/experiments.py',
    'one-gbps': ROOT / 'alpha_beta/one_gbps/run.py',
    'country-accounting': ROOT / 'country_accounting/run.py',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['all', *ENTRIES], default='all',
                        help='all = 317 foundation + 72 alpha-beta + 12 one-gbps configurations')
    parser.add_argument('--out', type=Path, default=PROJECT / 'results/supplement')
    parser.add_argument('--carbon-dataset-dir', type=Path, default=PROJECT / 'data/external')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--profiles', type=Path)
    inputs.add_argument('--workload-cache-dir', type=Path)
    parser.add_argument('--workload-path')
    parser.add_argument('--workers', '--cpus', type=int, default=4)
    parser.add_argument('--memory-budget-gb', type=float, default=200.)
    parser.add_argument('--memory-reserve-gib', type=float, default=48.)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--case-ids', nargs='+')
    parser.add_argument('--smoke-hours', type=int, help='1..168 diagnostic hours, separate from annual outputs')
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 20:
        parser.error('--workers must be in 1..20')
    if not args.dry_run and not (args.profiles or args.workload_cache_dir):
        parser.error('Provide --profiles or --workload-cache-dir. Alibaba data are not bundled.')
    groups = ['foundation', 'alpha-beta', 'one-gbps'] if args.group == 'all' else [args.group]
    for group in groups:
        command = [sys.executable, '-B', '-X', 'utf8', '-u', str(ENTRIES[group]),
                   '--out', str(args.out.resolve() / group), '--workers', str(args.workers),
                   '--carbon-dataset-dir', str(args.carbon_dataset_dir.resolve()),
                   '--memory-budget-gb', str(args.memory_budget_gb),
                   '--memory-reserve-gib', str(args.memory_reserve_gib)]
        for key in ('profiles', 'workload_cache_dir', 'workload_path', 'smoke_hours'):
            value = getattr(args, key)
            if value is not None:
                command += ['--' + key.replace('_', '-'), str(value)]
        for key in ('dry_run', 'prepare_only'):
            if getattr(args, key):
                command.append('--' + key.replace('_', '-'))
        if args.case_ids:
            command += ['--case-ids', *args.case_ids]
        print(f'Running supplementary group: {group}', flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            return completed.returncode
    return 0


if __name__ == '__main__':
    sys.exit(main())
