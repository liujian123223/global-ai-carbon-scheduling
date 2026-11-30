"""Observe the unchanged supplementary network engine, four original methods."""
import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import sys
from contextlib import redirect_stdout, redirect_stderr

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'scripts/supplement_00_original/lib'))


def install_observer(network, output):
    from accounting import Audit
    original = network.install_network_kernel
    state = {}
    def install(runner, arguments, config, original_args):
        audit = Audit(runner, output)
        state['audit'] = audit
        # TM's closure captures this original rolling function during installation.
        runner._solve_flexible_migration_windowed = audit.local(runner._solve_flexible_migration_windowed)
        save = original(runner, arguments, config, original_args)
        runner._solve_flexible_migration_windowed = audit.network(runner._solve_flexible_migration_windowed)
        # The original SM adapter is installed next and captures this observer.
        return save
    network.install_network_kernel = install
    return original, state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transmission-delay', choices=['on'], required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--methods', nargs='+', required=True)
    a, remaining = p.parse_known_args(argv)
    from method_registry import METHODS
    if len(a.methods) != 4 or set(a.methods) != set(METHODS.values()):
        p.error('All four original methods are required.')
    import run_network_experiments as network
    child = a.output_dir / 'all_methods'
    child.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for path in [*child.glob('Training_Migration_Annual_Summary_*.csv'), *child.glob('Linearization_*')]:
        path.rename(path.with_name(path.name + '.previous_' + stamp))
    original, state = install_observer(network, child)
    previous = sys.argv
    sys.argv = [network.__file__, *remaining, '--network-mode', 'finite',
                '--methods', *a.methods, '--output-dir', str(child)]
    print('[linearization] Original model with read-only observer. Log: ' + str(child/'console.log'), flush=True)
    try:
        with (child/'console.log').open('w', encoding='utf-8') as f, redirect_stdout(f), redirect_stderr(f):
            network.main()
        summaries = list(child.glob('Training_Migration_Annual_Summary_*.csv'))
        if len(summaries) != 1:
            raise RuntimeError('Missing/ambiguous original annual summary.')
        with summaries[0].open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        if len(rows) != 4 or {r['method'] for r in rows} != set(a.methods):
            raise RuntimeError('Incomplete four-method results; see ' + str(child/'console.log'))
        for r in rows:
            if float(r['solver_status']) != 0 or not all(math.isfinite(float(r[k])) for k in
                ('optimized_total_carbon_tco2', 'net_carbon_reduction_tco2', 'transmission_carbon_tco2')):
                raise RuntimeError('Original method failed: ' + r['method'])
        state['audit'].finalize(rows)
        with (a.output_dir/'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
        print('[linearization] All four original methods and three optimization audits complete.', flush=True)
    finally:
        network.install_network_kernel = original
        sys.argv = previous
    return 0


if __name__ == '__main__':
    sys.exit(main())
