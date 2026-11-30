"""One process per configuration; four independent methods share preprocessing."""
import _bootstrap
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from method_registry import METHODS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transmission-delay', choices=['on'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', required=True)
    args, remaining = parser.parse_known_args(argv)
    if set(args.methods) != {METHODS[k] for k in ('JSM', 'SM', 'TM', 'LI')} or len(args.methods) != 4:
        parser.error('Exactly four methods are required: JSM SM TM LI')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    child = output / 'all_methods'
    child.mkdir(exist_ok=True)
    for previous in child.glob('Training_Migration_Annual_Summary_*.csv'):
        previous.rename(previous.with_name(previous.name + f'.previous_{datetime.now():%Y%m%d_%H%M%S_%f}'))
    command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).with_name('run_network_experiments.py')),
               *remaining, '--network-mode', 'finite', '--methods', *args.methods, '--output-dir', str(child)]
    (output / 'execution_phases.json').write_text(json.dumps([dict(name='all_methods', methods=args.methods,
        mode='shared_preprocessing_independent_schedules', output=str(child), argv=command)], indent=2), encoding='utf-8')
    started = perf_counter()
    with (child / 'console.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    with (output / 'Phase_Timing.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['phase', 'methods', 'wall_seconds', 'returncode', 'scope'])
        writer.writeheader()
        writer.writerow(dict(phase='all_methods', methods=';'.join(args.methods),
            wall_seconds=perf_counter() - started, returncode=result.returncode,
            scope='whole subprocess: load + shared preprocessing + all four methods + validation + reports'))
    if result.returncode:
        raise RuntimeError(f'Process exit {result.returncode}: {child / "console.log"}')
    summaries = list(child.glob('Training_Migration_Annual_Summary_*.csv'))
    if len(summaries) != 1:
        raise RuntimeError('Missing/ambiguous annual summary')
    with summaries[0].open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if len(rows) != 4 or {r['method'] for r in rows} != set(args.methods):
        raise RuntimeError('Incomplete four-method summary')
    for row in rows:
        for name in ('transmission_carbon_tco2', 'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2'):
            if not math.isfinite(float(row[name])):
                raise RuntimeError('Missing/nonfinite total-carbon accounting: ' + name)
        if not math.isclose(float(row['optimized_total_carbon_tco2']),
                float(row['optimized_carbon_tco2']) + float(row['transmission_carbon_tco2']), rel_tol=1e-10, abs_tol=1e-8):
            raise RuntimeError('Total carbon does not reconcile')
    rows.sort(key=lambda r: args.methods.index(r['method']))
    with (output / 'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    return 0 if all(float(r['solver_status']) == 0 and math.isfinite(float(r['optimized_carbon_tco2'])) for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
