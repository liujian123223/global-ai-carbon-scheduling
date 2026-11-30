"""Run four unchanged scheduling methods with one process-local PUE input vector."""
import pue_bootstrap
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

from design import VARIANTS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pue-variant', choices=VARIANTS, required=True)
    parser.add_argument('--pue-parameters', type=Path, required=True)
    parser.add_argument('--transmission-delay', choices=['on'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', required=True)
    args, remaining = parser.parse_known_args(argv)
    from method_registry import METHODS
    if len(args.methods) != 4 or set(args.methods) != set(METHODS.values()):
        parser.error('Exactly LI/TM/SM/JSM are required')
    from project_adapter import load_runner
    from parameters import PUEOverride
    import run_network_experiments as network
    runner = load_runner()
    parameters = json.loads(args.pue_parameters.read_text(encoding='utf-8'))
    # Read the model arguments without changing the engine's parser.
    def value(flag):
        return remaining[remaining.index(flag) + 1]
    if value('--year-start') != '2030' or value('--scenarios') != 'Base' or value('--years') != '1':
        parser.error('This experiment supports only 2030 Base')
    child = args.output_dir / 'all_methods'
    child.mkdir(parents=True, exist_ok=True)
    # An interrupted child may have produced partial tables; do not accept them as current success.
    for path in child.glob('Training_Migration_Annual_Summary_*.csv'):
        path.rename(path.with_name(path.name+f'.previous_{datetime.now():%Y%m%d_%H%M%S_%f}'))
    previous = sys.argv
    sys.argv = [network.__file__, *remaining, '--network-mode', 'finite',
                '--methods', *args.methods, '--output-dir', str(child)]
    try:
        with PUEOverride(runner, parameters, 'Base', args.pue_variant,
                         int(value('--max-intervals')), child) as audit:
            network.main()
            audit.finalize()
        summaries = list(child.glob('Training_Migration_Annual_Summary_*.csv'))
        if len(summaries) != 1:
            raise RuntimeError('Missing or ambiguous four-method summary')
        with summaries[0].open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        if len(rows) != 4 or {r['method'] for r in rows} != set(args.methods):
            raise RuntimeError('Incomplete methods')
        for row in rows:
            if float(row['solver_status']) != 0 or not all(math.isfinite(float(row[key])) for key in
                ('optimized_total_carbon_tco2', 'net_carbon_reduction_tco2', 'transmission_carbon_tco2')):
                raise RuntimeError('Failed/nonfinite method: ' + row['method'])
        with (args.output_dir/'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        files = [*child.glob('*.csv'), child/'pue_run_audit.json']
        (args.output_dir/'artifacts.json').write_text(json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, indent=2)+'\n', encoding='utf-8')
    finally:
        sys.argv = previous
    return 0


if __name__ == '__main__':
    sys.exit(main())
