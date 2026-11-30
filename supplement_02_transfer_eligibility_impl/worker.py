"""One independent configuration, four original methods, one numerical thread."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from contextlib import redirect_stdout, redirect_stderr

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[key] = '1'
DIRECTORY = Path(__file__).resolve().parent
PROJECT = DIRECTORY.parents[1]
sys.path.insert(0, str(PROJECT / 'scripts/main_180/lib'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from design import PROFILES
    parser.add_argument('--eligibility-profile', choices=PROFILES, required=True)
    parser.add_argument('--transmission-delay', choices=['on'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', required=True)
    args, remaining = parser.parse_known_args(argv)
    from method_registry import METHODS
    if len(args.methods) != 4 or set(args.methods) != set(METHODS.values()):
        parser.error('Exactly the original four methods are required')
    import run_network_experiments as network
    from runtime import Runtime, write_json
    output = args.output_dir
    child = output / 'all_methods'
    child.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for path in [*child.glob('Training_Migration_Annual_Summary_*.csv'),
                 *child.glob('Eligibility_*.csv'), *child.glob('Eligibility_*.json'),
                 *child.glob('Permission_Matrix.csv')]:
        path.rename(path.with_name(path.name + '.previous_' + stamp))
    original_install = network.install_network_kernel
    extension = None

    def install(runner, arguments, config, original_args):
        nonlocal extension
        if getattr(original_args, 'workload_allocation', 'original') != 'original':
            raise ValueError('Permission experiments must not use day/night reallocation')
        if tuple(runner.FLEXIBLE_TASK_TYPES) != ('training', 'offline_inference'):
            raise ValueError('Unexpected workload types')
        save_original = original_install(runner, arguments, config, original_args)
        extension = Runtime(args.eligibility_profile, runner, original_args)
        extension.attach()
        # install_sm runs next inside the original entry point and captures the
        # extended rolling function. Its common LP therefore gets the same cap.
        def save():
            save_original()
            extension.save()
        return save

    network.install_network_kernel = install
    previous_argv = sys.argv
    sys.argv = [str(Path(network.__file__)), *remaining, '--network-mode', 'finite',
                '--methods', *args.methods, '--output-dir', str(child)]
    write_json(output / 'execution_phases.json', dict(methods=args.methods, argv=sys.argv,
               eligibility_profile=args.eligibility_profile, execution='shared_original_preprocessing',
               code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DIRECTORY.glob('*.py')}))
    print(f'[permission] {args.eligibility_profile}; log: {child / "console.log"}', flush=True)
    try:
        with (child / 'console.log').open('w', encoding='utf-8') as stream, redirect_stdout(stream), redirect_stderr(stream):
            network.main()
    finally:
        network.install_network_kernel = original_install
        sys.argv = previous_argv
    summaries = list(child.glob('Training_Migration_Annual_Summary_*.csv'))
    if len(summaries) != 1:
        raise RuntimeError('Missing/ambiguous original annual summary')
    with summaries[0].open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if len(rows) != 4 or {r['method'] for r in rows} != set(args.methods):
        raise RuntimeError('Incomplete original four-method summary')
    for row in rows:
        for key in ('solver_status', 'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2', 'transmission_carbon_tco2'):
            if not math.isfinite(float(row[key])):
                raise RuntimeError('Nonfinite/incomplete method result: ' + row['method'])
        if float(row['solver_status']) != 0:
            raise RuntimeError(f'Method {row["method"]} failed; inspect {child / "console.log"}')
        if not math.isclose(float(row['optimized_total_carbon_tco2']),
                            float(row['optimized_carbon_tco2']) + float(row['transmission_carbon_tco2']),
                            rel_tol=1e-10, abs_tol=1e-8):
            raise RuntimeError('DC and transmission carbon do not reconcile')
    if extension is None or extension.input_info is None or len(extension.type_rows) != 4 or any(
            r['status'] != 'completed' for r in extension.type_rows):
        raise RuntimeError('Eligibility audit did not complete for JSM and SM')
    with (output / 'Training_Migration_Annual_Summary_hourly.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('[permission] Four methods and eligibility checks completed.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
