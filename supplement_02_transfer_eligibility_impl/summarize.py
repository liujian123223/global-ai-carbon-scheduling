"""Combine only completed runs; preserve partial evidence without claiming completion."""
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def summarize(root, jobs):
    from runtime import write_csv, write_json
    rows, type_rows, inputs, statuses = [], [], [], []
    for job in jobs:
        output = Path(job['output'])
        summary = output / 'Training_Migration_Annual_Summary_hourly.csv'
        info_path = output / 'all_methods/Eligibility_Input.json'
        complete = output / 'completed.json'
        if not complete.is_file() or not summary.is_file() or not info_path.is_file():
            statuses.append(dict(case=job['run_id'], status='incomplete'))
            continue
        import hashlib
        completion = json.loads(complete.read_text(encoding='utf-8'))
        if hashlib.sha256(summary.read_bytes()).hexdigest() != completion['summary_sha256']:
            raise RuntimeError('Completed summary changed: ' + str(summary))
        info = json.loads(info_path.read_text(encoding='utf-8'))
        context = dict(case=job['run_id'], eligibility_profile=job['eligibility_profile'], governance=job['governance'])
        for row in read_csv(summary):
            rows.append(dict(row, **context))
        for row in read_csv(output / 'all_methods/Eligibility_Method_Type_Summary.csv'):
            type_rows.append(dict(row, **context))
        inputs.append(dict(**context, data=info))
        statuses.append(dict(case=job['run_id'], status='completed'))
    checks = []
    for governance in sorted({j['governance'] for j in jobs}):
        selected = [r for r in inputs if r['governance'] == governance]
        if selected:
            hashes = selected[0]['data']['input_sha256']
            if any(r['data']['input_sha256'] != hashes for r in selected):
                raise RuntimeError('Annual inputs changed across eligibility settings: ' + governance)
            for method in ('local_time_shift_lp', 'local_immediate_training_overflow_constrained'):
                results = [r for r in rows if r['governance'] == governance and r['method'] == method]
                for key in ('baseline_carbon_tco2', 'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2'):
                    if not results or key not in results[0]:
                        continue
                    values = [float(r[key]) for r in results]
                    passed = all(math.isclose(v, values[0], rel_tol=1e-10, abs_tol=1e-6) for v in values)
                    checks.append(dict(governance=governance, method=method, metric=key,
                                       cases=len(values), max_absolute_difference=max(values) - min(values), passed=passed))
    write_csv(root / 'Permission_All_Methods.csv', rows)
    write_csv(root / 'Permission_Migration_By_Type.csv', type_rows)
    write_csv(root / 'Permission_Local_Method_Check.csv', checks)
    write_json(root / 'Permission_Batch_Audit.json', dict(cases=statuses,
               all_cases_completed=all(r['status'] == 'completed' for r in statuses),
               local_method_checks_passed=all(r['passed'] for r in checks),
               original_180_results_not_loaded=True, completed_inputs=inputs))
    if any(not r['passed'] for r in checks):
        raise RuntimeError('LI/TM consistency check failed; retain all outputs for inspection')


if __name__ == '__main__':
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'main_180/lib'))
    import _bootstrap
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.out / 'plan.json').read_text(encoding='utf-8'))
    summarize(args.out, plan['cases'])
