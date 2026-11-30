"""Read-only scan of a stopped day/night batch; preserve verified completed cases."""
import csv
import hashlib
import json
import math
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _argument(argv, flag):
    if argv.count(flag) != 1:
        raise ValueError(f'Previous plan must contain exactly one {flag}')
    return argv[argv.index(flag) + 1]


def _completed_reason(directory, job, methods):
    """Missing, partial, inconsistent, or corrupted results must be rerun."""
    if not (directory / 'completed.json').is_file():
        return False, 'missing_completion_record'
    try:
        done = _read(directory / 'completed.json')
        command = _read(directory / 'command.json')
        if not done.get('signature') or done['signature'] != command.get('signature'):
            return False, 'completion_signature_mismatch'
        if command.get('argv') != job['argv']:
            return False, 'command_does_not_match_previous_plan'
        name = done['summary_file']
        if name != 'Training_Migration_Annual_Summary_hourly.csv':
            return False, 'unexpected_summary_filename'
        summary = directory / name
        if not summary.is_file() or _sha(summary) != done['summary_sha256']:
            return False, 'summary_missing_or_hash_mismatch'
        with summary.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 4 or {row['method'] for row in rows} != set(methods):
            return False, 'incomplete_method_set'
        for row in rows:
            if (float(row['solver_status']) != 0 or int(row['year']) != job['year']
                    or row['scenario'] != job['scenario']
                    or row['transmission_policy'] != job['governance']):
                return False, 'failed_method_or_wrong_scenario'
            fields = ('optimized_carbon_tco2', 'transmission_carbon_tco2',
                      'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2')
            if any(not math.isfinite(float(row[k])) for k in fields):
                return False, 'nonfinite_carbon_results'
            if not math.isclose(float(row['optimized_total_carbon_tco2']),
                    float(row['optimized_carbon_tco2']) + float(row['transmission_carbon_tco2']),
                    rel_tol=1e-10, abs_tol=1e-8):
                return False, 'carbon_accounting_mismatch'
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        return False, 'unreadable_or_incomplete_result'
    return True, 'verified_completion'


def scan_previous(root, output, expected_cases, methods):
    root, output = Path(root).expanduser().resolve(), Path(output).expanduser().resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError('Use --out in a separate directory outside the previous result directory')
    if (root / '.batch.lock').exists():
        raise ValueError(f'Previous batch is still locked: {root / ".batch.lock"}. '
                         'Wait for it to finish; no lock or result has been removed.')
    if (output / '.batch.lock').exists():
        raise ValueError(f'Retry output is already locked: {output / ".batch.lock"}')
    plan = _read(root / 'plan.json')
    if (plan.get('suite') != 'daynight2030' or plan.get('hours') != 8760
            or set(plan.get('methods', [])) != {'JSM', 'SM', 'TM', 'LI'}
            or plan.get('commit_hours') != 24 or not plan.get('cases')):
        raise ValueError('Expected a completed/stopped annual daynight2030 batch plan')
    lookup = {case['run_id']: case for case in expected_cases}
    seen, records, saved_inputs = set(), [], None
    for job in plan['cases']:
        run_id = job['run_id']
        if run_id not in lookup or run_id in seen:
            raise ValueError('Unknown or duplicated case in previous plan: ' + run_id)
        seen.add(run_id)
        if any(job.get(k) != v for k, v in lookup[run_id].items()):
            raise ValueError('Previous case settings do not match the original day/night grid: ' + run_id)
        job_id = run_id + '/on/light'
        if job.get('job_id') != job_id or job.get('alpha') != .1 or job.get('beta') != 1.:
            raise ValueError('Previous case has unexpected network settings: ' + run_id)
        directory = root / 'cases' / run_id / 'on' / 'light'
        if (directory / '.batch.lock').exists():
            raise ValueError(f'Previous case is still locked: {directory}. Wait for all workers to stop.')
        argv = job['argv']
        inputs = {flag: _argument(argv, flag) for flag in
            ('--workload-path', '--hourly-carbon-dir', '--network-config',
             '--timezone-config', '--transmission-carbon-config')}
        cache_flags = [flag for flag in ('--legacy-workload-cache', '--compact-profiles') if flag in argv]
        if len(cache_flags) != 1:
            raise ValueError('Previous plan must identify exactly one existing cache source')
        inputs[cache_flags[0]] = _argument(argv, cache_flags[0])
        if saved_inputs is not None and inputs != saved_inputs:
            raise ValueError('Previous cases used inconsistent data/configuration paths')
        saved_inputs = inputs
        passed, reason = _completed_reason(directory, job, methods)
        records.append(dict(run_id=run_id, previous_output=str(directory),
                            preserve=passed, reason=reason))
    selected = [row['run_id'] for row in records if not row['preserve']]
    return dict(previous_result_root=str(root), previous_plan_sha256=_sha(root / 'plan.json'),
                retry_output_root=str(output), planned_cases=len(records),
                preserved_completed_cases=len(records)-len(selected), retry_cases=len(selected),
                selected_case_ids=selected, cases=records, saved_inputs=saved_inputs,
                selection_rule='rerun_every_case_without_verified_four_method_completion',
                previous_results_modified=False)
