"""Opt-in numerical recovery for one failed alpha-beta annual configuration.

The existing entry points and kernels are unchanged. All model inputs, matrices,
objectives and validation checks remain those of the original alpha-beta runner.
Only an unsuccessful HiGHS status 4 activates the fixed recovery sequence.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import experiments as experiment

CASE = '2030_high_efficiency_cp_trusted'
JOB = 'alpha_0.1_beta_0.5/' + CASE
PROTOCOL = 'status4_only_same_LP_ds_no_presolve_then_ipm_v1'
DEFAULT_OUT = experiment.PROJECT / 'results/JS_network_carbon_timezone_supplement/alpha_beta2030_cp_v1'


def provenance():
    return dict(protocol=PROTOCOL, target_job=JOB,
        trigger='unsuccessful scipy linprog status == 4 only',
        order=['original solver and options', 'highs-ds with presolve=False',
               'highs-ipm with presolve=False and ipm_optimality_tolerance<=1e-9'],
        acceptance='first successful solve; all original subsequent checks retained',
        scope='same rule for JSM and SM common network LP; TM and LI unchanged',
        files={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(HERE.iterdir()) if p.suffix in ('.py', '.sh')})


class Recovery:
    def __init__(self, linprog, log_path=None):
        self.original = linprog
        self.log_path = Path(log_path) if log_path else None
        self.calls = self.retries = self.triggered = self.accepted = 0
        self.context = {}
        self.last = dict(retries=0, method='not_called')

    def emit(self, record):
        if self.log_path:
            with self.log_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')

    def __call__(self, *args, **kwargs):
        self.calls += 1
        original_options = dict(kwargs.get('options') or {})
        attempts = [(kwargs.get('method', 'highs'), original_options)]
        ds_options = dict(original_options, presolve=False)
        ipm_options = dict(ds_options)
        ipm_options['ipm_optimality_tolerance'] = min(
            float(ipm_options.get('ipm_optimality_tolerance', 1e-9)), 1e-9)
        attempts.extend([('highs-ds', ds_options), ('highs-ipm', ipm_options)])
        history = []
        for number, (method, options) in enumerate(attempts):
            call = dict(kwargs, method=method, options=options)
            started = perf_counter()
            result = self.original(*args, **call)
            elapsed = perf_counter() - started
            self.last = dict(retries=number, method=method)
            record = dict(lp_call=self.calls, **self.context, attempt=number,
                          method=method, options=options, status=int(result.status),
                          success=bool(result.success), message=str(result.message),
                          wall_seconds=elapsed)
            history.append(record)
            if number:
                self.retries += 1
            # Infeasibility, unboundedness, limits and exceptions do not trigger
            # this mechanism. Feasible-but-invalid results fail original checks.
            if result.success or int(result.status) != 4:
                break
            if number == 0:
                self.triggered += 1
            if number < 2:
                print(f'[numeric-recovery] {self.context}: status=4; '
                      f'trying {attempts[number + 1][0]} without presolve', flush=True)
        if len(history) > 1 or not result.success:
            for record in history:
                self.emit(record)
        return result


def install_recovery(log_path=None):
    kernel = experiment.network_lp
    original_solve = kernel.solve_network_window
    recovery = Recovery(kernel.linprog, log_path)
    counts = Counter()

    def checked_window(*args, **kwargs):
        policy = kwargs.get('policy', 'joint')
        index = counts[policy]
        counts[policy] += 1
        recovery.context = dict(execution_policy=policy, policy_solve_index=index)
        recovery.last = dict(retries=0, method='not_called')
        result = original_solve(*args, **kwargs)
        if recovery.last['retries']:
            recovery.accepted += 1
        result['info'].update(numerical_recovery_protocol=PROTOCOL,
                             numerical_retries=recovery.last['retries'],
                             numerical_method_used=recovery.last['method'])
        return result

    kernel.linprog = recovery
    kernel.solve_network_window = checked_window
    experiment.network.solve_network_window = checked_window
    experiment.network_sm.solve_network_window = checked_window
    return recovery


def worker(job_file):
    job = json.loads(Path(job_file).read_text(encoding='utf-8'))
    if job['spec']['job_id'] != JOB:
        raise ValueError('This entry only repairs ' + JOB)
    output = Path(job['output']) / 'all_methods'
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / 'Network_Solver_Recovery.jsonl'
    # A fresh worker is a fresh annual attempt; interrupted previous attempts
    # retain their JSONL evidence with an explicit numbered suffix.
    if log_path.exists():
        number = 1
        while log_path.with_name(f'Network_Solver_Recovery.previous_{number}.jsonl').exists():
            number += 1
        log_path.rename(log_path.with_name(f'Network_Solver_Recovery.previous_{number}.jsonl'))
    recovery = install_recovery(log_path)
    success = False
    experiment.batch.write_json(output / 'Numerical_Recovery_Protocol.json', provenance())
    try:
        experiment.worker(job_file)
        success = True
    finally:
        summary = dict(**provenance(), annual_completed=success,
                       lp_calls=recovery.calls, triggered_calls=recovery.triggered,
                       extra_solver_attempts=recovery.retries,
                       recovered_windows_passing_kernel_checks=recovery.accepted,
                       timing='original scheduling/solver timers include retry attempts')
        experiment.batch.write_json(output / 'Numerical_Recovery_Summary.json', summary)
        manifest_path = output / 'network_run_manifest.json'
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            manifest.update(solver_retries=recovery.retries,
                            numerical_recovery=summary,
                            failure_policy='status4_numerical_recovery_then_original_validation; no_schedule_fallback')
            experiment.batch.write_json(manifest_path, manifest)


def main(argv=None):
    original_parse = experiment.parse_args
    original_job = experiment.make_job
    original_fingerprint = experiment.batch.input_fingerprint

    def parse(options=None):
        parsed, specs = original_parse(options)
        if len(specs) != 1 or specs[0]['job_id'] != JOB:
            raise ValueError('This entry only repairs ' + JOB)
        return parsed, specs

    def make_job(*args, **kwargs):
        result = original_job(*args, **kwargs)
        job = result[2]
        job['argv'][5] = str(Path(__file__).resolve())
        job_file = Path(job['argv'][job['argv'].index('--job-file') + 1])
        experiment.batch.write_json(job_file, job)
        return result

    def fingerprint(*args, **kwargs):
        result = original_fingerprint(*args, **kwargs)
        result['numerical_recovery'] = provenance()
        return result

    experiment.parse_args = parse
    experiment.make_job = make_job
    experiment.batch.input_fingerprint = fingerprint
    defaults = ['--alphas', '0.1', '--betas', '0.5', '--case-ids', CASE,
                '--workers', '1', '--out', str(DEFAULT_OUT)]
    return experiment.main(defaults + list(sys.argv[1:] if argv is None else argv))


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1 and sys.argv[1] == 'worker':
            parser = argparse.ArgumentParser()
            parser.add_argument('worker')
            parser.add_argument('--job-file', required=True)
            worker(parser.parse_args().job_file)
        else:
            sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; verified completed results remain reusable.', file=sys.stderr)
        sys.exit(130)
