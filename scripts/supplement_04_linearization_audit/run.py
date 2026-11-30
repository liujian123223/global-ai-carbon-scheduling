"""R6-2: three representative cases by default, optional full 2030 grid."""
import argparse
import os
from pathlib import Path
import signal
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT/'scripts/supplement_00_original/lib'))
import run_batch as batch
from accounting import VERSION


def select_cases(scope):
    return [c for c in batch.build_cases('full') if c['year'] == 2030 and
            (scope == 'all36' or (c['scenario'] == 'Base' and c['policy'] == 'CP'))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=['base3', 'all36'], default='base3')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--profiles', type=Path)
    source.add_argument('--workload-cache-dir', type=Path)
    p.add_argument('--workload-path', default=os.environ.get('ALIBABA_ROOT', '/home/buhan/Datasets/cluster-trace-gpu-v2026'))
    p.add_argument('--carbon-dir', type=Path, default=os.environ.get('HOURLY_CARBON_ROOT', '/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ'))
    p.add_argument('--out', type=Path, default=os.environ.get('LINEARIZATION_OUT'))
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--memory-budget-gb', type=float, default=200.)
    p.add_argument('--memory-reserve-gib', type=float, default=48.)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--summarize-only', action='store_true')
    p.add_argument('--reference-results', type=Path, help='Optional unpacked original 180-case results, read only')
    o = p.parse_args(argv)
    if not 1 <= o.workers <= 20:
        p.error('--workers must be 1..20')
    o.out = o.out or PROJECT/f'results/revision_04_linearization_{o.scope}'
    if o.summarize_only:
        from summarize import summarize
        return summarize(o.out, o.reference_results)
    if not o.profiles and not o.workload_cache_dir:
        o.workload_cache_dir = Path(os.environ.get('WORKLOAD_CACHE_DIR', '/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache'))
    command = ['--suite', 'full', '--resume', '--cpus', str(o.workers),
               '--max-global-jobs', str(o.workers), '--out', str(o.out),
               '--carbon-dir', str(o.carbon_dir), '--workload-path', o.workload_path,
               '--memory-budget-gb', str(o.memory_budget_gb), '--memory-reserve-gib', str(o.memory_reserve_gib)]
    for key in ('profiles', 'workload_cache_dir'):
        if getattr(o, key): command += ['--'+key.replace('_','-'), str(getattr(o,key))]
    if o.dry_run: command.append('--dry-run')
    a = batch.parse_args(command)
    a.suite = 'linearization2030'
    cases = select_cases(o.scope)
    with batch.output_lock(a.out):
        profile_args, files = batch.profile_inputs(a)
        batch.RUNNER = HERE/'worker.py'
        jobs = batch.build_jobs(a, cases, profile_args)
        groups = batch.build_groups(jobs)
        batch.write_plan(a, cases, jobs)
        batch.write_json(a.out/'linearization_design.json', dict(protocol=VERSION, scope=o.scope,
            cases=len(cases), method_runs=len(cases)*4, days=365, countries=24,
            optimization_changed=False, input_cache_only=True,
            purpose='Same schedule: frozen LP estimate versus original full-power recalculation'))
        from annual_resources import write_memory_plan
        memory = write_memory_plan(a, jobs)
        batch.log(f'Linearization audit: {len(cases)} cases; four original methods per case; up to {o.workers} workers.')
        if o.dry_run: return 0
        fingerprint = batch.input_fingerprint(a, cases, files)
        fingerprint['files'].update({str(f):batch.sha256(f) for f in HERE.iterdir() if f.suffix in ('.py','.sh')})
        fingerprint['linearization_protocol'] = VERSION
        batch.write_json(a.out/'input_manifest.json', fingerprint)
        from terminals import prepare
        prepare(a,jobs,fingerprint)
        if o.prepare_only:
            batch.log('Prepared per-case terminal scripts. No solver started.')
            return 0
        processes = batch.Processes()
        def interrupted(signum, frame): raise KeyboardInterrupt
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            from resource_queue import run_queue
            outcomes = run_queue(a, groups, fingerprint, processes, memory, batch.run_group, batch.log, batch.write_json)
        finally:
            processes.stop()
            signal.signal(signal.SIGTERM, previous)
        from summarize import summarize
        code = summarize(a.out, o.reference_results)
        return max(code, int(any(r['status'] not in ('completed','skipped') for r in outcomes.values())))


if __name__ == '__main__':
    sys.exit(main())
