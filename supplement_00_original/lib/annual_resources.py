"""Transparent model-size and memory budgets, not measured peak-RAM claims."""
import csv
import json
import math
from pathlib import Path
import _bootstrap


def write_memory_plan(args, jobs):
    config = json.loads(args.network_config.read_text(encoding='utf-8'))
    lag = max(max(row) for row in config['rtt_ms']) / 7200000.
    horizon = args.max_intervals
    # Only the current source window has variables. Its execution tail is not new arrivals.
    rows = []
    for job in jobs:
        window = job.get('window', args.commit_hours)
        delays = (job.get('training_delay', 24), job.get('offline_delay', 6))
        slots = max(sum(sum(min(delay + 1, horizon - t)
                           for t in range(begin, min(horizon, begin + window)))
                       for delay in delays)
                    for begin in range(0, horizon, window))
        alpha, beta = job.get('alpha', args.input_factor), job.get('beta', args.bandwidth_factor)
        rate = min(config['reference_gb_per_hour_per_installed_gpu'].values()) * beta
        duration = max(config['q_rx_gb_per_gpu_eq_h'].values()) * alpha / rate
        max_coefficients = 4 + math.ceil(duration) + math.ceil(duration + lag)
        path = _bootstrap.PROJECT / 'dataset/Azure' / ('azure_' + job['governance'] + '.csv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            table = list(csv.reader(stream))[1:]
        pairs = sum(float(value) < 1e8 for row in table for value in row[1:])
        upper = pairs * slots
        # Candidates + counts/pointers + two inequality value arrays sharing indices,
        # equality CSC + solution vectors. HiGHS/internal conversion storage is extra.
        arrays_gb = upper * (56 + 8 + 4 + 8 + 4 + 20 * max_coefficients + 16 + 16) / 1e9
        # Increased allowance after the uncalibrated 3x annual estimate proved optimistic.
        # Includes a fixed 4 GiB per process for inputs, reports, and rolling state.
        rows.append(dict(job_id=job['job_id'], governance=job['governance'], alpha=alpha, beta=beta, candidate_upper_bound=upper,
                         array_budget_gb=arrays_gb, planning_peak_gb=8 * arrays_gb + 4 * 2**30 / 1e9))
    simultaneous, global_count = [], 0
    for row in sorted(rows, key=lambda r: r['planning_peak_gb'], reverse=True):
        if len(simultaneous) >= args.cpus:
            break
        if row['governance'] in ('global', 'global_transfer_with_safeguards'):
            if args.max_global_jobs is not None and global_count >= args.max_global_jobs:
                continue
            global_count += 1
        simultaneous.append(row['planning_peak_gb'])
    total = sum(simultaneous)
    report = dict(hours=horizon, commit_hours=args.commit_hours,
        planning_windows=math.ceil(horizon / args.commit_hours),
        concurrent_jobs=len(simultaneous), max_global_jobs=args.max_global_jobs, cases=rows,
        aggregate_planning_peak_gb=total, bytes_per_gb=10**9, measured=False,
        explanation='All source groups active; conservative per-column coefficient count. '
                    '8x array budget plus 4 GiB per process is an uncalibrated engineering allowance, NOT a guaranteed upper bound. '
                    'Actual peak depends on presolve, basis factorization and solver version.',
        memory_budget_gb=args.memory_budget_gb)
    (args.out / 'memory_estimate.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Memory planning allowance for {len(simultaneous)} concurrent jobs: {total:.1f} GB '
          '(estimate, not measured; see memory_estimate.json)', flush=True)
    if args.memory_budget_gb is not None and any(r['planning_peak_gb'] > args.memory_budget_gb for r in rows):
        raise RuntimeError('A single experiment allowance exceeds --memory-budget-gb; no solve was started.')
    if args.memory_budget_gb is not None and total > args.memory_budget_gb:
        print('The queue will admit fewer simultaneous jobs to respect the planning budget.', flush=True)
    return report
