"""Bounded experiment queue. Windows within an experiment are always sequential.

Admission checks are not an OS memory limit and cannot prevent every OOM.
Linux samples include solver descendants, rather than only launcher RSS.
"""
import csv
import json
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
from pathlib import Path
from time import monotonic

GIB = 2**30
POLL_SECONDS = 5


def is_global(job):
    return job['governance'] in ('global', 'global_transfer_with_safeguards')


def sample_resources(roots):
    proc = Path('/proc')
    result = dict(available_gib=None, swap_used_gib=None, jobs={})
    if not (proc / 'meminfo').is_file():
        return result
    info = {}
    for line in (proc / 'meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        info[key] = int(value.split()[0]) * 1024
    result.update(available_gib=info['MemAvailable'] / GIB,
                  swap_used_gib=(info['SwapTotal'] - info['SwapFree']) / GIB)
    entries = {}
    for directory in proc.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            values = {}
            for line in (directory / 'status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ('PPid', 'VmRSS', 'VmSwap'):
                    values[key] = int(value.split()[0])
            entries[int(directory.name)] = values
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    for pid, values in entries.items():
        ancestor, seen = pid, set()
        while ancestor and ancestor not in roots and ancestor not in seen:
            seen.add(ancestor)
            ancestor = entries.get(ancestor, {}).get('PPid', 0)
        if ancestor in roots:
            usage = result['jobs'].setdefault(roots[ancestor], dict(rss_gib=0., swap_gib=0.))
            usage['rss_gib'] += values.get('VmRSS', 0) * 1024 / GIB
            usage['swap_gib'] += values.get('VmSwap', 0) * 1024 / GIB
    return result


def admission_reason(job, active_jobs, allowances, sample, max_workers, max_global,
                     budget_gib, reserve_gib, swap_cooldown=False):
    if len(active_jobs) >= max_workers:
        return 'worker_limit'
    if max_global is not None and is_global(job) and sum(is_global(j) for j in active_jobs) >= max_global:
        return 'global_limit'
    projected = sum(allowances[j['job_id']] for j in [*active_jobs, job])
    if budget_gib is not None and projected > budget_gib:
        return 'planning_budget'
    if swap_cooldown:
        return 'recent_swap_growth'
    available = sample['available_gib']
    if available is not None:
        # Reserve memory that active models may not have allocated yet.
        pending_growth = sum(max(0., allowances[j['job_id']] -
            sample['jobs'].get(str(j['output']), {}).get('rss_gib', 0.)) for j in active_jobs)
        if available < reserve_gib + pending_growth + allowances[job['job_id']]:
            return 'available_memory'
    return None


def forced_kill(job, outcome):
    text = str(outcome.get('detail', ''))
    path = Path(job['output']) / 'console.log'
    if path.is_file():
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 4096))
            text += stream.read().decode('utf-8', errors='replace')
    return any(marker in text for marker in ('Process exit -9', 'Process exit 137'))


def run_queue(args, groups, fingerprint, processes, memory_plan, run_group, log, write_json,
              *, observed_class_peaks=None):
    pending, active, outcomes = list(groups), {}, {}
    base = {r['job_id']: r['planning_peak_gb'] * 1e9 / GIB for r in memory_plan['cases']}
    jobs = {j['job_id']: j for group in groups for j in group['jobs']}
    by_output = {str(j['output']): j for j in jobs.values()}
    peaks = {}
    class_peaks = observed_class_peaks if observed_class_peaks is not None else {}
    previous_swap, cooldown_until, last_sample, last_wait_log = None, 0., -1e9, -1e9
    minimum_available, halted = None, False
    sample = dict(available_gib=None, swap_used_gib=None, jobs={})
    budget_gib = None if args.memory_budget_gb is None else args.memory_budget_gb * 1e9 / GIB
    executor = ThreadPoolExecutor(max_workers=args.cpus)
    # One continuous CSV per invocation; retain earlier samples on resume.
    csv_path = args.out / 'resource_usage.csv'
    header = not csv_path.exists()
    try:
        with csv_path.open('a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['time', 'available_gib', 'swap_used_gib',
                'job_id', 'tree_rss_gib', 'tree_swap_gib'])
            if header:
                writer.writeheader()
            while pending or active:
                now = monotonic()
                if now - last_sample >= POLL_SECONDS:
                    sample = sample_resources(processes.roots())
                    available, swap = sample['available_gib'], sample['swap_used_gib']
                    if available is not None:
                        minimum_available = available if minimum_available is None else min(minimum_available, available)
                    if previous_swap is not None and swap is not None and swap - previous_swap > .015625:
                        cooldown_until = now + 60  # >16 MiB growth: defer new starts for a minute.
                    previous_swap, last_sample = swap, now
                    timestamp = datetime.now().isoformat(timespec='seconds')
                    usages = sample['jobs'] or {'': dict(rss_gib=None, swap_gib=None)}
                    for output, usage in usages.items():
                        job = by_output.get(output)
                        if job:
                            resident = usage['rss_gib'] + usage['swap_gib']
                            peaks[job['job_id']] = max(peaks.get(job['job_id'], 0.), resident)
                            class_peaks[job['governance']] = max(class_peaks.get(job['governance'], 0.), resident)
                        writer.writerow(dict(time=timestamp, available_gib=available, swap_used_gib=swap,
                            job_id=job['job_id'] if job else '', tree_rss_gib=usage['rss_gib'], tree_swap_gib=usage['swap_gib']))
                    stream.flush()
                    write_json(args.out / 'resource_peaks.json', dict(sample_interval_seconds=POLL_SECONDS,
                        sampled_tree_rss_plus_swap_peak_gib=peaks, minimum_available_gib=minimum_available,
                        observed_class_peak_gib=dict(class_peaks),
                        note='Sampled process-tree memory, not an exact peak; shared pages may be counted twice. '
                             'Admission checks cannot guarantee prevention of OOM.'))
                # Completed/failed cases are collected without cancelling other running cases.
                for future in list(active):
                    if not future.done():
                        continue
                    group = active.pop(future)
                    result = future.result()
                    outcomes.update(result)
                    for job in group['jobs']:
                        if result.get(job['job_id'], {}).get('status') == 'failed' and forced_kill(job, result[job['job_id']]):
                            halted = True
                            log('Forced kill detected: stop admitting new jobs; active jobs may finish. Check OOM/system logs.')
                    write_json(args.out / 'batch_status.json', outcomes)
                    log(f'Progress {len(outcomes)}/{len(jobs)}')
                allowances = {key: max(value, 1.25 * class_peaks.get(jobs[key]['governance'], 0.)) for key, value in base.items()}
                if halted:
                    for group in pending:
                        for job in group['jobs']:
                            outcomes[job['job_id']] = dict(status='not_started', detail='Admission stopped after a forced kill; resume with fewer workers after diagnosis.')
                    pending.clear()
                    write_json(args.out / 'batch_status.json', outcomes)
                reason = ''
                for group in list(pending):
                    job = group['jobs'][0]
                    active_jobs = [g['jobs'][0] for g in active.values()]
                    reason = admission_reason(job, active_jobs, allowances, sample, args.cpus,
                        args.max_global_jobs, budget_gib, args.memory_reserve_gib, now < cooldown_until)
                    if reason:
                        continue
                    active[executor.submit(run_group, args, group, fingerprint, processes)] = group
                    pending.remove(group)
                write_json(args.out / 'queue_status.json', dict(
                    running=[g['group_id'] for g in active.values()], pending=[g['group_id'] for g in pending],
                    admission_halted=halted, available_gib=sample['available_gib'], wait_reason=reason,
                    memory_guard_available=sample['available_gib'] is not None))
                if pending and now - last_wait_log >= 60:
                    log(f'Queue: {len(active)} active, {len(pending)} waiting; reason={reason}; '
                        f'available={sample["available_gib"]} GiB')
                    last_wait_log = now
                if active:
                    wait(active, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
                elif pending:
                    # Raises on Ctrl-C/SIGTERM; no busy loop while other workloads occupy RAM.
                    import time
                    time.sleep(POLL_SECONDS)
    finally:
        # On interruption terminate children before waiting for the worker threads.
        processes.stop()
        executor.shutdown(wait=True, cancel_futures=True)
    return outcomes
