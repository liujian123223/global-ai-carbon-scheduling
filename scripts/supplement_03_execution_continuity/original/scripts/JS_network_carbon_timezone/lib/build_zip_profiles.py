"""Build original workload profiles directly from local Alibaba ZIPs, resumably.

All scientific aggregation is delegated to the original carbon-reference runner.
Only the input reading changes; hourly checkpoints avoid restarting a 185-day scan.
"""
import _bootstrap
import argparse
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from trace_io import LocalReader, StoredMember
from project_adapter import load_runner
from existing_cache import DEFAULT_WORKLOAD_PATH


def local_entries(path):
    entries = {}
    if path.is_dir():
        for source in sorted(path.rglob('*.parquet')):
            match = re.search(r'day=(\d+)/hour=(\d+)/.*\.parquet$', source.as_posix())
            if match:
                key = tuple(map(int, match.groups()))
                entries.setdefault(key, {'paths': []})['paths'].append(str(source))
        if not entries:
            raise ValueError(f'No hourly Parquet partitions in {path}')
        return entries
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            match = re.search(r'day=(\d+)/hour=(\d+)/.*\.parquet$', info.filename)
            if not match:
                continue
            key = tuple(map(int, match.groups()))
            if key in entries:
                raise ValueError(f'Multiple shards at {key}; do not silently omit data')
            entries[key] = dict(name=info.filename, offset=info.header_offset,
                                uncompressed_bytes=info.file_size, compression=info.compress_type,
                                crc32=info.CRC)
    return entries


def read_member(path, entry, columns):
    if path.is_dir():
        return pd.concat([pd.read_parquet(p, columns=list(columns)) for p in entry['paths']], ignore_index=True)
    with LocalReader(path) as stream:
        member = StoredMember(stream, entry)
        return pq.ParquetFile(member).read(columns=list(columns), use_threads=False).to_pandas()


def worker_config(runner, offline=False):
    opt = runner.opt
    config = opt.Alibaba2026TraceConfig()
    aliases = dict(opt._PUBLIC_TASK_TYPE_ALIASES)
    if offline:
        aliases.update(inference='unclassified', online_inference='unclassified', offline_inference='inference')
    return dict(task_types=tuple(opt.TASK_TYPES), resources=tuple(opt.RESOURCES), task_aliases=aliases,
                id_by_type={name: i for i, name in enumerate(opt.TASK_TYPES)},
                unclassified_id=opt.TASK_TYPES.index('unclassified'), active_states=config.active_states,
                include_zero_gpu_pods=config.include_zero_gpu_pods, cap_gpu_sm_by_request=config.cap_gpu_sm_by_request,
                paper_start_day=opt.ALIBABA_2026_JOB_TYPE_START_DAY,
                paper_end_day=opt.ALIBABA_2026_JOB_TYPE_END_DAY, pod_columns=opt.POD_PROFILE_COLUMNS)


def build(args):
    runner = load_runner()
    opt = runner.opt
    args.local_root = args.local_root.resolve()
    if not (args.local_root / 'asi_opensource_pod_hourly.zip').is_file() and not (args.local_root / 'asi_opensource_pod_hourly').is_dir():
        if (args.local_root / 'data').is_dir():
            args.local_root = args.local_root / 'data'
    paths = {key: args.local_root / f'asi_opensource_{key}_hourly.zip' for key in ('pod', 'server')}
    for key, path in list(paths.items()):
        if not path.is_file():
            paths[key] = args.local_root / f'asi_opensource_{key}_hourly'
        if not paths[key].exists():
            raise FileNotFoundError(f'Missing {key} trace under {args.local_root}; provide the ZIP directory or the parent of extracted hourly tables')
    indexes = {key: local_entries(path) for key, path in paths.items()}
    expected = {(day, hour) for day in range(args.day_start, args.day_end + 1) for hour in range(24)}
    for table, index in indexes.items():
        missing = sorted(expected - set(index))
        if missing:
            raise ValueError(f'{table}: missing {len(missing)} hourly partitions; first missing: {missing[:5]}')
    code_path = Path(runner.__file__)
    source_identity = {}
    for key, path in paths.items():
        if path.is_file():
            source_identity[str(path)] = path.stat().st_size
        else:
            parts = [(p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns)
                     for entry in indexes[key].values() for p in entry['paths']]
            source_identity[str(path)] = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    identity = dict(version=1, runner_sha256=hashlib.sha256(code_path.read_bytes()).hexdigest(),
                    archives=source_identity)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoints = args.out / 'hourly_checkpoints'
    checkpoints.mkdir(exist_ok=True)
    manifest = checkpoints / 'identity.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity and any(checkpoints.glob('*.npz')):
        raise ValueError('Input/code identity changed; use a new output directory')
    manifest.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    records = []
    for day in range(args.day_start, args.day_end + 1):
        for hour in range(24):
            key = (day, hour)
            checkpoint = checkpoints / f'day{day}_hour{hour:02d}.npz'
            if not checkpoint.exists():
                frame = read_member(paths['pod'], indexes['pod'][key], opt.POD_PROFILE_COLUMNS)
                runner._initialize_827_cache_worker(worker_config(runner))
                main = runner._process_827_pod_partition((day, hour, None), dataframe=frame)
                runner._initialize_827_cache_worker(worker_config(runner, offline=True))
                offline = runner._process_827_pod_partition((day, hour, None), dataframe=frame)
                server = read_member(paths['server'], indexes['server'][key], opt.SERVER_PROFILE_COLUMNS)
                capacity = [float(pd.to_numeric(server[c], errors='coerce').clip(lower=0).sum())
                            for c in ('cpu_capacity_cores', 'gpu_count')]
                temporary = checkpoint.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, main_load=main[1], offline_load=offline[1],
                                    counts=main[2], used_gpu=main[3], gpu_memory=main[4], paper_gpu=main[5],
                                    offline_counts=offline[2], inventory=capacity)
                temporary.replace(checkpoint)
            with np.load(checkpoint, allow_pickle=False) as cache:
                records.append({k: cache[k].copy() for k in cache.files})
            if hour % 6 == 0 or hour == 23:
                print(f'Profile ready: day {day}, hour {hour:02d}; {len(records)} hours', flush=True)
    load = np.stack([r['main_load'] for r in records], axis=2)
    offline = np.stack([r['offline_load'] for r in records], axis=2)
    np.testing.assert_allclose(load.sum(axis=0), offline.sum(axis=0), rtol=1e-10, atol=1e-8)
    inventory = np.stack([r['inventory'] for r in records], axis=1)
    capacity = np.ones(len(opt.RESOURCES))
    for column, name in enumerate(('cpu', 'gpu')):
        valid = inventory[column][np.isfinite(inventory[column]) & (inventory[column] > 0)]
        if not len(valid):
            raise ValueError('Missing positive server inventory')
        capacity[opt.RESOURCES.index(name)] = np.quantile(valid, args.capacity_quantile)
    memory = load.sum(axis=0)[opt.RESOURCES.index('memory')]
    valid = memory[np.isfinite(memory) & (memory > 0)]
    capacity[opt.RESOURCES.index('memory')] = np.quantile(valid, args.capacity_quantile) if len(valid) else 1
    np.savez_compressed(args.out / 'workload_profiles.npz', load=load, offline_load=offline, trace_capacity=capacity,
                        task_counts=np.sum([r['counts'] for r in records], axis=0),
                        offline_counts=np.sum([r['offline_counts'] for r in records], axis=0),
                        used_gpu=np.sum([r['used_gpu'] for r in records], axis=0),
                        gpu_memory=np.sum([r['gpu_memory'] for r in records], axis=0),
                        paper_gpu=np.sum([r['paper_gpu'] for r in records], axis=0))
    metadata = dict(identity, day_start=args.day_start, day_end=args.day_end, hours=load.shape[2],
                    capacity_quantile=args.capacity_quantile, full_paper_trace=args.day_start == 0 and args.day_end == 184,
                    task_types=list(opt.TASK_TYPES), resources=list(opt.RESOURCES),
                    original_source_read_only=True, subset_profiles_are_pilots_only=True)
    (args.out / 'profile_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved {args.out / "workload_profiles.npz"}', flush=True)


def load_profiles(folder, runner, allow_subset=False):
    metadata = json.loads((folder / 'profile_metadata.json').read_text(encoding='utf-8'))
    if not metadata['full_paper_trace'] and not allow_subset:
        raise ValueError('Subset trace requires --allow-subset-profile; it cannot reproduce the paper annual workload')
    data = np.load(folder / 'workload_profiles.npz', allow_pickle=False)
    def make(offline):
        load = data['offline_load' if offline else 'load']
        counts = data['offline_counts' if offline else 'task_counts']
        summaries = []
        for task, name in enumerate(runner.opt.TASK_TYPES):
            summaries.append(dict(task_type=name, is_classified=name != 'unclassified',
                pod_hour_rows=int(counts[task]), source_used_gpu_hours=(float(data['used_gpu'][task]) if not offline else np.nan),
                cpu_core_hours=float(load[task, 0].sum()), gpu_sm_equivalent_hours=float(load[task, 1].sum()),
                memory_proxy_hours=float(load[task, 2].sum())))
        return runner.opt.WorkloadProfile(interval_index=pd.date_range('2001-01-01', periods=load.shape[2], freq='h', tz='UTC'),
            interval_hours=1.0, load=load, trace_capacity=data['trace_capacity'], task_counts=counts,
            task_type_summary=pd.DataFrame(summaries), relative_time=True,
            trace_capacity_source=('server_inventory_quantile', 'server_inventory_quantile',
                                   'cpu_weighted_memory_util_proxy', 'not_observed_idle_only'))
    profiles = make(False), make(True)
    runner._validate_direct_offline_profile(*profiles)
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-root', type=Path, default=os.environ.get('WORKLOAD_PATH', DEFAULT_WORKLOAD_PATH))
    parser.add_argument('--out', type=Path, default=_bootstrap.PROJECT / 'results/network_delay/workload_profiles')
    parser.add_argument('--day-start', type=int, default=0)
    parser.add_argument('--day-end', type=int, default=184)
    parser.add_argument('--capacity-quantile', type=float, default=0.96)
    args = parser.parse_args()
    if not 0 <= args.day_start <= args.day_end <= 184 or not 0 < args.capacity_quantile <= 1:
        parser.error('Invalid day range or capacity quantile')
    build(args)


if __name__ == '__main__':
    main()
