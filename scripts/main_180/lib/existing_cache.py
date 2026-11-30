"""Read the original paired workload caches without accessing raw trace files."""
import _bootstrap
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_WORKLOAD_PATH = os.environ.get('WORKLOAD_PATH', str(_bootstrap.PROJECT / 'data/external/alibaba'))


def normalize_source(path):
    # Compare stored source identities without resolving or opening a Linux path on Windows.
    return str(path).replace('\\', '/').rstrip('/')


def default_cache_locations():
    configured = os.environ.get('WORKLOAD_CACHE_DIR')
    if configured:
        return [Path(configured)]
    return [_bootstrap.PROJECT / 'data/external/workload_cache']


def load_existing_profiles(location, runner, workload_path=DEFAULT_WORKLOAD_PATH, capacity_quantile=.96):
    """Accept only complete, compatible, paired user-owned caches from the original runner.

    ``location`` may be the cache directory or a specific main-cache PKL file.
    A missing/incompatible cache raises; this function never rebuilds from raw data.
    """
    location = Path(location).resolve()
    candidates = [location] if location.is_file() else sorted(location.glob('workload_profile_*.pkl'))
    valid, rejected = [], []
    opt = runner.opt
    expected_config = opt._trace_config_cache_dict(opt.Alibaba2026TraceConfig())
    for main_path in candidates:
        offline_path = main_path.parent / runner.DIRECT_OFFLINE_CACHE_SUBDIR / main_path.name
        try:
            with main_path.open('rb') as stream:
                main = pickle.load(stream)
            with offline_path.open('rb') as stream:
                offline = pickle.load(stream)
            if not isinstance(main, dict) or not isinstance(offline, dict):
                raise ValueError('Not an original profile-cache dictionary')
            key = main.get('cache_key', {})
            if key != offline.get('cache_key'):
                raise ValueError('Main/offline cache settings differ')
            expected = dict(version=opt.WORKLOAD_PROFILE_CACHE_VERSION, kind='workload_profile',
                            task_types=list(opt.TASK_TYPES), resources=list(opt.RESOURCES),
                            trace_config=expected_config)
            for field, value in expected.items():
                if key.get(field) != value:
                    raise ValueError(f'Incompatible cache setting: {field}')
            if normalize_source(key.get('workload_root', '')) != normalize_source(workload_path):
                raise ValueError('Cached Alibaba source path differs from --workload-path')
            if not np.isclose(key.get('capacity_quantile', -1), capacity_quantile, rtol=0, atol=1e-12):
                raise ValueError('Cached capacity quantile differs from requested setting')
            if main_path.name != f'workload_profile_{opt._cache_digest(key)[:20]}.pkl':
                raise ValueError('Cache filename does not match its settings hash')
            profiles = tuple(opt._profile_from_cache_payload(payload) for payload in (main, offline))
            for profile in profiles:
                shape = (len(opt.TASK_TYPES), len(opt.RESOURCES), 4440)
                if profile.load.shape != shape or profile.n_intervals != 4440 or profile.interval_hours != 1 or not profile.relative_time:
                    raise ValueError('Cache must contain the complete 185-day, hourly, relative-time profile')
                index = pd.date_range(f'{expected_config["trace_anchor_year"]}-01-01', periods=4440, freq='h', tz='UTC')
                if not pd.DatetimeIndex(profile.interval_index).as_unit('ns').equals(index.as_unit('ns')):
                    raise ValueError('Cached hourly index does not cover the original complete trace')
                if not np.isfinite(profile.load).all() or np.any(profile.load < 0):
                    raise ValueError('Invalid cached resource demand')
                if profile.trace_capacity.shape != (len(opt.RESOURCES),) or not np.isfinite(profile.trace_capacity).all() or np.any(profile.trace_capacity <= 0):
                    raise ValueError('Invalid cached resource capacity')
            runner._validate_direct_offline_profile(*profiles)
            metadata = dict(full_paper_trace=True, hours=4440, day_start=0, day_end=184,
                            capacity_quantile=capacity_quantile, source='original_paired_pickle_cache',
                            workload_path=str(workload_path), cache_key=key,
                            files=[str(main_path), str(offline_path)], raw_trace_read=False)
            valid.append((profiles, metadata, main_path))
        except Exception as exc:
            rejected.append(f'{main_path.name}: {exc}')
    if len(valid) > 1:
        raise ValueError('Multiple complete compatible caches; pass a specific main PKL as --workload-cache-dir: '
                         + ', '.join(str(item[2]) for item in valid))
    if valid:
        profiles, metadata, _ = valid[0]
        return profiles, metadata
    detail = '; '.join(rejected) if rejected else 'No workload_profile_*.pkl files'
    raise ValueError(f'No usable paired cache at {location}. {detail}')


def select_existing_cache(runner, workload_path, requested=None):
    locations = [requested] if requested is not None else default_cache_locations()
    errors = []
    for location in locations:
        try:
            profiles, metadata = load_existing_profiles(location, runner, workload_path)
            return profiles, metadata
        except ValueError as exc:
            errors.append(str(exc))
    raise ValueError('\n'.join(errors) + '\nNo raw data were read. Use --workload-cache-dir for another original cache, '
                     'or explicitly run prepare_profiles.py to build a compact profile.')
