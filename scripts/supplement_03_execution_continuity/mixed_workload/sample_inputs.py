"""Per-type week sampling with the unchanged original eligibility and scaling rules."""
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3

import numpy as np

from common import digest, read_json, write_json
from prepare import prepare, map_units

TASK_TYPES = ('training', 'offline_inference')
DELAYS = np.array([24, 6], dtype=int)
PREPROCESSING_VERSION = 'mixed_week_observed_profiles_v1'


def reuse_training_cache(old_root, destination, signature, package_root):
    """Copy validated cache artifacts read-only; never edit or lock the old project."""
    destination, package_root = Path(destination), Path(package_root)
    marker = destination / 'imported_training_cache.json'
    if marker.exists() or (destination / 'week_index.sqlite').exists():
        return
    if old_root is None or not (Path(old_root) / 'cache_identity.json').is_file():
        print('[prepare] No legacy training cache found; indexing training in days 0..6.', flush=True)
        return
    old_root = Path(old_root)
    if (old_root / '.sample.lock').exists():
        raise RuntimeError(f'Training cache is locked: {old_root}. Finish its active preparation/run before importing.')
    old = read_json(old_root / 'cache_identity.json')
    for field in ('version', 'days', 'raw_root', 'caches'):
        if old.get(field) != signature.get(field):
            raise ValueError(f'Legacy training cache differs in {field}; use --no-training-cache to rebuild only the week.')
    snapshot = read_json(package_root / 'training_version_snapshot.json')
    found_prepare = False
    for filename, sha in old['code'].items():
        normalized = filename.replace('\\', '/')
        relative = ('original/' + normalized.rsplit('/original/', 1)[1]
                    if '/original/' in normalized else normalized.rsplit('/', 1)[-1])
        if relative not in snapshot or snapshot[relative] != sha:
            raise ValueError(f'Legacy training preprocessing differs: {relative}; use --no-training-cache.')
        found_prepare |= relative == 'prepare.py'
    if not found_prepare:
        raise ValueError('Legacy training cache lacks a preprocessing fingerprint.')
    source = old_root / 'shared/week'
    if not all((source / n).is_file() for n in ('week_index.sqlite', 'raw_source.json')):
        raise ValueError('Legacy training cache is incomplete; use --no-training-cache.')
    destination.mkdir(parents=True, exist_ok=True)
    # SQLite backup copies a consistent database, including committed WAL content.
    with closing(sqlite3.connect((source / 'week_index.sqlite').resolve().as_uri() + '?mode=ro', uri=True)) as src:
        if src.execute('SELECT count(*) FROM done').fetchone()[0] != 168:
            raise ValueError('Legacy training index does not cover all first 168 hours.')
        with closing(sqlite3.connect(destination / 'week_index.tmp.sqlite')) as dst:
            src.backup(dst)
    for name in ('raw_source.json', 'raw_profiles.json.gz'):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    (destination / 'week_index.tmp.sqlite').replace(destination / 'week_index.sqlite')
    write_json(marker, dict(source=str(source.resolve()), mode='read_only_copy',
                            index_sha256=digest(destination / 'week_index.sqlite')))
    print('[prepare] Imported completed training index and profiles; old cache unchanged.', flush=True)


def prepare_kind(kind, raw_root, folder, config, raw_total, pre, offsets, requested, seed, workers):
    """The extraction adapter recognizes ONLY explicit offline_inference, never online inference."""
    if requested == 0:
        return [], dict(task_type=kind, requested_profiles=0, selected_profiles=0,
                        enabled=False, sampled_original_identities=0)
    cfg = dict(config)
    if kind == 'offline_inference':
        # The unchanged helper selects its 'training' label. Relabel only within
        # this adapter, then restore the physical type_id before model assembly.
        cfg['task_aliases'] = {'offline_inference': 'training'}
    try:
        copies, raw, selection = prepare(raw_root, folder, cfg, raw_total, 168, offsets,
                                         requested, seed, workers)
    except ValueError as exc:
        if not str(exc).startswith('No eligible mapped multi-hour profiles'):
            raise
        selection = read_json(Path(folder) / 'selection.json')
        copies, raw = [], {}
    units = map_units(copies, raw, pre, raw_total, offsets)
    for unit in units:
        unit['raw_identity'] = unit['key'].rsplit('|origin=', 1)[0]
        unit['task_type'] = kind
        unit['type_id'] = TASK_TYPES.index(kind)
        unit['key'] = f'{kind}|{unit["key"]}'
    selected_gpu = float(sum(u['load'][1].sum() for u in units))
    week_gpu = float(pre[:, 1].sum())
    with closing(sqlite3.connect(Path(folder) / 'week_index.sqlite')) as db:
        # Same eligibility query as the legacy selector, before country mapping.
        eligible = db.execute('''SELECT unit, gpu FROM stats WHERE bad=0
          AND first>0 AND last<167 AND n=last-first+1 AND n>=2
          AND unit NOT IN (SELECT unit FROM wrong)
          AND unit NOT IN (SELECT owner FROM owners WHERE pod IN
            (SELECT pod FROM owners GROUP BY pod HAVING count(*)>1 OR min(owner)=''))''').fetchall()
    raw_selected = {c['unit']: float(c['raw_gpu_hours']) for c in copies}
    selection.update(task_type=kind, enabled=True, sampled_original_identities=len(raw_selected),
        selected_gpu_equivalent_hours=selected_gpu, mapped_week_gpu_equivalent_hours=week_gpu,
        selected_gpu_share_of_mapped_week_pct=100*selected_gpu/week_gpu if week_gpu else None,
        raw_week_gpu_equivalent_hours=float(raw_total[1].sum()),
        eligible_raw_gpu_equivalent_hours=float(sum(row[1] for row in eligible)),
        sampled_distinct_raw_gpu_equivalent_hours=float(sum(raw_selected.values())),
        coverage_denominator='first 168 source hours, selected countries, before UTC roll; original scaling',
        source_profile='original main PKL training slice' if kind == 'training' else 'original paired direct-offline PKL inference slice')
    write_json(Path(folder) / 'type_selection.json', selection)
    if not units:
        print(f'[prepare] WARNING: no eligible {kind} profiles; this type is NOT validated.', flush=True)
    print(f'[prepare] {kind}: {len(units):,} mapped profiles from {len(raw_selected):,} original identities; '
          f'{selected_gpu:,.3f} GPU-equivalent hours.', flush=True)
    return units, selection
