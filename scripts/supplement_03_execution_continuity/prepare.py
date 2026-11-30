"""Two bounded scans of a week; no full-trace sort or raw-row staging files."""
import gzip
import hashlib
import json
import math
import sqlite3
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pandas as pd
from common import read_json, write_json

METRICS = ('gpu_request', 'used_gpu_hours', 'avg_gpu_sm_util',
           'cpu_request_cores', 'avg_cpu_request_util', 'avg_memory_util')
COLUMNS = ('pod_id', 'workload_id', 'job_type_public', 'state_public', *METRICS)


def extract(frame, config):
    raw = {c: pd.to_numeric(frame[c], errors='coerce').to_numpy(dtype=float) for c in METRICS}
    v = {c: np.where(np.isfinite(x), np.maximum(x, 0.), 0.) for c, x in raw.items()}
    state = frame.state_public.fillna('').astype(str)
    active = (state.isin(config['active_states']).to_numpy() | (v['used_gpu_hours'] > 0) |
              (v['avg_gpu_sm_util'] > 0) | (v['avg_cpu_request_util'] > 0)) & ~state.eq('Standby').to_numpy()
    if not config['include_zero_gpu_pods']:
        active &= v['gpu_request'] > 0
    labels = frame.job_type_public.fillna('').astype(str).str.strip().str.lower().str.replace('-', '_').str.replace(' ', '_')
    training = labels.map(config['task_aliases']).fillna('unclassified').eq('training').to_numpy()
    owner = frame.workload_id.fillna('').astype(str).str.strip()
    pod = frame.pod_id.fillna('').astype(str).str.strip()
    bad = np.zeros(len(frame), bool)
    for x in raw.values():
        bad |= ~np.isfinite(x) | (x < 0)
    gpu = v['avg_gpu_sm_util'] / 100.
    if config['cap_gpu_sm_by_request']:
        gpu = np.minimum(gpu, np.where(v['gpu_request'] > 0, v['gpu_request'], gpu))
    take = active & training
    ledger = pd.DataFrame(dict(unit=owner[take].to_numpy(),
        cpu=(v['cpu_request_cores'] * v['avg_cpu_request_util'])[take], gpu=gpu[take],
        memory=(v['cpu_request_cores'] * v['avg_memory_util'])[take], storage=np.zeros(take.sum()),
        bad=(bad | pod.eq('').to_numpy())[take]))
    owners = pd.DataFrame(dict(pod=pod, owner=owner)).drop_duplicates()
    wrong = owner[active & ~training & owner.ne('').to_numpy()].unique().tolist()
    return ledger, owners, wrong


def bounded_map(function, items, workers):
    """At most 2*workers hours in flight; never queue 168 decoded DataFrames."""
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        def submit():
            try:
                pending.add(executor.submit(function, next(items)))
                return True
            except StopIteration:
                return False
        for _ in range(workers * 2):
            if not submit(): break
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                submit()


def prepare(raw_root, folder, config, raw_training, hours, offsets, requested, seed, workers):
    from build_zip_profiles import local_entries, read_member
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_root)
    if (raw_root / 'data').is_dir(): raw_root = raw_root / 'data'
    source = raw_root / 'asi_opensource_pod_hourly'
    if not source.is_dir(): source = raw_root / 'asi_opensource_pod_hourly.zip'
    entries = local_entries(source)
    selected_hours = list(range(hours))
    for t in selected_hours:
        if divmod(t, 24) not in entries:
            raise FileNotFoundError(f'Missing pod-hour partition {divmod(t, 24)}')
    if source.is_file():
        fingerprint = {str(source.resolve()): [source.stat().st_size, source.stat().st_mtime_ns]}
    else:
        paths = [Path(p) for t in selected_hours for p in entries[divmod(t, 24)]['paths']]
        fingerprint = {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    provenance = folder / 'raw_source.json'
    if provenance.exists() and read_json(provenance) != fingerprint:
        raise ValueError('Raw week changed. Use a new --out directory; stale sample cache was not reused.')
    write_json(provenance, fingerprint)
    db = sqlite3.connect(folder / 'week_index.sqlite')
    db.executescript('''
      CREATE TABLE IF NOT EXISTS stats(unit TEXT PRIMARY KEY, first INTEGER, last INTEGER,
        n INTEGER, gpu REAL, bad INTEGER);
      CREATE TABLE IF NOT EXISTS owners(pod TEXT, owner TEXT, PRIMARY KEY(pod,owner));
      CREATE TABLE IF NOT EXISTS wrong(unit TEXT PRIMARY KEY);
      CREATE TABLE IF NOT EXISTS done(hour INTEGER PRIMARY KEY);
    ''')
    complete = {r[0] for r in db.execute('SELECT hour FROM done')}
    def scan(t):
        frame = read_member(source, entries[divmod(t, 24)], COLUMNS)
        ledger, owners, wrong = extract(frame, config)
        total = ledger[['cpu', 'gpu', 'memory', 'storage']].sum().to_numpy()
        np.testing.assert_allclose(total, raw_training[:, t], rtol=1e-8, atol=1e-7,
            err_msg=f'Week hour {t}: raw extraction differs from original main-cache training.')
        ledger = ledger[ledger.unit.ne('')]
        grouped = ledger.groupby('unit', sort=False).agg(gpu=('gpu', 'sum'), bad=('bad', 'max')).reset_index()
        rows = [(r.unit, t, t, 1, float(r.gpu), int(r.bad or r.gpu <= 1e-12)) for r in grouped.itertuples()]
        pairs = [(r.pod, r.owner) for r in owners.itertuples() if r.pod]
        return t, rows, pairs, wrong
    try:
        for t, rows, pairs, wrong in bounded_map(scan, [t for t in selected_hours if t not in complete], workers):
            with db:
                db.executemany('''INSERT INTO stats VALUES(?,?,?,?,?,?) ON CONFLICT(unit) DO UPDATE SET
                    first=min(first,excluded.first), last=max(last,excluded.last), n=n+excluded.n,
                    gpu=gpu+excluded.gpu, bad=max(bad,excluded.bad)''', rows)
                db.executemany('INSERT OR IGNORE INTO owners VALUES(?,?)', pairs)
                db.executemany('INSERT OR IGNORE INTO wrong VALUES(?)', [(u,) for u in wrong])
                db.execute('INSERT INTO done VALUES(?)', (t,))
            complete.add(t)
            if len(complete) % 6 == 0 or len(complete) == hours:
                print(f'[prepare] Identity index {len(complete)}/{hours} hours; no raw rows retained.', flush=True)
        # A pod with a missing or conflicting owner anywhere in this week invalidates its owners.
        eligible = db.execute('''SELECT unit, first, last, n, gpu FROM stats WHERE bad=0
          AND first>0 AND last<? AND n=last-first+1 AND n>=2
          AND unit NOT IN (SELECT unit FROM wrong)
          AND unit NOT IN (SELECT owner FROM owners WHERE pod IN
            (SELECT pod FROM owners GROUP BY pod HAVING count(*)>1 OR min(owner)=''))
          ORDER BY unit''', (hours - 1,)).fetchall()
        summary = dict(observed_workloads=db.execute('SELECT count(*) FROM stats').fetchone()[0],
            eligible_raw_profiles=len(eligible), scanned_hours=hours,
            eligibility='explicit consistent identity; finite metrics; positive hourly GPU; >=2 contiguous observed hours; neither week boundary',
            interpretation='within-window observed profiles, not certified complete business jobs')
    finally:
        db.close()
    copies, selection = choose(eligible, offsets, requested, seed)
    summary.update(selection)
    write_json(folder / 'selection.json', summary)
    if not copies:
        raise ValueError('No eligible mapped multi-hour profiles in this week; no experiment or fallback produced.')
    wanted = {x['unit'] for x in copies}
    cache_path = folder / 'raw_profiles.json.gz'
    cached = {}
    if cache_path.exists():
        with gzip.open(cache_path, 'rt', encoding='utf-8') as f: cached = json.load(f)
    missing = wanted - cached.keys()
    if missing:
        records = defaultdict(list)
        def scan_selected(t):
            frame = read_member(source, entries[divmod(t, 24)], COLUMNS)
            owner = frame.workload_id.fillna('').astype(str).str.strip()
            ledger, _, _ = extract(frame.loc[owner.isin(missing)].copy(), config)
            grouped = ledger.groupby('unit', sort=False)[['cpu', 'gpu', 'memory', 'storage']].sum()
            return t, [(str(u), row.to_numpy().tolist()) for u, row in grouped.iterrows()]
        count = 0
        for t, rows in bounded_map(scan_selected, selected_hours, workers):
            for u, values in rows: records[u].append([t, values])
            count += 1
            if count % 12 == 0 or count == hours:
                print(f'[prepare] Selected profiles {count}/{hours} hours.', flush=True)
        for u in missing:
            if u not in records: raise ValueError(f'Selected identity disappeared: {u}')
            cached[u] = sorted(records[u])
        temp = cache_path.with_suffix('.tmp.gz')
        with gzip.open(temp, 'wt', encoding='utf-8') as f: json.dump(cached, f, separators=(',', ':'))
        temp.replace(cache_path)
    print(f'[prepare] Requested {requested}; eligible mapped copies {selection["eligible_mapped_profiles"]}; '
          f'using {len(copies)}. Existing main cache was not changed.', flush=True)
    return copies, cached, summary


def choose(eligible, offsets, requested, seed):
    """Deterministic balanced duration/work strata; selection never uses carbon or outcomes."""
    buckets = defaultdict(list)
    cuts = np.quantile([r[4] for r in eligible], [.25, .5, .75]) if eligible else []
    for unit, first, last, length, gpu in eligible:
        duration_bin = int(np.searchsorted([6, 24, 72], length))
        gpu_bin = int(np.searchsorted(cuts, gpu))
        for country, offset in enumerate(offsets):
            if first - math.ceil(offset) < 0: continue  # No annual wrap/seam fragments.
            row = dict(unit=unit, origin=country, first=first, last=last, hours=length, raw_gpu_hours=gpu)
            score = hashlib.sha256(f'{seed}|{country}|{unit}'.encode()).hexdigest()
            buckets[country, duration_bin, gpu_bin].append((score, row))
    keys = sorted(buckets)
    queues = {k: deque(r for _, r in sorted(buckets[k], key=lambda x: x[0])) for k in keys}
    total = sum(map(len, queues.values()))
    selected = []
    while len(selected) < min(requested, total):
        for k in keys:
            if queues[k] and len(selected) < requested: selected.append(queues[k].popleft())
    return selected, dict(requested_profiles=requested, eligible_mapped_profiles=total,
        selected_profiles=len(selected), used_all_eligible=total <= requested, seed=seed,
        selection='round_robin_country_duration_and_week_GPU_quartiles_with_seeded_hash_order')


def map_units(copies, raw, pre, raw_training, offsets):
    """Reuse the original per-resource, per-hour scaling; do not rescale the sample."""
    factors = np.divide(pre, raw_training[None], out=np.zeros_like(pre), where=raw_training[None] != 0)
    np.testing.assert_allclose(factors * raw_training[None], pre, rtol=1e-10, atol=1e-7)
    units = []
    for copy in copies:
        rows = raw[copy['unit']]
        hours = np.array([r[0] for r in rows], int)
        if len(hours) != copy['hours'] or hours[0] != copy['first'] or hours[-1] != copy['last']:
            raise ValueError('Profile index and resource cache disagree.')
        origin = copy['origin']
        load = np.asarray([r[1] for r in rows], float).T * factors[origin][:, hours]
        offset = float(offsets[origin]); whole = math.floor(offset); fraction = offset - whole
        target = hours - whole
        if fraction:
            target = np.concatenate([target, target - 1])
            load = np.concatenate([load * (1-fraction), load * fraction], axis=1)
        h, inverse = np.unique(target, return_inverse=True)
        mapped = np.zeros((4, len(h)))
        for r in range(4): np.add.at(mapped[r], inverse, load[r])
        if h[0] < 0 or not np.all(np.diff(h) == 1) or not np.all(mapped[1] > 0):
            raise ValueError('Selected mapped profile is not positive, continuous and non-wrapping.')
        units.append(dict(key=f'{copy["unit"]}|origin={origin}', origin=origin, hours=h, load=mapped))
    return units
