"""Independent small-sample validation. Never edits the parent experiment."""
import hashlib
import json
import os
import sys
from pathlib import Path

VERSION = 'observed_week_profile_binding_v1'
HERE = Path(__file__).resolve().parent


def attach(project):
    project = Path(project).resolve()
    lib = project / 'scripts/JS_network_carbon_timezone/lib'
    if not (lib / 'network_lp.py').is_file():
        raise FileNotFoundError(f'Original Code-APEN-Revise library missing: {lib}')
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(lib), str(lib.parent), str(project)]
    return project


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(project, cache, carbon, raw, days):
    """Hash code/cache contents; use size/mtime for raw data, never scan raw bytes."""
    project, cache, carbon, raw = map(Path, (project, cache, carbon, raw))
    main = [cache] if cache.is_file() else sorted(cache.glob('workload_profile_*.pkl'))
    if len(main) != 1:
        raise ValueError('Pass one explicit original PKL, or a directory containing exactly one main PKL.')
    offline = main[0].parent / '827_direct_offline_labels_v1' / main[0].name
    files = [*HERE.glob('*.py'), *project.joinpath('core').glob('*.py'),
             *project.joinpath('scripts/JS_network_carbon_timezone').rglob('*.py'),
             *project.joinpath('scripts/JS_network_carbon_timezone/config').glob('*.json'),
             *project.joinpath('dataset').glob('*.py'), *project.joinpath('dataset/Azure').glob('*.csv')]
    files = [p for p in files if 'validation' not in p.parts]
    carbon_files = sorted([*carbon.rglob('*.csv'), *carbon.glob('*.py')])
    if not any(p.suffix == '.csv' for p in carbon_files):
        raise FileNotFoundError(f'No hourly carbon CSVs: {carbon}')
    return dict(version=VERSION, days=days, raw_root=str(raw.resolve()),
        code={str(p.resolve()): digest(p) for p in sorted(set(files))},
        caches={str(p.resolve()): digest(p) for p in [main[0], offline]},
        carbon={str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in carbon_files}), main[0]


def lock(root):
    """No stale-lock auto-removal: old processes must not share output files."""
    import contextlib
    @contextlib.contextmanager
    def held():
        path = Path(root) / '.sample.lock'
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f'Output is locked: {path}. Check its process before removing a stale lock.')
        with os.fdopen(fd, 'w') as f:
            f.write(f'pid={os.getpid()}\n')
        try:
            yield
        finally:
            path.unlink()
    return held()
