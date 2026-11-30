"""Prepare the same jobs for tmux windows; no preliminary experiment required."""
import json
from pathlib import Path
import shlex
import sys
import _bootstrap


def prepare_terminal_jobs(args, jobs, fingerprint):
    from run_batch import THREAD_ENV, write_json
    stats = {name: dict(size=Path(name).stat().st_size, mtime_ns=Path(name).stat().st_mtime_ns)
             for name in fingerprint['files']}
    write_json(args.out / 'terminal_plan.json', dict(jobs=jobs, fingerprint=fingerprint,
        prepared_file_stats=stats, resume=args.resume, methods=args.methods))
    directory = args.out / 'terminals'
    directory.mkdir(exist_ok=True)
    with (args.out / 'terminal_commands.tsv').open('w', encoding='utf-8', newline='\n') as index:
        for number, job in enumerate(jobs):
            script = directory / f'{number + 1:02d}_{job["run_id"]}.sh'
            command = [sys.executable, '-X', 'utf8', '-u', str(_bootstrap.NETWORK_DIR / 'run_case.py'),
                       '--batch-dir', str(args.out), '--index', str(number)]
            script.write_text('#!/usr/bin/env bash\nset -Eeuo pipefail\n' +
                'export PYTHONDONTWRITEBYTECODE=1 ' + ' '.join(f'{k}={v}' for k,v in THREAD_ENV.items()) + '\n' +
                'cd ' + shlex.quote(str(_bootstrap.PROJECT)) + '\nexec ' + shlex.join(command) + '\n', encoding='utf-8')
            index.write(f'{number + 1:02d}_{job["run_id"]}\t{script}\n')
