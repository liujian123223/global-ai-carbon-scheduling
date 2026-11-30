"""Independent terminal entries using the exact same recorded supplementary jobs."""
import shlex
import sys
from pathlib import Path
from run_batch import write_json, THREAD_ENV


def prepare(args, jobs, fingerprint):
    stats = {n:dict(size=Path(n).stat().st_size,mtime_ns=Path(n).stat().st_mtime_ns) for n in fingerprint['files']}
    write_json(args.out/'terminal_plan.json',dict(jobs=jobs,fingerprint=fingerprint,
               prepared_file_stats=stats,resume=args.resume,methods=args.methods))
    folder=args.out/'terminals'; folder.mkdir(exist_ok=True)
    for i,job in enumerate(jobs):
        cmd=[sys.executable,'-B','-u',str(Path(__file__).with_name('run_case.py')),'--batch-dir',str(args.out),'--index',str(i)]
        (folder/f'{i+1:02d}_{job["run_id"]}.sh').write_text('#!/usr/bin/env bash\nset -Eeuo pipefail\nexport '+
            ' '.join(f'{k}={v}' for k,v in THREAD_ENV.items())+'\nexec '+shlex.join(cmd)+'\n',encoding='utf-8')
