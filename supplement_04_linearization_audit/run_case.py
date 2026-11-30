"""Run one prepared case in one terminal, with the normal resume and status checks."""
import argparse
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'supplement_00_original/lib'))
from run_batch import Processes, run_job, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    options = parser.parse_args()
    plan = json.loads((options.batch_dir / 'terminal_plan.json').read_text(encoding='utf-8'))
    if not 0 <= options.index < len(plan['jobs']):
        parser.error('Invalid job index')
    job = plan['jobs'][options.index]
    args = SimpleNamespace(methods=plan['methods'], resume=plan['resume'])
    processes = Processes()
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    code, result = 0, {}
    try:
        for name, expected in plan['prepared_file_stats'].items():
            stat = Path(name).stat()
            if (stat.st_size, stat.st_mtime_ns) != (expected['size'], expected['mtime_ns']):
                raise RuntimeError(f'Input/code changed after preparation: {name}; prepare a new batch')
        result = dict(status=run_job(args, job, plan['fingerprint'], processes))
    except KeyboardInterrupt:
        code, result = 130, dict(status='interrupted')
    except Exception as exc:
        code, result = 1, dict(status='failed', detail=str(exc))
    finally:
        processes.stop()
    Path(job['output']).mkdir(parents=True, exist_ok=True)
    write_json(Path(job['output']) / 'terminal_status.json', result)
    print(json.dumps(dict(job=job['job_id'], **result), ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
