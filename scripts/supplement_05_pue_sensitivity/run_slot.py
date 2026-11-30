"""Run one prepared terminal slot sequentially, with verified resumability."""
import pue_bootstrap
import argparse
from pathlib import Path
import signal
from types import SimpleNamespace

import run_batch as batch
from terminals import load_manifest, verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--slot', type=int, required=True)
    options = parser.parse_args()
    manifest = load_manifest(options.out)
    if not 1 <= options.slot <= len(manifest['slots']):
        parser.error('Slot is outside the prepared range')
    jobs = manifest['slots'][options.slot-1]
    processes = batch.Processes()
    args = SimpleNamespace(resume=True, methods=manifest['methods'])
    status = {}
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        with batch.output_lock(options.out/'terminals'/f'slot_{options.slot:02d}'):
            for job in jobs:
                verify_inputs(manifest['fingerprint'])
                try:
                    state = batch.run_job(args, job, manifest['fingerprint'], processes)
                    status[job['job_id']] = dict(status=state)
                except Exception as exc:
                    status[job['job_id']] = dict(status='failed', detail=str(exc))
                    batch.log(f'FAIL {job["job_id"]}: {exc}')
                batch.write_json(options.out/'terminals'/f'status_{options.slot:02d}.json', status)
    finally:
        processes.stop()
    return int(any(r['status'] == 'failed' for r in status.values()))


if __name__ == '__main__':
    raise SystemExit(main())
