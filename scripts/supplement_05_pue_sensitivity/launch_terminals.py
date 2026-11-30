"""Open the prepared terminal slots on the experiment machine."""
import pue_bootstrap
from pue_bootstrap import HERE
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from terminals import load_manifest, verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    manifest = load_manifest(options.out)
    verify_inputs(manifest['fingerprint'])
    memory = manifest['memory']
    required = memory['aggregate_planning_peak_gb']
    if required > memory['memory_budget_gb']:
        raise RuntimeError('Terminal concurrency exceeds the memory planning budget; use run.py with the queue.')
    if os.name != 'nt':
        from resource_queue import sample_resources
        available = sample_resources({})['available_gib']
        if available is not None and available < required*1e9/2**30 + manifest['memory_reserve_gib']:
            raise RuntimeError('Insufficient available memory for all terminal slots; use run.py with the queue.')
        emulator = next((name for name in ('gnome-terminal', 'konsole', 'xterm') if shutil.which(name)), None)
        if not emulator:
            raise RuntimeError('No graphical terminal emulator. Run slot_NN.sh in separate terminals, or use run.py.')
    for index in range(len(manifest['slots'])):
        command = [sys.executable, str(HERE/'run_slot.py'), '--out', str(options.out.resolve()), '--slot', str(index+1)]
        if os.name == 'nt':
            # Explicit terminal launch requested by the user; child consoles are intentional.
            subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            script = shlex.join(command)+'; result=$?; echo "Slot finished, exit code: $result"; exec bash'
            title = f'PUE {index+1:02d}/{len(manifest["slots"])}'
            if emulator == 'gnome-terminal':
                launch = [emulator, '--title', title, '--', 'bash', '-lc', script]
            elif emulator == 'konsole':
                launch = [emulator, '--new-window', '-p', 'tabtitle='+title, '-e', 'bash', '-lc', script]
            else:
                launch = [emulator, '-T', title, '-e', 'bash', '-lc', script]
            subprocess.run(launch, check=True) if emulator == 'gnome-terminal' else subprocess.Popen(launch)
    print(f'Launched {len(manifest["slots"])} terminal slots. Logs and status files are under {options.out}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
