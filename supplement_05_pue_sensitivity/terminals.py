"""Prepare independent sequential slots without changing experiment commands."""
import json
from pathlib import Path
import shlex
import sys

from pue_bootstrap import HERE
import run_batch as batch


def assign_slots(jobs, count):
    slots = [[] for _ in range(min(count, len(jobs)))]
    for index, job in enumerate(jobs):
        slots[index % len(slots)].append(job)
    return slots


def verify_inputs(fingerprint):
    changed = [name for name, digest in fingerprint['files'].items()
               if not Path(name).is_file() or batch.sha256(Path(name)) != digest]
    if changed:
        raise RuntimeError('Prepared inputs/code changed; prepare a new output directory: ' + ', '.join(changed[:5]))


def prepare_terminals(args, jobs, fingerprint, memory):
    slots = assign_slots(jobs, args.cpus)
    directory = args.out/'terminals'
    directory.mkdir(exist_ok=True)
    manifest = dict(output=str(args.out), slots=slots, methods=args.methods,
                    fingerprint=fingerprint, memory=memory, memory_reserve_gib=args.memory_reserve_gib)
    batch.write_json(directory/'manifest.json', manifest)
    for index in range(len(slots)):
        command = [sys.executable, str(HERE/'run_slot.py'), '--out', str(args.out), '--slot', str(index+1)]
        (directory/f'slot_{index+1:02d}.sh').write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'+shlex.join(command)+'\n', encoding='utf-8')
    command = [sys.executable, str(HERE/'launch_terminals.py'), '--out', str(args.out)]
    (args.out/'launch_18_terminals.sh').write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'+shlex.join(command)+'\n', encoding='utf-8')
    quote = lambda s: "'" + str(s).replace("'", "''") + "'"
    (args.out/'launch_18_terminals.ps1').write_text(
        "$ErrorActionPreference = 'Stop'\n& "+' '.join(map(quote, command))+
        '\nif ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n', encoding='utf-8-sig')


def load_manifest(out):
    return json.loads((Path(out)/'terminals/manifest.json').read_text(encoding='utf-8'))
