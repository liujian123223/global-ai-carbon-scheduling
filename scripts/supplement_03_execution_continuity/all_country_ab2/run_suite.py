"""24 countries, first seven source days, training/offline sample, six A/B2 workers."""
import argparse
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from backend24 import ROOT, POLICIES, ARMS, prepare, worker, collect
from common import lock, read_json, write_json


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-profiles', type=int, default=1000,
                   help='Total mapped training profiles across ALL 24 countries, not per country.')
    p.add_argument('--offline-profiles', type=int, default=1000,
                   help='Total mapped offline profiles; shortage uses all eligible.')
    p.add_argument('--seed', type=int, default=20261121)
    p.add_argument('--raw-root', type=Path, default=os.environ.get('ALIBABA_ROOT', '/home/buhan/Datasets/cluster-trace-gpu-v2026'))
    p.add_argument('--main-cache', type=Path, default=os.environ.get('WORKLOAD_CACHE_DIR', '/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache'))
    p.add_argument('--carbon-dir', type=Path, default=os.environ.get('HOURLY_CARBON_ROOT', '/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ'))
    p.add_argument('--cache-root', type=Path, default=os.environ.get('CONTINUITY_MIXED_CACHE', ROOT / 'results/continuity_mixed_week_sample'),
                   help='Reuse the existing mixed seven-day cache, including the 24-country context.')
    p.add_argument('--training-cache-root', type=Path, default=os.environ.get('CONTINUITY_TRAINING_CACHE', '/home/buhan/Project/LET-D/APEN-Continuity-Sample/results/continuity_week_sample'))
    p.add_argument('--no-training-cache', action='store_true')
    p.add_argument('--out', type=Path, default=os.environ.get('CONTINUITY_AB2_24_OUT', ROOT / 'results/continuity_24countries_ab2'))
    p.add_argument('--prepare-workers', type=int, default=4)
    p.add_argument('--solver-threads', type=int, default=1)
    p.add_argument('--b2-time-limit', '--b-time-limit', dest='b_time_limit', type=float, default=1800.,
                   help='B2 MILP time limit in seconds (default 1800); optimal solves finish earlier.')
    p.add_argument('--mip-gap', type=float, default=0.)
    p.add_argument('--launch', choices=['auto','tmux','process'], default='auto')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--worker', nargs=3, metavar=('BATCH','GOVERNANCE','ARM'))
    p.add_argument('--collect', type=Path)
    a = p.parse_args()
    if min(a.training_profiles,a.prepare_workers,a.solver_threads) < 1 or a.offline_profiles < 0:
        p.error('Training count/workers/threads must be positive; offline count must be nonnegative.')
    if not math.isfinite(a.b_time_limit) or a.b_time_limit <= 0 or not math.isfinite(a.mip_gap) or not 0 <= a.mip_gap < 1:
        p.error('Time limit must be finite and positive; 0 <= mip gap < 1.')
    for name in ('raw_root','main_cache','carbon_dir','cache_root','out'):
        setattr(a,name,getattr(a,name).resolve())
    a.training_cache_root = None if a.no_training_cache else a.training_cache_root.resolve()
    if a.out == a.cache_root or a.cache_root in a.out.parents or a.out in a.cache_root.parents:
        p.error('Output and reusable mixed cache must be separate directories.')
    if a.training_cache_root and any(path == a.training_cache_root or a.training_cache_root in path.parents
                                     or path in a.training_cache_root.parents for path in (a.cache_root,a.out)):
        p.error('Mixed cache/output must be separate from the legacy training cache.')
    return a


def commands(batch):
    directory = batch / 'terminals'
    directory.mkdir(exist_ok=True)
    jobs, token = [], time.time_ns()
    for gov in POLICIES:
        for arm in ARMS:
            command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(batch),gov,arm]
            script = directory / f'{len(jobs)+1:02d}_{gov}_{arm}.sh'
            exit_file = directory / f'exit_{token}_{gov}_{arm}.txt'
            script.write_text('#!/usr/bin/env bash\nset -uo pipefail\n'
                'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
                + shlex.join(command) + '\nTASK_EXIT=$?\n'
                + 'printf "%s\\n" "$TASK_EXIT" > ' + shlex.quote(str(exit_file)) + '\n'
                + 'exit "$TASK_EXIT"\n',encoding='utf-8',newline='\n')
            jobs.append(dict(governance=gov,arm=arm,command=command,script=str(script),exit_file=str(exit_file)))
    write_json(batch/'terminal_plan.json',jobs)
    return jobs


def launch(batch,jobs,mode):
    use_tmux = mode == 'tmux' or (mode == 'auto' and shutil.which('tmux') is not None)
    if use_tmux and shutil.which('tmux') is None:
        raise RuntimeError('tmux unavailable; use --launch process.')
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    session = f'continuity24_{int(time.time())}_{os.getpid()}' if use_tmux else None
    processes,handles = [],[]
    try:
        for index,job in enumerate(jobs):
            gov,arm=job['governance'],job['arm']
            output=batch/f'2030_base_cp_{gov}'/arm
            output.mkdir(parents=True,exist_ok=True)
            if use_tmux:
                command='bash '+shlex.quote(job['script'])+'; exec bash'
                args=['new-session','-d','-s',session] if index==0 else ['new-window','-t',session]
                subprocess.run(['tmux',*args,'-n',f'{gov}_{arm}',command],check=True,env=env)
            else:
                stream=(output/'launcher.log').open('a',encoding='utf-8')
                handles.append(stream)
                processes.append(subprocess.Popen(job['command'],stdout=stream,stderr=subprocess.STDOUT,env=env))
            print(f'[24-country] Started {gov}/{arm}; log: {output/"run.log"}',flush=True)
        print('[24-country] Six parallel A/B2 workers; '+
              (f'tmux attach -t {session}' if session else 'see separate run.log files.'),flush=True)
        reported,exits=set(),[]
        while len(reported)<len(jobs):
            for index,job in enumerate(jobs):
                if index in reported:
                    continue
                if processes:
                    code=processes[index].poll()
                    if code is None:
                        continue
                else:
                    marker=Path(job['exit_file'])
                    if not marker.exists():
                        continue
                    code=int(marker.read_text().strip())
                done=batch/f'2030_base_cp_{job["governance"]}'/job['arm']/'completion.json'
                state=read_json(done) if done.exists() else {}
                print(f'[24-country] {job["governance"]}/{job["arm"]}: {state.get("state","failed")}; '
                      f'optimality certified={state.get("optimization_certified",False)}; exit={code}',flush=True)
                reported.add(index);exits.append(code)
            if len(reported)<len(jobs):
                time.sleep(1)
        return exits
    except BaseException:
        if session:
            subprocess.run(['tmux','kill-session','-t',session],check=False)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
        raise
    finally:
        for stream in handles:
            stream.close()


def main():
    a=arguments()
    if a.worker:
        batch,gov,arm=a.worker
        def interrupted(signum,frame):
            raise KeyboardInterrupt(f'Worker interrupted by signal {signum}')
        signal.signal(signal.SIGTERM,interrupted)
        return worker(Path(batch).resolve(),gov,arm)
    if a.collect:
        return collect(a.collect.resolve())
    a.out.mkdir(parents=True,exist_ok=True)
    print(f'[24-country] Reusable mixed cache: {a.cache_root}\n[24-country] New output: {a.out}\n'
          f'[24-country] B2 limit={a.b_time_limit:g}s; requested gap={a.mip_gap:g}; '
          f'threads per worker={a.solver_threads}',flush=True)
    with lock(a.out):
        batch=prepare(a)
        jobs=commands(batch)
        if a.prepare_only:
            print(f'[24-country] Shared input and six terminal scripts ready: {batch}',flush=True)
            return 0
        exits=launch(batch,jobs,a.launch)
        code=collect(batch)
        if any(x not in (0,2) for x in exits):
            code=1
        meaning={0:'all six optimal',2:'feasible results; not all certified optimal',1:'incomplete or failed; retain logs'}[code]
        print(f'[24-country] Results: {batch}; exit={code}; {meaning}',flush=True)
        if not read_json(batch/'completion.json')['both_types_validated']:
            print('[24-country] WARNING: no selected offline profiles; evidence covers training only.',flush=True)
        return code


if __name__=='__main__':
    sys.exit(main())
