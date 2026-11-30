"""Copy a verified old mixed seven-day cache; never rebuild or edit its source."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mixed_workload'))
from common import identity, digest, lock, read_json, write_json
from sample_inputs import PREPROCESSING_VERSION


def validate_code(old):
    saved=read_json(ROOT/'legacy_source_hashes.json')
    seen=set()
    for name,sha in old['code'].items():
        name=name.replace('\\','/')
        rel='original/'+name.split('/original/',1)[1] if '/original/' in name else name.rsplit('/',1)[-1]
        if saved.get(rel)!=sha:
            raise ValueError('Legacy code fingerprint differs: '+rel)
        seen.add(rel)
    if not {'prepare.py','common.py'} <= seen:
        raise ValueError('Legacy cache does not identify its preparation implementation.')


def migrate(source,destination,main_cache,carbon,raw):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate directories.')
    if not (source/'cache_identity.json').is_file():
        raise FileNotFoundError('Expected old MIXED cache: '+str(source/'cache_identity.json'))
    if (source/'.sample.lock').exists():
        raise RuntimeError('Legacy cache is locked. Finish its process before importing: '+str(source))
    old=read_json(source/'cache_identity.json')
    validate_code(old['original'])
    signature,_=identity(ROOT/'original',main_cache,carbon,raw,7)
    for key in ('version','days','raw_root','caches','carbon'):
        if old['original'][key]!=signature[key]:
            raise ValueError('Input identity differs in '+key+'. Retain the original input paths and files.')
    preprocessing={name:digest(ROOT/'mixed_workload'/name) for name in ('sample_inputs.py','capture_context.py')}
    if old['preprocessing_version']!=PREPROCESSING_VERSION or old['preprocessing']!=preprocessing:
        raise ValueError('Mixed preprocessing implementation differs.')
    expected=dict(original=signature,preprocessing_version=PREPROCESSING_VERSION,preprocessing=preprocessing)
    if (destination/'cache_identity.json').exists():
        if read_json(destination/'cache_identity.json')!=expected:
            raise ValueError('Destination has another cache identity; choose a new destination.')
        if not (destination/'import_provenance.json').is_file():
            raise ValueError('Destination was not completed by this importer.')
        print('[cache] Already imported and verified: '+str(destination),flush=True)
        return
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Destination is nonempty. Use a new empty path; no files were removed.')
    shared=source/'shared'
    ready=read_json(shared/'CONTEXT_READY.json')
    if digest(shared/'context.npz')!=ready['sha256']:
        raise ValueError('Legacy context checksum mismatch.')
    destination.mkdir(parents=True,exist_ok=True)
    copied=[]
    with lock(destination):
        files=sorted(p for p in shared.rglob('*') if p.is_file())
        for index,file in enumerate(files,1):
            if file.is_symlink(): raise ValueError('Unexpected cache symlink: '+str(file))
            if file.name.endswith(('-wal','-shm')): continue
            rel=file.relative_to(source); out=destination/rel
            out.parent.mkdir(parents=True,exist_ok=True)
            if file.suffix=='.sqlite':
                with closing(sqlite3.connect(file.as_uri()+'?mode=ro',uri=True)) as src:
                    if src.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                        raise ValueError('Invalid SQLite cache: '+str(file))
                    if src.execute('SELECT count(*) FROM done').fetchone()[0]!=168:
                        raise ValueError('Week index incomplete: '+str(file))
                    with closing(sqlite3.connect(out)) as dst: src.backup(dst)
            else:
                shutil.copy2(file,out)
                if digest(file)!=digest(out): raise ValueError('Copy checksum differs: '+str(file))
            copied.append(str(rel))
            if index==1 or index%20==0 or index==len(files):
                print(f'[cache] Copied {index}/{len(files)} existing cache files; no raw scan.',flush=True)
        if (source/'.sample.lock').exists() or read_json(source/'cache_identity.json')!=old:
            raise RuntimeError('Legacy preparation restarted during import; do not use the partial destination.')
        write_json(destination/'import_provenance.json',dict(source=str(source),source_identity_sha256=digest(source/'cache_identity.json'),
            files=copied,source_modified=False,model_changed=False,path_fingerprint_relocated=True))
        write_json(destination/'cache_identity.json',expected)
    print('[cache] Import complete. Both old code and old cache retained.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--destination',type=Path,default=ROOT.parents[1]/'results/revision_03_continuity_cache')
    p.add_argument('--main-cache',type=Path,default=os.environ.get('WORKLOAD_CACHE_DIR','/home/buhan/Project/LET-D/NE-Code/Code/LTD-GPJX/results/workload_profile_cache'))
    p.add_argument('--carbon-dir',type=Path,default=os.environ.get('HOURLY_CARBON_ROOT','/home/buhan/Project/LET-D/NE-Code/Code/LTD/dataset/EM-CPNDCNZ'))
    p.add_argument('--raw-root',type=Path,default=os.environ.get('ALIBABA_ROOT','/home/buhan/Datasets/cluster-trace-gpu-v2026'))
    a=p.parse_args();migrate(a.source,a.destination,a.main_cache,a.carbon_dir,a.raw_root)


if __name__=='__main__': main()
