"""Resolve read-only dependencies without changing the existing experiment code."""
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
             'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LIB = PROJECT / 'scripts/supplement_00_original/lib'
sys.path.insert(0, str(LIB))

