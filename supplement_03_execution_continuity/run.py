"""Canonical final experiment; original numerical implementations retained."""
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
sys.dont_write_bytecode=True
os.environ.setdefault('CONTINUITY_MIXED_CACHE',str(PROJECT/'results/revision_03_continuity_cache'))
os.environ.setdefault('CONTINUITY_AB2_24_OUT',str(PROJECT/'results/revision_03_execution_continuity'))
sys.path.insert(0,str(ROOT/'all_country_ab2'))
if __name__=='__main__':
    # User arguments follow defaults, so --training-profiles/--offline-profiles
    # can independently override the manuscript-scale sample.
    sys.argv=[str(ROOT/'all_country_ab2/run_suite.py'),'--training-profiles','5000',
              '--offline-profiles','5000','--no-training-cache',*sys.argv[1:]]
    runpy.run_path(sys.argv[0],run_name='__main__')
