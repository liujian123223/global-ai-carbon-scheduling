"""Stable entry for the unchanged validated implementation."""
import runpy
import sys
from pathlib import Path
ENTRY=Path(__file__).resolve().parents[1]/"supplement_02_transfer_eligibility_impl/run.py"
sys.dont_write_bytecode=True
sys.path.insert(0,str(ENTRY.parent))
if __name__=="__main__":
    runpy.run_path(str(ENTRY),run_name="__main__")
