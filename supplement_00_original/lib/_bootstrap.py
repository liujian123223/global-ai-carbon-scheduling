"""Resolve this standalone repository without depending on sibling projects."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
NETWORK_DIR = Path(__file__).resolve().parents[1]
PROJECT = NETWORK_DIR.parents[1]
dependency_path = os.environ.get('NETWORK_DELAY_DEPS')
if dependency_path and Path(dependency_path).is_dir():
    sys.path.insert(0, str(Path(dependency_path)))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
