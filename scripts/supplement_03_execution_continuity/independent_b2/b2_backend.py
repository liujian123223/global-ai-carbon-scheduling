"""Read-only reuse of original A/B inputs; B2 writes to a separate output tree."""
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mixed_workload'))
import backend as original
from common import digest, lock, read_json, write_json
from b2_solver import solve_b2

POLICIES = tuple(original.POLICIES)




def verify_original(prepared):
    """Verify hashes with portable paths, so a copied server result can be read."""
    if prepared['fingerprint']['extension'] != original.extension_hashes():
        raise ValueError('A/B extension code differs from the code recorded with the input.')
    for name, expected in prepared['fingerprint']['original']['code'].items():
        normalized = name.replace('\\', '/')
        if '/original/' in normalized:
            file = ROOT / 'original' / normalized.split('/original/', 1)[1]
        else:
            file = ROOT / normalized.rsplit('/', 1)[-1]
        if not file.is_file() or digest(file) != expected:
            raise ValueError(f'Original implementation differs: {file}')














