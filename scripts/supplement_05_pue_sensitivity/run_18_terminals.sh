#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"${PYTHON_BIN:-python}" "$SCRIPT_DIR/run.py" --scope base9 --workers 18 --launch-terminals "$@"
