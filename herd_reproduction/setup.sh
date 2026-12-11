#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVOGYM_DIR="$(dirname -- "$PROJECT_DIR")"
export PYTHONNOUSERSITE=1
cd "$PROJECT_DIR"
if [[ ! -x "$EVOGYM_DIR/.venv/bin/python" ]]; then
    bash "$EVOGYM_DIR/setup.sh"
fi
if [[ ! -d vendor/HERD/.git ]]; then
    mkdir -p vendor
    git clone https://github.com/drdh/HERD.git vendor/HERD
    git -C vendor/HERD checkout 9fbdf8c7c369fe36b685d93fa64dcc2901f21612
fi
"$EVOGYM_DIR/run.sh" -m pip check
"$EVOGYM_DIR/run.sh" -m unittest discover -s herd_reproduction/tests -p 'test_*.py' -v
