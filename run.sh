#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1
cd "$PROJECT_DIR"
if [[ ! -x .venv/bin/python ]]; then
  echo '请先运行 bash setup.sh 创建 Python 3.10 环境。' >&2
  exit 1
fi
exec .venv/bin/python -s "$@"
