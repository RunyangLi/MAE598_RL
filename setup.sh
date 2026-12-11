#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1
cd "$PROJECT_DIR"
if [[ ! -x .venv/bin/python ]]; then
  conda create -y --prefix "$PROJECT_DIR/.venv" python=3.10 pip
fi
.venv/bin/python -s -c 'import sys; assert sys.version_info[:2] == (3,10), "EvoGym 2.0 requires Python 3.10"'
.venv/bin/python -s -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -s -m pip install -r requirements.txt
# Optional, local X server for GIF/video export on Ubuntu; no sudo needed.
if ! command -v Xvfb >/dev/null && [[ ! -x .tools/usr/bin/Xvfb ]] && command -v apt-get >/dev/null; then
  mkdir -p .tools/downloads
  (
    cd .tools/downloads
    apt-get download xvfb
    for package in xvfb_*.deb; do dpkg-deb -x "$package" ..; done
  ) || echo 'Xvfb 下载失败；无 DISPLAY 时请安装 xvfb 后再导出动画。' >&2
fi
.venv/bin/python -s -m pip check
.venv/bin/python -s check_env.py
