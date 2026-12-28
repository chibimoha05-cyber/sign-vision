#!/usr/bin/env bash
set -euo pipefail

echo "======================================================"
echo "  SignVision - macOS (Apple Silicon / Intel) Launcher"
echo "======================================================"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [ ! -x ".venv/bin/python" ]; then
    echo "[*] Setting up Python 3.12 virtual environment (.venv)..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 .venv
        uv pip install --python .venv/bin/python -r requirements.txt
        uv pip install --python .venv/bin/python -e ".[web]"
    else
        PY_BIN=""
        for cand in python3.12 python3.11 python3.10; do
            if command -v "$cand" >/dev/null 2>&1; then
                PY_BIN="$cand"
                break
            fi
        done
        if [ -z "$PY_BIN" ]; then
            echo "[ERROR] MediaPipe requires Python 3.10-3.12. Install uv (https://astral.sh/uv) or Python 3.12."
            exit 1
        fi
        "$PY_BIN" -m venv .venv
        .venv/bin/pip install --upgrade pip
        .venv/bin/pip install -r requirements.txt
        .venv/bin/pip install -e ".[web]"
    fi
fi

if [ "$#" -eq 0 ]; then
    echo "[*] Launching SignVision Web Studio on http://127.0.0.1:8000 ..."
    exec .venv/bin/sign-vision serve
else
    exec .venv/bin/sign-vision "$@"
fi
