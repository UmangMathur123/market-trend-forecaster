#!/usr/bin/env bash
set -e

# ================================================================
# Gold, Silver & USD/INR Forecast System - Bash Test Runner
# ================================================================

cd "$(dirname "$0")"

echo "================================================================"
echo " Gold, Silver & USD/INR Forecast System - Bash Test Runner"
echo "================================================================"

if [ -f ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
elif [ -f ".venv/Scripts/python.exe" ]; then
    PYTHON_BIN=".venv/Scripts/python.exe"
else
    echo "[ERROR] Virtual environment (.venv) not found. Run ./run.sh first."
    exit 1
fi

echo "[*] Executing pytest with code coverage..."
"$PYTHON_BIN" -m pytest tests --cov=data --cov=analysis --cov=models --cov=utils --cov-report=term-missing "$@"
