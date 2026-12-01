#!/usr/bin/env bash
set -e

# ================================================================
# Gold, Silver & USD/INR Forecast Dashboard - Linux / macOS Launcher
# ================================================================

cd "$(dirname "$0")"

echo "================================================================"
echo " Gold, Silver & USD/INR Forecast Dashboard - Bash Launcher"
echo "================================================================"

if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 could not be found. Please install Python 3.10+."
    exit 1
fi

if [ ! -f ".venv/bin/python" ] && [ ! -f ".venv/Scripts/python.exe" ]; then
    echo "[*] Creating virtual environment (.venv)..."
    python3 -m venv .venv
    echo "[*] Installing dependencies..."
    if [ -f ".venv/bin/pip" ]; then
        .venv/bin/pip install -r requirements.txt
    else
        .venv/Scripts/pip install -r requirements.txt
    fi
fi

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f ".venv/Scripts/activate" ]; then
    source .venv/Scripts/activate
fi

echo "[*] Starting Streamlit dashboard..."
streamlit run app.py
