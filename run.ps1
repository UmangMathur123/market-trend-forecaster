# ================================================================
# Gold, Silver & USD/INR Forecast Dashboard - PowerShell Launcher
# ================================================================

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host " Gold, Silver & USD/INR Forecast Dashboard - PowerShell Launcher" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

# Check Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "[*] Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python is not installed or not in PATH." -ForegroundColor Red
    exit 1
}

# Create .venv if missing
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[*] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
    Write-Host "[*] Installing dependencies..." -ForegroundColor Yellow
    & ".\.venv\Scripts\pip.exe" install -r requirements.txt
}

# Activate & Run
Write-Host "[*] Activating .venv and launching Streamlit dashboard..." -ForegroundColor Green
Write-Host "[*] Server will start at http://localhost:8501" -ForegroundColor Cyan
Write-Host "[*] Press Ctrl+C to stop." -ForegroundColor Gray

& ".\.venv\Scripts\streamlit.exe" run app.py
