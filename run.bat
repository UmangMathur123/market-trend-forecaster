@echo off
setlocal enabledelayedexpansion

echo ================================================================
echo  Gold, Silver ^& USD/INR Forecast Dashboard - Windows Launcher
echo ================================================================

cd /d "%~dp0"

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH. Please install Python 3.10+.
    pause
    exit /b 1
)

REM Check and create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [*] Virtual environment not found. Creating .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [*] Installing dependencies from requirements.txt...
    call .venv\Scripts\pip.exe install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo [*] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [*] Launching Streamlit dashboard...
echo [*] Press Ctrl+C in this terminal window to stop the server.
echo.
streamlit run app.py

pause
