@echo off
setlocal enabledelayedexpansion

echo ================================================================
echo  Gold, Silver ^& USD/INR Forecast System - Test Runner
echo ================================================================

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run run.bat first to set up the environment.
    pause
    exit /b 1
)

echo [*] Running full test suite with coverage...
call .venv\Scripts\python.exe -m pytest tests --cov=data --cov=analysis --cov=models --cov=utils --cov-report=term-missing %*

if errorlevel 1 (
    echo.
    echo [FAIL] Some tests failed.
    pause
    exit /b 1
) else (
    echo.
    echo [PASS] All tests passed successfully!
)

pause
