# ================================================================
# Gold, Silver & USD/INR Forecast System - PowerShell Test Runner
# ================================================================

Set-Location -Path $PSScriptRoot

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host " Gold, Silver & USD/INR Forecast System - Test Runner" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[ERROR] Virtual environment (.venv) not found. Run .\run.ps1 first." -ForegroundColor Red
    exit 1
}

Write-Host "[*] Executing pytest with code coverage..." -ForegroundColor Green
& $venvPython -m pytest tests --cov=data --cov=analysis --cov=models --cov=utils --cov-report=term-missing $args

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[PASS] All unit tests completed successfully!" -ForegroundColor Green
} else {
    Write-Host "`n[FAIL] Test suite failed with exit code $LASTEXITCODE" -ForegroundColor Red
}
