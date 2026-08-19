Param(
    [switch]$RunServer
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Ensure we're running from the repository root (script location)
Set-Location $PSScriptRoot

Write-Host "Python version:" (python --version)

if (-Not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment .venv..."
    python -m venv .venv
} else {
    Write-Host ".venv already exists, skipping creation."
}

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Upgrading pip, setuptools and wheel..."
& $py -m pip install --upgrade pip setuptools wheel

Write-Host "Installing dependencies from requirements.txt..."
& $py -m pip install -r requirements.txt

Write-Host "Building artifacts (synthetic data)..."
& $py scripts\build_artifacts.py --source synthetic

if ($RunServer) {
    Write-Host "Starting uvicorn on port 8000..."
    & $py -m uvicorn src.api.main:app --port 8000
} else {
    Write-Host "Setup complete.`nTo activate the venv in this PowerShell session run:`n  .\.venv\Scripts\Activate.ps1`nThen start the server with:`n  uvicorn src.api.main:app --port 8000"
}
