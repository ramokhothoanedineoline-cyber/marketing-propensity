# run_demo.ps1 — Local pipeline demo for Windows (PowerShell)
#
# Runs the full batch pipeline without Docker or an Azure subscription:
#   1. Creates a Python virtual environment (.venv)
#   2. Installs lightweight dependencies from requirements-local.txt
#   3. Trains the model  → models/model.pkl
#   4. Runs batch scoring → outputs/predictions.csv
#
# Usage:
#   .\run_demo.ps1

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot

# ---------------------------------------------------------------------------
# [1/4] Virtual environment
# ---------------------------------------------------------------------------
Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Cyan

$VenvDir = Join-Path $Root ".venv"
if (-not (Test-Path $VenvDir)) {
    python -m venv $VenvDir
} else {
    Write-Host "      .venv already exists — skipping creation."
}

# ---------------------------------------------------------------------------
# [2/4] Install dependencies
# ---------------------------------------------------------------------------
Write-Host "[2/4] Installing dependencies from requirements-local.txt..." -ForegroundColor Cyan

$Pip = Join-Path $VenvDir "Scripts\pip.exe"
& $Pip install --quiet --upgrade pip
& $Pip install --quiet -r (Join-Path $Root "requirements-local.txt")

# ---------------------------------------------------------------------------
# [3/4] Train model
# ---------------------------------------------------------------------------
Write-Host "[3/4] Training model..." -ForegroundColor Cyan

$Python = Join-Path $VenvDir "Scripts\python.exe"
& $Python (Join-Path $Root "src\train.py") `
    --data_path  (Join-Path $Root "data\bank_marketing_data.csv") `
    --output_dir (Join-Path $Root "models") `
    --force

# ---------------------------------------------------------------------------
# [4/4] Batch scoring
# ---------------------------------------------------------------------------
Write-Host "[4/4] Running batch scoring..." -ForegroundColor Cyan

$OutputsDir = Join-Path $Root "outputs"
if (-not (Test-Path $OutputsDir)) {
    New-Item -ItemType Directory -Path $OutputsDir | Out-Null
}

& $Python (Join-Path $Root "src\score_batch.py") `
    --data_path   (Join-Path $Root "data\bank_marketing_data.csv") `
    --model_path  (Join-Path $Root "models\model.pkl") `
    --output_path (Join-Path $Root "outputs\predictions.csv")

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "  Model artefacts : $Root\models\"
Write-Host "  Predictions     : $Root\outputs\predictions.csv"
