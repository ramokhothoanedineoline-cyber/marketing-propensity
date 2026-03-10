#!/usr/bin/env bash
# run_demo.sh — Local pipeline demo for Linux/macOS
#
# Runs the full batch pipeline without Docker or an Azure subscription:
#   1. Creates a Python virtual environment (.venv)
#   2. Installs lightweight dependencies from requirements-local.txt
#   3. Trains the model  → models/model.pkl
#   4. Runs batch scoring → outputs/predictions.csv
#
# Usage:
#   chmod +x run_demo.sh
#   ./run_demo.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# [1/4] Virtual environment
# ---------------------------------------------------------------------------
echo "[1/4] Creating virtual environment..."

if [ ! -d "$ROOT/.venv" ]; then
    python3 -m venv "$ROOT/.venv"
else
    echo "      .venv already exists — skipping creation."
fi

# ---------------------------------------------------------------------------
# [2/4] Install dependencies
# ---------------------------------------------------------------------------
echo "[2/4] Installing dependencies from requirements-local.txt..."

"$ROOT/.venv/bin/pip" install --quiet --upgrade pip
"$ROOT/.venv/bin/pip" install --quiet -r "$ROOT/requirements-local.txt"

# ---------------------------------------------------------------------------
# [3/4] Train model
# ---------------------------------------------------------------------------
echo "[3/4] Training model..."

"$ROOT/.venv/bin/python" "$ROOT/src/train.py" \
    --data_path  "$ROOT/data/bank_marketing_data.csv" \
    --output_dir "$ROOT/models" \
    --force

# ---------------------------------------------------------------------------
# [4/4] Batch scoring
# ---------------------------------------------------------------------------
echo "[4/4] Running batch scoring..."

mkdir -p "$ROOT/outputs"

"$ROOT/.venv/bin/python" "$ROOT/src/score_batch.py" \
    --data_path   "$ROOT/data/bank_marketing_data.csv" \
    --model_path  "$ROOT/models/model.pkl" \
    --output_path "$ROOT/outputs/predictions.csv"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "Done."
echo "  Model artefacts : $ROOT/models/"
echo "  Predictions     : $ROOT/outputs/predictions.csv"
