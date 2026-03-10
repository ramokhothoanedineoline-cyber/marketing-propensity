"""
score_batch.py — Batch scoring script for the marketing propensity model.

Loads the trained pipeline from models/model.pkl, runs predictions over the
full dataset (or a supplied batch input CSV), and writes results to an output CSV.

Usage:
    python src/score_batch.py
    python src/score_batch.py --data_path data/bank_marketing_data.csv \
                               --model_path models/model.pkl \
                               --output_path outputs/predictions.csv
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List

import joblib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature lists must match train.py exactly
# ---------------------------------------------------------------------------
TARGET_COL = "target"
LEAKAGE_COLS: List[str] = ["duration", "post_campaign_action"]
NUMERIC_FEATURES: List[str] = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES: List[str] = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month", "poutcome",
]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_model(model_path: str):
    """Load the sklearn pipeline from a local path or an Azure ML mounted model path.

    Accepts any file path — pass either:
      - a local path: models/model.pkl
      - a path from ``az ml model download``: models/marketing-propensity/model.pkl
    """
    path = Path(model_path)
    if not path.exists():
        print(f"Model not found at {model_path}. Train first with: python src/train.py",
              file=sys.stderr)
        sys.exit(1)
    return joblib.load(path)


def load_data(data_path: str) -> pd.DataFrame:
    """
    Read CSV, auto-detect delimiter, strip leading empty column, replace blank strings with NaN.
    """
    path = Path(data_path)
    if not path.exists():
        print(f"Data not found at {data_path}.", file=sys.stderr)
        sys.exit(1)

    with open(path, encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = ";" if ";" in first_line and "," not in first_line else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")

    if df.columns[0] == "" or df.columns[0].strip() == "":
        df = df.iloc[:, 1:]

    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].where(df[col].str.strip() != "", other=np.nan)

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch score the propensity model.")
    parser.add_argument("--data_path", default="data/bank_marketing_data.csv")
    parser.add_argument("--model_path", default="models/model.pkl")
    parser.add_argument("--output_path", default="outputs/predictions.csv")
    args = parser.parse_args()

    print(f"Loading model from: {args.model_path}")
    model = load_model(args.model_path)

    print(f"Loading data from: {args.data_path}")
    raw_df = load_data(args.data_path)

    missing = [c for c in FEATURE_COLS if c not in raw_df.columns]
    if missing:
        print(f"Missing required feature columns: {missing}", file=sys.stderr)
        sys.exit(1)

    X = raw_df[FEATURE_COLS].copy()

    print("Running predictions...")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    output_df = raw_df.copy()
    output_df["prediction"] = predictions
    output_df["propensity_score"] = probabilities

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    output_df.to_csv(args.output_path, index=False)

    print("SCORING COMPLETE")
    print(f"Predictions saved to: {args.output_path}")
    pos = (predictions == 1).sum()
    print(f"  Predicted positive (subscribe): {pos:,} / {len(predictions):,} "
          f"({pos/len(predictions)*100:.1f}%)")


if __name__ == "__main__":
    main()
