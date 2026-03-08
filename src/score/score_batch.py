"""
score_batch.py — Batch scoring script for the marketing propensity model.

Loads the trained pipeline from models/model.pkl, runs predictions over the
full dataset, and writes results to outputs/predictions.csv.

Usage:
    python src/score/score_batch.py
    python src/score/score_batch.py --data_path data/bank_marketing_data.csv \
                                    --model_path models/model.pkl \
                                    --output_path outputs/predictions.csv
"""

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import List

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
    """Load the pickled sklearn pipeline."""
    path = Path(model_path)
    if not path.exists():
        print(f"Model not found at {model_path}. Train first with: python src/train/train.py",
              file=sys.stderr)
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


def load_data(data_path: str) -> pd.DataFrame:
    """
    Read CSV, auto-detect delimiter, strip leading empty column from
    files that start with a leading semicolon, and replace blank strings with NaN.
    """
    path = Path(data_path)
    if not path.exists():
        print(f"Data not found at {data_path}.", file=sys.stderr)
        sys.exit(1)

    with open(path, encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = ";" if ";" in first_line and "," not in first_line else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")

    # Strip leading empty column produced by a leading ';' in the header
    if df.columns[0] == "" or df.columns[0].strip() == "":
        df = df.iloc[:, 1:]

    # Replace blank / whitespace-only strings with NaN in object columns
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].where(df[col].str.strip() != "", other=np.nan)

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch score the propensity model.")
    parser.add_argument("--data_path",  default="data/bank_marketing_data.csv")
    parser.add_argument("--model_path", default="models/model.pkl")
    parser.add_argument("--output_path", default="outputs/predictions.csv")
    args = parser.parse_args()

    # Load model
    print(f"Loading model from: {args.model_path}")
    model = load_model(args.model_path)

    # Load data
    print(f"Loading data from: {args.data_path}")
    raw_df = load_data(args.data_path)

    # Validate required feature columns are present
    missing = [c for c in FEATURE_COLS if c not in raw_df.columns]
    if missing:
        print(f"Missing required feature columns: {missing}", file=sys.stderr)
        sys.exit(1)

    # Select only the 15 features the model was trained on (drop target & leakage)
    X = raw_df[FEATURE_COLS].copy()

    # Run predictions
    print("Running predictions...")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Attach results to the original dataframe
    output_df = raw_df.copy()
    output_df["prediction"] = predictions
    output_df["propensity_score"] = probabilities

    # Save
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    output_df.to_csv(args.output_path, index=False)

    print("SCORING COMPLETE")
    print(f"Predictions saved to: {args.output_path}")
    pos = (predictions == 1).sum()
    print(f"  Predicted positive (subscribe): {pos:,} / {len(predictions):,} "
          f"({pos/len(predictions)*100:.1f}%)")


if __name__ == "__main__":
    main()
