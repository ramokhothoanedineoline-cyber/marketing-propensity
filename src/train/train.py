"""
train.py — Marketing Propensity Model training script.

Trains a binary Logistic Regression pipeline on bank_marketing_data.csv and
saves model.pkl, metrics.json, classification_report.json, and model_card.json.

Usage:
    python src/train.py
    python src/train.py --data_path data/bank_marketing_data.csv --output_dir models
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_COL = "target"
LEAKAGE_COLS: List[str] = ["duration", "post_campaign_action"]

NUMERIC_FEATURES: List[str] = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES: List[str] = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month", "poutcome",
]


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data(data_path: str) -> pd.DataFrame:
    """
    Read CSV from disk. Exit with a helpful message if the file is not found.
    Auto-detects semicolon vs comma delimiter by inspecting the first line.
    Handles BOM via encoding='utf-8-sig'.
    Converts blank / whitespace-only strings in ALL object columns to NaN.
    """
    path = Path(data_path)
    if not path.exists():
        print(
            f"CSV not found at {path}. Place bank_marketing_data.csv in data/ or pass --data_path",
            file=sys.stderr,
        )
        sys.exit(1)

    # Detect delimiter from the first line of the file
    with open(path, encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = ";" if ";" in first_line and "," not in first_line else ","
    print(f"Detected separator: '{sep}'")

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")

    # Strip a leading empty column that arises from a leading ';' in the header
    if df.columns[0] == "" or df.columns[0].strip() == "":
        df = df.iloc[:, 1:]

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")

    # Replace blank or whitespace-only strings with NaN in every object column.
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].where(df[col].str.strip() != "", other=np.nan)

    return df


# ---------------------------------------------------------------------------
# 2. Validate target and required feature columns
# ---------------------------------------------------------------------------
def validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that:
      - 'target' column exists and contains only 'yes'/'no' with no missing values.
      - All required numeric and categorical feature columns are present.
    Returns a copy with the target encoded as int (1/0).
    """
    df = df.copy()

    # ---- Target column ----
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Save original values so we can report them if mapping fails
    original_target = df[TARGET_COL].copy()

    # Map yes -> 1, no -> 0; anything outside {"yes","no"} (including NaN) → NaN
    df[TARGET_COL] = df[TARGET_COL].map({"yes": 1, "no": 0})

    # Raise if any row did not map cleanly
    bad_mask = df[TARGET_COL].isna()
    if bad_mask.any():
        bad_values = sorted(set(str(v) for v in original_target[bad_mask].unique()))
        raise ValueError(
            f"Target column '{TARGET_COL}' contains values that are not 'yes' or 'no'. "
            f"Unique bad values: {bad_values}. "
            "Fix the data and re-run."
        )

    # ---- Required feature columns ----
    missing_numeric = [c for c in NUMERIC_FEATURES if c not in df.columns]
    if missing_numeric:
        raise ValueError(f"Missing required numeric feature columns: {missing_numeric}")

    missing_categorical = [c for c in CATEGORICAL_FEATURES if c not in df.columns]
    if missing_categorical:
        raise ValueError(f"Missing required categorical feature columns: {missing_categorical}")

    return df


# ---------------------------------------------------------------------------
# 3. Build sklearn Pipeline
# ---------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    """
    Construct the full preprocessing + LogisticRegression sklearn Pipeline.

    Numeric:     SimpleImputer(median) → StandardScaler
    Categorical: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')
    Classifier:  LogisticRegression(max_iter=2000, solver='lbfgs')
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, solver="lbfgs")),
    ])

    return pipeline


# ---------------------------------------------------------------------------
# 4. Train and evaluate
# ---------------------------------------------------------------------------
def train_evaluate(
    df: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> Tuple[Pipeline, Dict]:
    """
    Drop leakage columns, split data, fit the pipeline, and evaluate.
    Returns (fitted_pipeline, results_dict).
    """
    # Drop leakage columns if present, then extract features and target
    present_leakage = [c for c in LEAKAGE_COLS if c in df.columns]
    cols_to_drop = present_leakage + [TARGET_COL]

    X = df.drop(columns=cols_to_drop)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    # Stratified split to preserve class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit the full pipeline on training data
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Predict on test set
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    clf_report: Dict = classification_report(y_test, y_pred, output_dict=True)

    results = {
        "pipeline": pipeline,
        "roc_auc": roc_auc,
        "classification_report": clf_report,
        "test_size": test_size,
        "random_state": random_state,
        "row_count": int(len(df)),
        "positive_rate": float(y.mean()),
        "dropped_leakage_cols": present_leakage,
    }

    return pipeline, results


# ---------------------------------------------------------------------------
# 5. Save artifacts
# ---------------------------------------------------------------------------
def save_artifacts(
    pipeline: Pipeline,
    results: Dict,
    output_dir: str,
) -> Dict[str, str]:
    """
    Create output_dir and write all artifacts:
      - model.pkl
      - metrics.json
      - classification_report.json
      - model_card.json
    Returns a dict mapping artifact name -> file path.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}

    # model.pkl — full sklearn Pipeline
    model_path = os.path.join(output_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    paths["model.pkl"] = model_path

    # metrics.json
    metrics = {
        "roc_auc": results["roc_auc"],
        "test_size": results["test_size"],
        "random_state": results["random_state"],
        "row_count": results["row_count"],
        "positive_rate": results["positive_rate"],
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    paths["metrics.json"] = metrics_path

    # classification_report.json
    clf_report_path = os.path.join(output_dir, "classification_report.json")
    with open(clf_report_path, "w") as f:
        json.dump(results["classification_report"], f, indent=2)
    paths["classification_report.json"] = clf_report_path

    # model_card.json
    model_card = {
        "model_type": "LogisticRegression",
        "target": TARGET_COL,
        "dropped_columns": LEAKAGE_COLS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "created_utc_iso": datetime.now(timezone.utc).isoformat(),
    }
    model_card_path = os.path.join(output_dir, "model_card.json")
    with open(model_card_path, "w") as f:
        json.dump(model_card, f, indent=2)
    paths["model_card.json"] = model_card_path

    return paths


# ---------------------------------------------------------------------------
# 6. Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Logistic Regression marketing propensity model."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/bank_marketing_data.csv",
        help="Path to input CSV (default: data/bank_marketing_data.csv)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Directory for saved artifacts (default: models)",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data held out for testing (default: 0.2)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing model.pkl if it exists (default: False)",
    )
    args = parser.parse_args()

    # Ensure output_dir exists before checking for an existing model
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Skip training if model already exists and --force was not passed
    model_path = os.path.join(args.output_dir, "model.pkl")
    if Path(model_path).exists() and not args.force:
        print(f"Model already exists at {model_path}. Skipping training. Use --force to retrain.")
        print("TRAINING SKIPPED")
        sys.exit(0)

    # Step 1: Load raw CSV; exits with helpful message if file is missing
    print(f"Loading data from: {args.data_path}")
    df = load_data(args.data_path)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns.")

    # Step 2: Validate target values and required feature columns
    print("Validating columns and encoding target...")
    df = validate_columns(df)

    # Step 3: Train the pipeline and compute metrics
    print("Training Logistic Regression pipeline...")
    pipeline, results = train_evaluate(df, args.test_size, args.random_state)

    # Step 4: Save all artifacts to output_dir
    print(f"Saving artifacts to: {args.output_dir}/")
    paths = save_artifacts(pipeline, results, args.output_dir)

    # Step 5: Print summary
    print(f"ROC-AUC: {results['roc_auc']:.4f}")
    for name, fpath in paths.items():
        print(f"  {name} -> {fpath}")
    print("TRAINING COMPLETE")


if __name__ == "__main__":
    main()
