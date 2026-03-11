"""
monitor_model.py — Model monitoring script for the marketing propensity model.

Runs after each batch scoring job to detect data drift, prediction drift,
and (optionally) measure model performance against a labelled evaluation set.

Produces:
  monitoring_metrics_<timestamp>.json  — structured metrics file
  monitoring_report_<timestamp>.html   — human-readable HTML report

Both files are written locally then uploaded to Azure Blob Storage under the
``monitoring/`` prefix by the DevOps pipeline step that calls this script.

Usage:
    python src/monitor_model.py
    python src/monitor_model.py \\
        --reference_data   data/bank_marketing_data.csv \\
        --batch_input      data/score_data.csv \\
        --predictions      outputs/predictions.csv \\
        --eval_data        data/train_data.csv \\
        --model_path       models/model.pkl \\
        --output_dir       monitoring_outputs
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats  # KS test

# ---------------------------------------------------------------------------
# Feature definitions — must match train.py / score_batch.py exactly
# ---------------------------------------------------------------------------
TARGET_COL = "target"
LEAKAGE_COLS: List[str] = ["duration", "post_campaign_action"]
NUMERIC_FEATURES: List[str] = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES: List[str] = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month", "poutcome",
]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    """Auto-detect delimiter, strip BOM and empty leading column."""
    with open(path, encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = ";" if ";" in first_line and "," not in first_line else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    if df.columns[0] == "" or df.columns[0].strip() == "":
        df = df.iloc[:, 1:]
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].where(df[col].str.strip() != "", other=np.nan)
    return df


def load_reference_data(path: str) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        print(f"[WARN] Reference data not found at {path} — input drift skipped.")
        return None
    df = _read_csv(p)
    print(f"Reference data loaded: {len(df):,} rows from {p.name}")
    return df


def load_batch_input(path: str) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        print(f"[WARN] Batch input not found at {path} — input drift skipped.")
        return None
    df = _read_csv(p)
    print(f"Batch input loaded:    {len(df):,} rows from {p.name}")
    return df


def load_predictions(path: str) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        print(f"[WARN] Predictions file not found at {path} — prediction drift skipped.")
        return None
    df = pd.read_csv(p)
    print(f"Predictions loaded:    {len(df):,} rows from {p.name}")
    return df


def load_eval_data(path: str) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        print(f"[INFO] Evaluation dataset not found at {path} — performance monitoring skipped.")
        return None
    df = _read_csv(p)
    print(f"Evaluation data loaded: {len(df):,} rows from {p.name}")
    return df


def load_model(path: str):
    p = Path(path)
    if not p.exists():
        print(f"[WARN] Model not found at {path} — performance monitoring skipped.")
        return None
    return joblib.load(p)


# ---------------------------------------------------------------------------
# 1. Input data drift
# ---------------------------------------------------------------------------

def _psi_score(reference: np.ndarray, current: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index for a numeric feature.
    PSI < 0.1  → no significant drift
    PSI < 0.25 → moderate drift
    PSI >= 0.25 → significant drift
    """
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0

    # Build bucket edges from combined range
    combined = np.concatenate([ref_clean, cur_clean])
    bin_edges = np.percentile(ref_clean, np.linspace(0, 100, buckets + 1))
    bin_edges = np.unique(bin_edges)  # remove duplicates from constant distributions
    if len(bin_edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

    # Avoid division by zero / log(0) by clipping to a small value
    ref_pct = np.clip(ref_counts / len(ref_clean), 1e-6, None)
    cur_pct = np.clip(cur_counts / len(cur_clean), 1e-6, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def compute_input_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> Tuple[float, Dict]:
    """
    Compare numeric feature distributions between reference and current data.

    Returns:
        aggregated_drift_score — mean PSI across all numeric features
        feature_details        — per-feature statistics dict
    """
    details: Dict = {}
    psi_values = []
    ks_pvalues = []

    available_numeric = [f for f in NUMERIC_FEATURES if f in reference.columns and f in current.columns]

    for feature in available_numeric:
        ref_vals = reference[feature].values.astype(float)
        cur_vals = current[feature].values.astype(float)

        psi = _psi_score(ref_vals, cur_vals)
        ks_stat, ks_pval = stats.ks_2samp(
            ref_vals[~np.isnan(ref_vals)],
            cur_vals[~np.isnan(cur_vals)],
        )

        ref_mean = float(np.nanmean(ref_vals))
        cur_mean = float(np.nanmean(cur_vals))
        ref_std = float(np.nanstd(ref_vals))
        cur_std = float(np.nanstd(cur_vals))
        mean_shift_pct = abs(cur_mean - ref_mean) / max(abs(ref_mean), 1e-6) * 100

        details[feature] = {
            "reference_mean": round(ref_mean, 4),
            "current_mean": round(cur_mean, 4),
            "mean_shift_pct": round(mean_shift_pct, 2),
            "reference_std": round(ref_std, 4),
            "current_std": round(cur_std, 4),
            "psi": round(psi, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_pval), 4),
            "drift_flag": bool(psi >= 0.1 or ks_pval < 0.05),
        }
        psi_values.append(psi)
        ks_pvalues.append(ks_pval)

    # Categorical feature drift — Jensen-Shannon divergence approximation via chi-squared
    available_categorical = [
        f for f in CATEGORICAL_FEATURES if f in reference.columns and f in current.columns
    ]
    cat_drift_scores = []
    for feature in available_categorical:
        ref_counts = reference[feature].fillna("__missing__").value_counts(normalize=True)
        cur_counts = current[feature].fillna("__missing__").value_counts(normalize=True)
        all_cats = set(ref_counts.index) | set(cur_counts.index)
        ref_p = np.array([ref_counts.get(c, 1e-6) for c in all_cats])
        cur_p = np.array([cur_counts.get(c, 1e-6) for c in all_cats])
        ref_p /= ref_p.sum()
        cur_p /= cur_p.sum()
        m = (ref_p + cur_p) / 2
        js_div = 0.5 * (np.sum(ref_p * np.log(ref_p / m)) + np.sum(cur_p * np.log(cur_p / m)))
        details[feature] = {
            "type": "categorical",
            "js_divergence": round(float(js_div), 4),
            "drift_flag": bool(js_div >= 0.05),
        }
        cat_drift_scores.append(float(js_div))

    # Aggregate: mean PSI over numeric features (primary drift score)
    aggregated = float(np.mean(psi_values)) if psi_values else 0.0
    drifted_features = sum(1 for d in details.values() if d.get("drift_flag", False))

    return round(aggregated, 4), {
        "aggregated_psi": round(aggregated, 4),
        "drifted_feature_count": drifted_features,
        "total_features_checked": len(details),
        "features": details,
    }


# ---------------------------------------------------------------------------
# 2. Prediction drift
# ---------------------------------------------------------------------------

def compute_prediction_drift(
    reference_preds: Optional[pd.DataFrame],
    current_preds: pd.DataFrame,
) -> Tuple[float, Dict]:
    """
    Analyse the prediction score distribution in the current batch.
    If reference_preds is provided (e.g. from the training labels),
    also compare distributions. Otherwise reports distribution stats only.
    """
    if "propensity_score" not in current_preds.columns:
        print("[WARN] 'propensity_score' column missing from predictions — prediction drift skipped.")
        return 0.0, {}

    cur_scores = current_preds["propensity_score"].dropna().values
    cur_mean = float(np.mean(cur_scores))
    cur_std = float(np.std(cur_scores))
    cur_pos_rate = float((cur_scores >= 0.5).mean())  # fraction predicted positive

    details: Dict = {
        "current_mean_score": round(cur_mean, 4),
        "current_std_score": round(cur_std, 4),
        "current_positive_rate": round(cur_pos_rate, 4),
        "score_p10": round(float(np.percentile(cur_scores, 10)), 4),
        "score_p50": round(float(np.percentile(cur_scores, 50)), 4),
        "score_p90": round(float(np.percentile(cur_scores, 90)), 4),
    }

    drift_score = 0.0

    if reference_preds is not None and "propensity_score" in reference_preds.columns:
        ref_scores = reference_preds["propensity_score"].dropna().values
        ref_mean = float(np.mean(ref_scores))
        ref_std = float(np.std(ref_scores))
        ref_pos_rate = float((ref_scores >= 0.5).mean())

        ks_stat, ks_pval = stats.ks_2samp(ref_scores, cur_scores)
        mean_shift = abs(cur_mean - ref_mean)

        details.update({
            "reference_mean_score": round(ref_mean, 4),
            "reference_std_score": round(ref_std, 4),
            "reference_positive_rate": round(ref_pos_rate, 4),
            "mean_shift": round(mean_shift, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_pval), 4),
        })
        drift_score = round(float(ks_stat), 4)
        details["drift_flag"] = ks_pval < 0.05

    return drift_score, details


# ---------------------------------------------------------------------------
# 3. Performance monitoring (demonstration — uses labelled eval set)
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    model,
    eval_df: pd.DataFrame,
) -> Dict:
    """
    Load the evaluation dataset, run inference, compute classification metrics.
    Converts 'yes'/'no' target labels to 1/0 the same way train.py does.
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        roc_auc_score,
        f1_score,
    )

    df = eval_df.copy()

    # Map target column if it contains string labels
    if TARGET_COL in df.columns:
        if df[TARGET_COL].dtype == object:
            df[TARGET_COL] = df[TARGET_COL].map({"yes": 1, "no": 0})
        y_true = df[TARGET_COL].dropna().astype(int)
        df = df.loc[y_true.index]
    else:
        print(f"[WARN] Target column '{TARGET_COL}' not found in eval data — "
              "performance metrics skipped.")
        return {}

    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        print(f"[WARN] Missing feature columns in eval data: {missing_cols} — "
              "performance metrics skipped.")
        return {}

    X = df[FEATURE_COLS]
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "eval_rows": len(y_true),
    }
    print(f"Performance — Accuracy: {metrics['accuracy']}, "
          f"ROC-AUC: {metrics['roc_auc']}, "
          f"F1: {metrics['f1']}")
    return metrics


# ---------------------------------------------------------------------------
# HTML report generator
# ---------------------------------------------------------------------------

def _drift_badge(score: float, low: float = 0.1, high: float = 0.25) -> str:
    if score < low:
        return f'<span style="color:#2e7d32;font-weight:bold">LOW ({score:.4f})</span>'
    if score < high:
        return f'<span style="color:#f57c00;font-weight:bold">MODERATE ({score:.4f})</span>'
    return f'<span style="color:#c62828;font-weight:bold">HIGH ({score:.4f})</span>'


def _metric_row(label: str, value) -> str:
    return f"<tr><td>{label}</td><td><strong>{value}</strong></td></tr>"


def generate_html_report(metrics: Dict, timestamp: str) -> str:
    """Build a self-contained HTML monitoring report from the metrics dict."""
    inp = metrics.get("input_drift", {})
    pred = metrics.get("prediction_drift", {})
    perf = metrics.get("performance", {})

    input_score = metrics.get("input_drift_score", 0.0)
    pred_score = metrics.get("prediction_drift_score", 0.0)

    # --- Feature drift table rows ---
    feats_html = ""
    for fname, fdata in inp.get("features", {}).items():
        flag_icon = "&#9888;" if fdata.get("drift_flag") else "&#10003;"
        if fdata.get("type") == "categorical":
            feats_html += (
                "<tr>"
                f"<td>{fname}</td><td>categorical</td>"
                f"<td colspan='3'>JS divergence: {fdata.get('js_divergence', 'N/A')}</td>"
                f"<td>{flag_icon}</td>"
                "</tr>"
            )
        else:
            feats_html += (
                "<tr>"
                f"<td>{fname}</td>"
                f"<td>{fdata.get('reference_mean', 'N/A')}</td>"
                f"<td>{fdata.get('current_mean', 'N/A')}</td>"
                f"<td>{fdata.get('mean_shift_pct', 'N/A')}%</td>"
                f"<td>PSI {fdata.get('psi', 'N/A')}</td>"
                f"<td>{flag_icon}</td>"
                "</tr>"
            )

    # --- Performance metric rows ---
    perf_html = ""
    if perf:
        for key, val in perf.items():
            if key != "eval_rows":
                perf_html += _metric_row(key.replace("_", " ").title(), val)

    # --- Performance summary cards ---
    perf_cards = ""
    if perf:
        for k, v in perf.items():
            if k != "eval_rows":
                label = k.replace("_", " ").title()
                perf_cards += (
                    f'<div class="card"><h3>{label}</h3>'
                    f'<div class="value">{v}</div></div>'
                )
    else:
        perf_cards = (
            '<div class="card"><h3>Performance</h3>'
            '<div class="value" style="color:#999">N/A</div></div>'
        )

    # --- Input drift section ---
    if not inp:
        input_section = "<p>Reference data or batch input not available — drift not computed.</p>"
    else:
        n_total = inp.get("total_features_checked", 0)
        n_drifted = inp.get("drifted_feature_count", 0)
        input_section = (
            f"<p>Checked {n_total} features. "
            f"<strong>{n_drifted}</strong> feature(s) flagged for drift "
            "(PSI &ge; 0.10 or KS p &lt; 0.05).</p>"
            f"<p>Aggregated drift: {_drift_badge(input_score)}</p>"
            "<table>"
            "<tr><th>Feature</th><th>Reference Mean</th><th>Current Mean</th>"
            "<th>Mean Shift</th><th>Score</th><th>Flag</th></tr>"
            f"{feats_html}"
            "</table>"
        )

    # --- Prediction drift section ---
    if not pred:
        pred_section = "<p>Predictions file not available — drift not computed.</p>"
    else:
        pred_rows = "".join(
            _metric_row(k.replace("_", " ").title(), v)
            for k, v in pred.items() if k != "drift_flag"
        )
        pred_section = f"<table>{pred_rows}</table>"

    # --- Performance section ---
    if not perf:
        perf_section = "<p>Evaluation dataset not available — performance monitoring skipped.</p>"
    else:
        eval_rows = perf.get("eval_rows", "?")
        perf_section = (
            f"<p><em>Performance computed on labelled evaluation dataset "
            f"({eval_rows} rows). Not reflective of live production performance.</em></p>"
            f"<table>{perf_html}</table>"
        )

    html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="UTF-8">\n'
        f"<title>Model Monitoring Report &mdash; {timestamp}</title>\n"
        "<style>\n"
        "  body { font-family: Arial, sans-serif; margin: 40px; color: #333; }\n"
        "  h1 { color: #1565c0; }\n"
        "  h2 { color: #1565c0; border-bottom: 1px solid #ccc; padding-bottom: 4px; }\n"
        "  table { border-collapse: collapse; width: 100%; margin-bottom: 24px; }\n"
        "  th { background: #1565c0; color: white; padding: 8px 12px; text-align: left; }\n"
        "  td { padding: 6px 12px; border-bottom: 1px solid #e0e0e0; }\n"
        "  tr:hover { background: #f5f5f5; }\n"
        "  .summary-grid { display: grid; "
        "grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); "
        "gap: 16px; margin-bottom: 32px; }\n"
        "  .card { background: #f9f9f9; border: 1px solid #e0e0e0; "
        "border-radius: 8px; padding: 16px; }\n"
        "  .card h3 { margin: 0 0 8px 0; font-size: 14px; color: #666; }\n"
        "  .card .value { font-size: 28px; font-weight: bold; color: #1565c0; }\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<h1>Marketing Propensity &mdash; Model Monitoring Report</h1>\n"
        f"<p><strong>Generated:</strong> {timestamp}</p>\n"
        '<div class="summary-grid">\n'
        '  <div class="card">\n'
        "    <h3>Input Drift Score (mean PSI)</h3>\n"
        f'    <div class="value">{input_score:.4f}</div>\n'
        "  </div>\n"
        '  <div class="card">\n'
        "    <h3>Prediction Drift Score (KS stat)</h3>\n"
        f'    <div class="value">{pred_score:.4f}</div>\n'
        "  </div>\n"
        f"  {perf_cards}\n"
        "</div>\n"
        "<h2>Input Data Drift</h2>\n"
        f"{input_section}\n"
        "<h2>Prediction Drift</h2>\n"
        f"{pred_section}\n"
        "<h2>Model Performance (Demonstration)</h2>\n"
        f"{perf_section}\n"
        "<hr>\n"
        '<p style="color:#999;font-size:12px">\n'
        "  Marketing Propensity MLOps &mdash; model monitoring component.\n"
        "  Drift thresholds: PSI &lt; 0.10 = stable, 0.10&ndash;0.25 = moderate, "
        "&ge; 0.25 = significant.\n"
        "</p>\n"
        "</body>\n"
        "</html>"
    )
    return html


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run model monitoring checks.")
    parser.add_argument("--reference_data", default="data/bank_marketing_data.csv",
                        help="Full training/reference dataset (for input drift baseline)")
    parser.add_argument("--batch_input", default="data/score_data.csv",
                        help="Batch input CSV used for the most recent scoring run")
    parser.add_argument("--predictions", default="outputs/predictions.csv",
                        help="Predictions CSV produced by the batch scoring job")
    parser.add_argument("--eval_data", default="data/train_data.csv",
                        help="Labelled dataset for demonstration performance monitoring")
    parser.add_argument("--model_path", default="models/model.pkl",
                        help="Path to the trained model artifact")
    parser.add_argument("--output_dir", default="monitoring_outputs",
                        help="Directory to write monitoring outputs")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(f"\n=== Model Monitoring — {timestamp} ===\n")

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    reference_df = load_reference_data(args.reference_data)
    batch_df = load_batch_input(args.batch_input)
    predictions_df = load_predictions(args.predictions)
    eval_df = load_eval_data(args.eval_data)
    model = load_model(args.model_path)

    metrics: Dict = {"timestamp": timestamp}

    # ------------------------------------------------------------------
    # 1. Input drift
    # ------------------------------------------------------------------
    input_drift_score = 0.0
    input_drift_details: Dict = {}

    if reference_df is not None and batch_df is not None:
        print("\n--- Input Data Drift ---")
        input_drift_score, input_drift_details = compute_input_drift(reference_df, batch_df)
        print(f"Aggregated input drift score (mean PSI): {input_drift_score:.4f}")
        drifted = input_drift_details.get("drifted_feature_count", 0)
        total = input_drift_details.get("total_features_checked", 0)
        print(f"Features with drift: {drifted} / {total}")
    else:
        print("\n--- Input Data Drift: SKIPPED (missing data) ---")

    metrics["input_drift_score"] = input_drift_score
    metrics["input_drift"] = input_drift_details

    # ------------------------------------------------------------------
    # 2. Prediction drift
    # ------------------------------------------------------------------
    pred_drift_score = 0.0
    pred_drift_details: Dict = {}

    if predictions_df is not None:
        print("\n--- Prediction Drift ---")
        pred_drift_score, pred_drift_details = compute_prediction_drift(None, predictions_df)
        print(f"Prediction drift score (KS stat):       {pred_drift_score:.4f}")
        print(f"Current positive prediction rate:       "
              f"{pred_drift_details.get('current_positive_rate', 'N/A')}")
    else:
        print("\n--- Prediction Drift: SKIPPED (predictions not found) ---")

    metrics["prediction_drift_score"] = pred_drift_score
    metrics["prediction_drift"] = pred_drift_details

    # ------------------------------------------------------------------
    # 3. Performance monitoring
    # ------------------------------------------------------------------
    perf_metrics: Dict = {}

    if model is not None and eval_df is not None:
        print("\n--- Performance Monitoring (Demonstration) ---")
        perf_metrics = compute_performance_metrics(model, eval_df)
        metrics["accuracy"] = perf_metrics.get("accuracy")
        metrics["precision"] = perf_metrics.get("precision")
        metrics["recall"] = perf_metrics.get("recall")
        metrics["f1"] = perf_metrics.get("f1")
        metrics["roc_auc"] = perf_metrics.get("roc_auc")
    else:
        print("\n--- Performance Monitoring: SKIPPED (model or eval data not available) ---")
        metrics["accuracy"] = None
        metrics["precision"] = None
        metrics["recall"] = None
        metrics["f1"] = None
        metrics["roc_auc"] = None

    metrics["performance"] = perf_metrics

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    metrics_filename = f"monitoring_metrics_{timestamp}.json"
    metrics_path = os.path.join(args.output_dir, metrics_filename)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nMetrics written to: {metrics_path}")

    report_filename = f"monitoring_report_{timestamp}.html"
    report_path = os.path.join(args.output_dir, report_filename)
    html_content = generate_html_report(metrics, timestamp)
    with open(report_path, "w") as f:
        f.write(html_content)
    print(f"Report written to:  {report_path}")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n=== Monitoring Summary ===")
    print(f"  Input drift score (mean PSI):     {input_drift_score:.4f}  "
          f"({'LOW' if input_drift_score < 0.1 else 'MODERATE' if input_drift_score < 0.25 else 'HIGH'})")
    print(f"  Prediction drift score (KS stat): {pred_drift_score:.4f}")
    if perf_metrics:
        print(f"  Accuracy:  {perf_metrics.get('accuracy', 'N/A')}")
        print(f"  ROC-AUC:   {perf_metrics.get('roc_auc', 'N/A')}")


if __name__ == "__main__":
    main()
