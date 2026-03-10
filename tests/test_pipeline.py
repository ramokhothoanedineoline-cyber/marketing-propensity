"""
tests/test_pipeline.py — End-to-end pipeline integration tests.

Verifies the full train → score workflow runs locally without any Azure
connection. Each test exercises the public CLI entry points (main()) and
inspects the artefacts written to disk.

Run with:
    pytest tests/test_pipeline.py -v
"""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
TRAIN_CSV = REPO_ROOT / "data" / "train_data.csv"
SCORE_CSV = REPO_ROOT / "data" / "score_data.csv"


# ---------------------------------------------------------------------------
# Session-scoped fixture: run the full pipeline once, share artefacts
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def pipeline_outputs(tmp_path_factory):
    """
    Train the model and run batch scoring in a temporary directory.
    Returns a dict of output paths so individual tests can inspect artefacts.
    """
    base = tmp_path_factory.mktemp("pipeline")
    models_dir = base / "models"
    outputs_dir = base / "outputs"
    models_dir.mkdir()
    outputs_dir.mkdir()

    model_path = models_dir / "model.pkl"
    predictions_path = outputs_dir / "predictions.csv"

    # --- train ---
    result = subprocess.run(
        [
            sys.executable,
            str(SRC / "train.py"),
            "--data_path",  str(TRAIN_CSV),
            "--output_dir", str(models_dir),
            "--force",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"train.py failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    # --- score ---
    result = subprocess.run(
        [
            sys.executable,
            str(SRC / "score_batch.py"),
            "--data_path",   str(SCORE_CSV),
            "--model_path",  str(model_path),
            "--output_path", str(predictions_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"score_batch.py failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    return {
        "models_dir":       models_dir,
        "outputs_dir":      outputs_dir,
        "model_pkl":        model_path,
        "metrics_json":     models_dir / "metrics.json",
        "clf_report_json":  models_dir / "classification_report.json",
        "model_card_json":  models_dir / "model_card.json",
        "predictions_csv":  predictions_path,
    }


# ---------------------------------------------------------------------------
# Training artefact tests
# ---------------------------------------------------------------------------
class TestTrainingArtefacts:
    def test_training_exits_zero(self, pipeline_outputs):
        # Implicitly verified by the fixture assertion — if we reach here, it passed.
        pass

    def test_model_pkl_created(self, pipeline_outputs):
        assert pipeline_outputs["model_pkl"].exists(), "models/model.pkl was not created"

    def test_model_pkl_is_loadable(self, pipeline_outputs):
        from sklearn.pipeline import Pipeline
        with open(pipeline_outputs["model_pkl"], "rb") as f:
            model = pickle.load(f)
        assert isinstance(model, Pipeline)

    def test_metrics_json_created(self, pipeline_outputs):
        assert pipeline_outputs["metrics_json"].exists(), "models/metrics.json was not created"

    def test_metrics_json_has_roc_auc(self, pipeline_outputs):
        with open(pipeline_outputs["metrics_json"]) as f:
            metrics = json.load(f)
        assert "roc_auc" in metrics
        assert 0.0 <= metrics["roc_auc"] <= 1.0

    def test_classification_report_created(self, pipeline_outputs):
        assert pipeline_outputs["clf_report_json"].exists()

    def test_model_card_created(self, pipeline_outputs):
        assert pipeline_outputs["model_card_json"].exists()


# ---------------------------------------------------------------------------
# Batch scoring artefact tests
# ---------------------------------------------------------------------------
class TestScoringArtefacts:
    def test_scoring_exits_zero(self, pipeline_outputs):
        # Implicitly verified by the fixture assertion — if we reach here, it passed.
        pass

    def test_predictions_csv_created(self, pipeline_outputs):
        assert pipeline_outputs["predictions_csv"].exists(), \
            "outputs/predictions.csv was not created"

    def test_predictions_csv_not_empty(self, pipeline_outputs):
        df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert len(df) > 0, "predictions.csv is empty"

    def test_prediction_column_exists(self, pipeline_outputs):
        df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert "prediction" in df.columns

    def test_propensity_score_column_exists(self, pipeline_outputs):
        df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert "propensity_score" in df.columns

    def test_prediction_values_are_binary(self, pipeline_outputs):
        df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert set(df["prediction"].unique()).issubset({0, 1}), \
            f"Unexpected prediction values: {df['prediction'].unique()}"

    def test_propensity_scores_in_range(self, pipeline_outputs):
        df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert df["propensity_score"].between(0.0, 1.0).all(), \
            "Some propensity scores are outside [0, 1]"

    def test_row_count_matches_input(self, pipeline_outputs):
        input_df = pd.read_csv(SCORE_CSV, sep=None, engine="python")
        output_df = pd.read_csv(pipeline_outputs["predictions_csv"])
        assert len(output_df) == len(input_df), (
            f"Row count mismatch: input={len(input_df)}, output={len(output_df)}"
        )
