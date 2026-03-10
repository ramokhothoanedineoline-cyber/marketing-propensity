"""
tests/test_train.py — Unit tests for src/train.py

Covers:
  - load_data: delimiter detection, BOM handling, blank-to-NaN, missing file
  - validate_columns: target encoding, bad target values, missing columns
  - build_pipeline: correct step names and estimator types
  - train_evaluate: output shape, ROC-AUC range, leakage-column drop
  - save_artifacts: all four artefact files written with expected keys
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.pipeline import Pipeline  # noqa: E402

from train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    LEAKAGE_COLS,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_pipeline,
    load_data,
    save_artifacts,
    train_evaluate,
    validate_columns,
)


# ---------------------------------------------------------------------------
# load_data
# ---------------------------------------------------------------------------
class TestLoadData:
    def test_comma_delimited(self, tmp_path, minimal_df):
        csv = tmp_path / "data.csv"
        minimal_df.to_csv(csv, index=False)
        df = load_data(str(csv))
        assert len(df) == len(minimal_df)

    def test_semicolon_delimited(self, tmp_path, minimal_df):
        csv = tmp_path / "data.csv"
        minimal_df.to_csv(csv, sep=";", index=False)
        df = load_data(str(csv))
        assert len(df) == len(minimal_df)

    def test_bom_stripped(self, tmp_path, minimal_df):
        csv = tmp_path / "bom.csv"
        csv.write_bytes(b"\xef\xbb\xbf" + minimal_df.to_csv(index=False).encode("utf-8"))
        df = load_data(str(csv))
        # BOM must not appear in any column name
        assert all("\ufeff" not in col for col in df.columns)

    def test_blank_strings_become_nan(self, tmp_path, minimal_df):
        df_copy = minimal_df.copy()
        df_copy.loc[0, "job"] = "   "
        csv = tmp_path / "blanks.csv"
        df_copy.to_csv(csv, index=False)
        loaded = load_data(str(csv))
        assert pd.isna(loaded.loc[0, "job"])

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            load_data(str(tmp_path / "nonexistent.csv"))


# ---------------------------------------------------------------------------
# validate_columns
# ---------------------------------------------------------------------------
class TestValidateColumns:
    def test_target_encoded(self, minimal_df):
        df = validate_columns(minimal_df)
        assert set(df[TARGET_COL].unique()).issubset({0, 1})

    def test_yes_maps_to_1(self, minimal_df):
        df = validate_columns(minimal_df)
        yes_rows = minimal_df[TARGET_COL] == "yes"
        assert (df.loc[yes_rows, TARGET_COL] == 1).all()

    def test_no_maps_to_0(self, minimal_df):
        df = validate_columns(minimal_df)
        no_rows = minimal_df[TARGET_COL] == "no"
        assert (df.loc[no_rows, TARGET_COL] == 0).all()

    def test_bad_target_raises(self, minimal_df):
        bad = minimal_df.copy()
        bad.loc[0, TARGET_COL] = "maybe"
        with pytest.raises(ValueError, match="not 'yes' or 'no'"):
            validate_columns(bad)

    def test_missing_target_raises(self, minimal_df):
        with pytest.raises(ValueError, match="Target column"):
            validate_columns(minimal_df.drop(columns=[TARGET_COL]))

    def test_missing_numeric_column_raises(self, minimal_df):
        with pytest.raises(ValueError, match="numeric feature"):
            validate_columns(minimal_df.drop(columns=["age"]))

    def test_missing_categorical_column_raises(self, minimal_df):
        with pytest.raises(ValueError, match="categorical feature"):
            validate_columns(minimal_df.drop(columns=["job"]))


# ---------------------------------------------------------------------------
# build_pipeline
# ---------------------------------------------------------------------------
class TestBuildPipeline:
    def test_returns_pipeline(self):
        assert isinstance(build_pipeline(), Pipeline)

    def test_has_preprocessor_and_classifier(self):
        pipe = build_pipeline()
        step_names = [name for name, _ in pipe.steps]
        assert "preprocessor" in step_names
        assert "classifier" in step_names

    def test_classifier_is_logistic_regression(self):
        from sklearn.linear_model import LogisticRegression
        pipe = build_pipeline()
        assert isinstance(pipe.named_steps["classifier"], LogisticRegression)


# ---------------------------------------------------------------------------
# train_evaluate
# ---------------------------------------------------------------------------
class TestTrainEvaluate:
    def test_returns_pipeline_and_results(self, validated_df):
        pipeline, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        assert isinstance(pipeline, Pipeline)
        assert isinstance(results, dict)

    def test_roc_auc_in_valid_range(self, validated_df):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        assert 0.0 <= results["roc_auc"] <= 1.0

    def test_row_count_correct(self, validated_df):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        assert results["row_count"] == len(validated_df)

    def test_leakage_columns_dropped(self, validated_df):
        df_with_leakage = validated_df.copy()
        df_with_leakage["duration"] = 999
        df_with_leakage["post_campaign_action"] = "called"
        pipeline, results = train_evaluate(df_with_leakage, test_size=0.2, random_state=0)
        assert set(results["dropped_leakage_cols"]) == set(LEAKAGE_COLS)

    def test_pipeline_predicts_correct_shape(self, validated_df, trained_pipeline):
        X = validated_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        preds = trained_pipeline.predict(X)
        assert preds.shape == (len(validated_df),)

    def test_pipeline_predict_proba_two_classes(self, validated_df, trained_pipeline):
        X = validated_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        proba = trained_pipeline.predict_proba(X)
        assert proba.shape == (len(validated_df), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# save_artifacts
# ---------------------------------------------------------------------------
class TestSaveArtifacts:
    def test_all_files_created(self, tmp_path, validated_df, trained_pipeline):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        paths = save_artifacts(trained_pipeline, results, str(tmp_path))
        for key in ("model.pkl", "metrics.json", "classification_report.json", "model_card.json"):
            assert key in paths
            assert Path(paths[key]).exists()

    def test_model_pkl_is_loadable(self, tmp_path, validated_df, trained_pipeline):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        save_artifacts(trained_pipeline, results, str(tmp_path))
        with open(tmp_path / "model.pkl", "rb") as f:
            loaded = pickle.load(f)
        assert isinstance(loaded, Pipeline)

    def test_metrics_json_has_required_keys(self, tmp_path, validated_df, trained_pipeline):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        save_artifacts(trained_pipeline, results, str(tmp_path))
        with open(tmp_path / "metrics.json") as f:
            metrics = json.load(f)
        for key in ("roc_auc", "test_size", "random_state", "row_count", "positive_rate"):
            assert key in metrics

    def test_model_card_has_required_keys(self, tmp_path, validated_df, trained_pipeline):
        _, results = train_evaluate(validated_df, test_size=0.2, random_state=0)
        save_artifacts(trained_pipeline, results, str(tmp_path))
        with open(tmp_path / "model_card.json") as f:
            card = json.load(f)
        for key in ("model_type", "target", "numeric_features", "categorical_features"):
            assert key in card
