"""
tests/test_score.py — Unit tests for src/score_batch.py

Covers:
  - load_model: successful load, missing file exits
  - load_data:  delimiter detection, blank-to-NaN (shared logic with train)
  - main logic: predictions saved, output columns present, probability range,
                prediction values binary, missing feature columns exits
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from score_batch import (  # noqa: E402
    FEATURE_COLS,
    load_data,
    load_model,
    main,
)


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------
class TestLoadModel:
    def test_loads_successfully(self, tmp_model):
        model = load_model(str(tmp_model))
        assert model is not None

    def test_missing_model_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            load_model(str(tmp_path / "no_model.pkl"))


# ---------------------------------------------------------------------------
# load_data (score_batch version)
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

    def test_blank_strings_become_nan(self, tmp_path, minimal_df):
        df_copy = minimal_df.copy()
        df_copy.loc[0, "job"] = "   "
        csv = tmp_path / "blanks.csv"
        df_copy.to_csv(csv, index=False)
        loaded = load_data(str(csv))
        assert pd.isna(loaded.loc[0, "job"])

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            load_data(str(tmp_path / "gone.csv"))


# ---------------------------------------------------------------------------
# End-to-end scoring via main()
# ---------------------------------------------------------------------------
class TestScoringOutput:
    def _run_main(self, tmp_path, minimal_df, tmp_model) -> pd.DataFrame:
        """Helper: write CSV, call main(), return predictions DataFrame."""
        data_csv = tmp_path / "input.csv"
        out_csv = tmp_path / "preds.csv"
        minimal_df.to_csv(data_csv, index=False)

        # Patch sys.argv so argparse picks up our paths
        sys.argv = [
            "score_batch",
            "--data_path", str(data_csv),
            "--model_path", str(tmp_model),
            "--output_path", str(out_csv),
        ]
        main()
        return pd.read_csv(out_csv)

    def test_output_file_created(self, tmp_path, minimal_df, tmp_model):
        out_csv = tmp_path / "preds.csv"
        data_csv = tmp_path / "input.csv"
        minimal_df.to_csv(data_csv, index=False)
        sys.argv = [
            "score_batch",
            "--data_path", str(data_csv),
            "--model_path", str(tmp_model),
            "--output_path", str(out_csv),
        ]
        main()
        assert out_csv.exists()

    def test_output_has_prediction_column(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        assert "prediction" in result.columns

    def test_output_has_propensity_score_column(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        assert "propensity_score" in result.columns

    def test_row_count_matches_input(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        assert len(result) == len(minimal_df)

    def test_predictions_are_binary(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        assert set(result["prediction"].unique()).issubset({0, 1})

    def test_propensity_scores_in_range(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        assert result["propensity_score"].between(0.0, 1.0).all()

    def test_original_feature_columns_preserved(self, tmp_path, minimal_df, tmp_model):
        result = self._run_main(tmp_path, minimal_df, tmp_model)
        for col in FEATURE_COLS:
            assert col in result.columns

    def test_missing_feature_column_exits(self, tmp_path, minimal_df, tmp_model):
        bad_df = minimal_df.drop(columns=["age"])
        data_csv = tmp_path / "bad_input.csv"
        out_csv = tmp_path / "preds.csv"
        bad_df.to_csv(data_csv, index=False)
        sys.argv = [
            "score_batch",
            "--data_path", str(data_csv),
            "--model_path", str(tmp_model),
            "--output_path", str(out_csv),
        ]
        with pytest.raises(SystemExit):
            main()
