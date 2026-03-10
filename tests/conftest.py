"""
Shared pytest fixtures for the marketing-propensity test suite.

Provides:
  - minimal_df       : a small but complete DataFrame with all required columns
  - validated_df     : minimal_df after validate_columns (target encoded as 0/1)
  - trained_pipeline : a fitted sklearn Pipeline over validated_df
  - tmp_model        : path to a serialised model.pkl in a tmp directory
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make src/ importable regardless of where pytest is invoked from
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_pipeline,
    validate_columns,
)


def _make_minimal_df(n: int = 120) -> pd.DataFrame:
    """Return a DataFrame with all required feature columns and a binary target."""
    rng = np.random.default_rng(42)
    data = {
        # Numeric features
        "age":      rng.integers(18, 80, n).astype(float),
        "balance":  rng.integers(-500, 10000, n).astype(float),
        "day":      rng.integers(1, 31, n).astype(float),
        "campaign": rng.integers(1, 10, n).astype(float),
        "pdays":    rng.integers(-1, 400, n).astype(float),
        "previous": rng.integers(0, 5, n).astype(float),
        # Categorical features
        "job":       rng.choice(["admin.", "blue-collar", "management"], n),
        "marital":   rng.choice(["married", "single", "divorced"], n),
        "education": rng.choice(["primary", "secondary", "tertiary"], n),
        "default":   rng.choice(["yes", "no"], n),
        "housing":   rng.choice(["yes", "no"], n),
        "loan":      rng.choice(["yes", "no"], n),
        "contact":   rng.choice(["cellular", "telephone", "unknown"], n),
        "month":     rng.choice(["jan", "feb", "mar", "apr", "may", "jun"], n),
        "poutcome":  rng.choice(["success", "failure", "unknown", "other"], n),
        # Target — both classes present so stratify works
        TARGET_COL:  (["yes"] * (n // 2)) + (["no"] * (n - n // 2)),
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def minimal_df() -> pd.DataFrame:
    return _make_minimal_df()


@pytest.fixture(scope="session")
def validated_df(minimal_df) -> pd.DataFrame:
    return validate_columns(minimal_df)


@pytest.fixture(scope="session")
def trained_pipeline(validated_df):
    from train import train_evaluate
    pipeline, _ = train_evaluate(validated_df, test_size=0.2, random_state=0)
    return pipeline


@pytest.fixture
def tmp_model(tmp_path, trained_pipeline) -> Path:
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(trained_pipeline, f)
    return model_path


@pytest.fixture
def feature_cols() -> list:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES
