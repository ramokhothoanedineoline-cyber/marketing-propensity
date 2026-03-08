"""
app.py — FastAPI real-time inference endpoint for the marketing propensity model.

Exposes:
  GET  /health   → liveness probe  (always 200)
  GET  /ready    → readiness probe (200 when model is loaded)
  POST /predict  → single or batch prediction

Environment variables:
  MODEL_PATH            local path to model.pkl          (default: models/model.pkl)
  MODEL_VERSION         version string for responses     (default: "1.0")
  BLOB_ACCOUNT_NAME     Azure Storage account name       (optional — triggers remote fetch)
  BLOB_CONTAINER_NAME   container holding model.pkl      (default: models)
  BLOB_MODEL_NAME       blob name of model.pkl           (default: model.pkl)

Usage (local):
    uvicorn src.serve.app:app --host 0.0.0.0 --port 5000 --reload
"""

import os
import pickle
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Feature schema — must stay in sync with train.py constants
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month", "poutcome",
]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class CustomerFeatures(BaseModel):
    age: float
    balance: float
    day: float
    campaign: float
    pdays: float
    previous: float
    job: Optional[str] = None
    marital: Optional[str] = None
    education: Optional[str] = None
    default: Optional[str] = None
    housing: Optional[str] = None
    loan: Optional[str] = None
    contact: Optional[str] = None
    month: Optional[str] = None
    poutcome: Optional[str] = None


class PredictRequest(BaseModel):
    instances: List[CustomerFeatures]


class PredictResponse(BaseModel):
    predictions: List[int]
    propensity_scores: List[float]
    model_version: str = "unknown"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Marketing Propensity API",
    description="Predicts customer subscription propensity for marketing campaigns.",
    version="1.0.0",
)

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pkl")
_model = None
_model_version = "unknown"


def _try_download_from_blob() -> bool:
    """Attempt to pull model.pkl from Azure Blob Storage if env vars are configured."""
    account = os.environ.get("BLOB_ACCOUNT_NAME")
    if not account:
        return False
    container = os.environ.get("BLOB_CONTAINER_NAME", "models")
    blob_name = os.environ.get("BLOB_MODEL_NAME", "model.pkl")
    try:
        from src.utils.blob_utils import download_file
        download_file(account, container, blob_name, MODEL_PATH)
        return True
    except Exception as exc:
        print(f"Blob download failed: {exc}")
        return False


def load_model() -> None:
    global _model, _model_version
    if not Path(MODEL_PATH).exists():
        print(f"Model not found at {MODEL_PATH}. Attempting Azure Blob download...")
        if not _try_download_from_blob():
            raise RuntimeError(
                f"Model not found at '{MODEL_PATH}'. "
                "Either set BLOB_ACCOUNT_NAME / BLOB_CONTAINER_NAME / BLOB_MODEL_NAME "
                "environment variables, or build the image after training."
            )
    with open(MODEL_PATH, "rb") as f:
        _model = pickle.load(f)
    _model_version = os.environ.get("MODEL_VERSION", "1.0")
    print(f"Model loaded from {MODEL_PATH}  (version={_model_version})")


@app.on_event("startup")
def startup_event() -> None:
    load_model()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", tags=["ops"])
def health():
    """Liveness probe — always returns 200 OK."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    """Readiness probe — 200 when model is loaded, 503 otherwise."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready", "model_version": _model_version}


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest):
    """
    Run inference on one or more customer records.

    - **instances**: list of CustomerFeatures objects
    - Returns binary predictions (0/1) and propensity scores (0–1)
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    rows = [inst.dict() for inst in request.instances]
    df = pd.DataFrame(rows)[FEATURE_COLS]

    predictions = _model.predict(df).tolist()
    scores = _model.predict_proba(df)[:, 1].tolist()

    return PredictResponse(
        predictions=predictions,
        propensity_scores=scores,
        model_version=_model_version,
    )
