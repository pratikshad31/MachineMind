"""Load saved artefacts once and score raw rows."""
from __future__ import annotations

import json

import joblib
import pandas as pd

from machinemind.config import MODELS_DIR
from machinemind.ml.features import INPUT_COLUMNS

MODEL_PATH = MODELS_DIR / "failure_model.joblib"
META_PATH = MODELS_DIR / "failure_model_meta.json"


def load_failure_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python scripts/train.py")
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


def predict_risk(df: pd.DataFrame, model, meta: dict) -> pd.DataFrame:
    """Risk categories are relative to the tuned threshold (heuristic, not calibrated bands):
    high >= threshold; elevated >= threshold/2; otherwise low."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    proba = model.predict_proba(df[INPUT_COLUMNS])[:, 1]
    thr = meta["threshold"]
    cat = pd.cut(proba, bins=[-1, thr / 2, thr, 2], labels=["low", "elevated", "high"], right=False)
    return pd.DataFrame({"risk_probability": proba, "above_threshold": proba >= thr,
                         "risk_category": cat.astype(str)}, index=df.index)