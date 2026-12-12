"""Anomaly detection: Isolation Forest + per-feature deviation from a reference baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from machinemind.config import RANDOM_SEED
from machinemind.data_io import SENSOR_FEATURES
from machinemind.ml.features import ENGINEERED, add_engineered_features

ANOMALY_FEATURES = SENSOR_FEATURES + ENGINEERED


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(df)[ANOMALY_FEATURES]


def fit_anomaly_model(train_df: pd.DataFrame, flag_rate: float = 0.03, seed: int = RANDOM_SEED) -> dict:
    """Unsupervised: labels are never used. The flag threshold is the training-score
    quantile that flags `flag_rate` of reference rows. That rate is a design choice
    (an alert budget), not a claim that 3% of machines are faulty."""
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1)
    iso.fit(_matrix(train_df))
    scores = -iso.score_samples(_matrix(train_df))  # higher = more anomalous
    return {"model": iso, "threshold": float(np.quantile(scores, 1 - flag_rate)),
            "features": ANOMALY_FEATURES, "flag_rate": flag_rate}


def score_anomalies(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    scores = -bundle["model"].score_samples(_matrix(df))
    return pd.DataFrame({"anomaly_score": scores,
                         "is_anomaly": scores >= bundle["threshold"]}, index=df.index)


def reference_stats(df: pd.DataFrame) -> dict:
    """Baseline statistics of the reference (training) data, per feature."""
    X, stats = _matrix(df), {}
    for f in ANOMALY_FEATURES:
        s = X[f]
        med = float(s.median())
        mad = float((s - med).abs().median())
        scale = 1.4826 * mad if mad > 0 else float(s.std())
        stats[f] = {"median": med, "scale": scale, "mean": float(s.mean()), "std": float(s.std()),
                    "min": float(s.min()), "max": float(s.max()),
                    "p1": float(s.quantile(.01)), "p5": float(s.quantile(.05)),
                    "p95": float(s.quantile(.95)), "p99": float(s.quantile(.99))}
    return stats


def feature_deviations(df: pd.DataFrame, stats: dict, z_threshold: float = 3.0) -> list[list[dict]]:
    """For each row, list measurements whose robust z-score vs the reference is >= threshold."""
    X = _matrix(df)
    result = []
    for _, row in X.iterrows():
        items = []
        for f in ANOMALY_FEATURES:
            s = stats[f]
            z = (row[f] - s["median"]) / s["scale"]
            if abs(z) >= z_threshold:
                items.append({"feature": f, "value": float(row[f]), "robust_z": float(z),
                              "reference_median": s["median"],
                              "reference_p1": s["p1"], "reference_p99": s["p99"]})
        result.append(items)
    return result