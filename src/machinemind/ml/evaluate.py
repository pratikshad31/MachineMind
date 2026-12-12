"""Metrics, threshold selection and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score,
)


def threshold_metrics(y, proba, thr: float) -> dict:
    y = np.asarray(y)
    pred = np.asarray(proba) >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(thr), "precision": precision, "recall": recall, "f1": f1,
            "fnr": 1 - recall, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def ranking_metrics(y, proba) -> dict:
    p = np.asarray(proba)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
    }


def choose_threshold(y, proba, min_recall: float = 0.90) -> tuple[float, str]:
    """Pick a decision threshold on VALIDATION data.

    Rule: among thresholds reaching recall >= min_recall, take the one with the
    highest precision (ties: the highest threshold). If none reach it, maximise
    F2 (recall weighted above precision). In maintenance a missed failure is
    usually costlier than a false alarm, hence the recall-first rule.
    Predict positive when proba >= threshold.
    """
    p, r, t = precision_recall_curve(y, proba)
    p, r = p[:-1], r[:-1]  # align with thresholds
    ok = np.where(r >= min_recall)[0]
    if len(ok):
        best_p = p[ok].max()
        best = ok[p[ok] == best_p][-1]
        return float(t[best]), f"highest precision with recall >= {min_recall}"
    f2 = 5 * p * r / np.maximum(4 * p + r, 1e-12)
    return float(t[int(np.argmax(f2))]), f"max F2 (recall >= {min_recall} unreachable)"


def bootstrap_ci(y, proba, thr: float, n_boot: int = 1000, seed: int = 42) -> dict:
    """95% percentile CIs, resampling positives and negatives separately.
    With ~50 positives these intervals are wide: report them, not just point values."""
    y, proba = np.asarray(y), np.asarray(proba)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {"pr_auc": [], "precision": [], "recall": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = threshold_metrics(y[idx], proba[idx], thr)
        out["pr_auc"].append(average_precision_score(y[idx], proba[idx]))
        out["precision"].append(m["precision"])
        out["recall"].append(m["recall"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in out.items()}