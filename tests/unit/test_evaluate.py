import numpy as np
import pytest

from machinemind.ml.evaluate import bootstrap_ci, choose_threshold, threshold_metrics


def test_threshold_metrics_counts():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.6, 0.4, 0.9])
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == pytest.approx(0.5) and m["fnr"] == pytest.approx(0.5)


def test_choose_threshold_reaches_recall_target_with_best_precision():
    y = np.array([0, 0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.6, 0.5, 0.9])
    thr, rule = choose_threshold(y, p, min_recall=0.9)
    assert thr == pytest.approx(0.5)
    assert threshold_metrics(y, p, thr)["recall"] == 1.0


def test_choose_threshold_falls_back_to_f2():
    y = np.array([0, 1, 0, 1]); p = np.array([0.9, 0.8, 0.1, 0.05])
    _, rule = choose_threshold(y, p, min_recall=1.01)
    assert "F2" in rule


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(400)].astype(int)
    p = np.clip(y * 0.5 + rng.normal(0.25, 0.2, len(y)), 0, 1)
    ci = bootstrap_ci(y, p, 0.5, n_boot=200)
    point = threshold_metrics(y, p, 0.5)["recall"]
    assert ci["recall"][0] <= point <= ci["recall"][1]