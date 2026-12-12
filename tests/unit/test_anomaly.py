import numpy as np
import pandas as pd

from machinemind.ml.anomaly import (
    feature_deviations,
    fit_anomaly_model,
    reference_stats,
    score_anomalies,
)
from machinemind.ml.explain import positive_class_values


def make_data(n=1000, seed=0):
    rng = np.random.default_rng(seed)

    return pd.DataFrame({
        "type": rng.choice(["L", "M", "H"], n),
        "air_temp_k": rng.normal(300, 2, n),
        "process_temp_k": rng.normal(310, 1, n),
        "rot_speed_rpm": rng.normal(1500, 100, n),
        "torque_nm": rng.normal(40, 5, n),
        "tool_wear_min": rng.integers(0, 250, n),
    })


def test_deviation_flags_extreme_torque_only():
    df = make_data()
    stats = reference_stats(df)

    row = df.iloc[[0]].copy()
    row["torque_nm"] = 90.0

    flagged = {
        item["feature"]
        for item in feature_deviations(row, stats)[0]
    }

    assert "torque_nm" in flagged
    assert "air_temp_k" not in flagged


def test_isolation_forest_scores_outlier_higher():
    df = make_data()
    bundle = fit_anomaly_model(df)

    outlier = df.iloc[[0]].copy()
    outlier["torque_nm"] = 120.0
    outlier["rot_speed_rpm"] = 4000.0

    result = score_anomalies(bundle, outlier)

    assert result.anomaly_score.iloc[0] > bundle["threshold"]


def test_positive_class_values_handles_all_shapes():
    a = np.zeros((4, 3))

    assert positive_class_values([a, a + 1]).mean() == 1
    assert positive_class_values(
        np.stack([a, a + 2], axis=2)
    ).mean() == 2
    assert positive_class_values(a).shape == (4, 3)