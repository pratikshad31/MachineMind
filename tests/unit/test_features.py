import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from machinemind.data_io import IDENTIFIERS, MODE_FLAGS, TARGET
from machinemind.ml.features import (
    ENGINEERED, FORBIDDEN_FEATURES, INPUT_COLUMNS, add_engineered_features,
    build_model_pipeline, feature_names, get_xy,
)


def synthetic(n=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "udi": np.arange(1, n + 1),
        "product_id": [f"M{i}" for i in range(n)],
        "type": rng.choice(["L", "M", "H"], size=n),
        "air_temp_k": rng.normal(300, 2, n),
        "process_temp_k": rng.normal(310, 1, n),
        "rot_speed_rpm": rng.normal(1500, 100, n),
        "torque_nm": rng.normal(40, 10, n),
        "tool_wear_min": rng.integers(0, 250, n),
        TARGET: 0,
    })
    df.loc[:19, TARGET] = 1
    for f in MODE_FLAGS:
        df[f] = 0
    return df


def test_engineered_values_are_physically_correct():
    row = pd.DataFrame([{"type": "L", "air_temp_k": 300.0, "process_temp_k": 310.5,
                         "rot_speed_rpm": 1500, "torque_nm": 10.0, "tool_wear_min": 100}])
    out = add_engineered_features(row)
    assert out.loc[0, "temp_diff_k"] == pytest.approx(10.5)
    assert out.loc[0, "power_w"] == pytest.approx(10 * 1500 * 2 * np.pi / 60)
    assert out.loc[0, "wear_x_torque"] == pytest.approx(1000.0)


def test_engineering_does_not_mutate_input():
    df = synthetic()
    cols_before = list(df.columns)
    add_engineered_features(df)
    assert list(df.columns) == cols_before


def test_missing_input_column_raises():
    with pytest.raises(ValueError, match="Missing required"):
        add_engineered_features(synthetic().drop(columns=["torque_nm"]))


def test_get_xy_excludes_forbidden_columns():
    X, y = get_xy(synthetic())
    assert list(X.columns) == INPUT_COLUMNS
    assert not set(X.columns) & FORBIDDEN_FEATURES
    assert y.name == TARGET


@pytest.mark.parametrize("engineered,expected_n", [(False, 8), (True, 11)])
def test_pipeline_feature_count_and_no_leakage(engineered, expected_n):
    X, y = get_xy(synthetic())
    pipe = build_model_pipeline(LogisticRegression(max_iter=500), engineered)
    pipe.fit(X, y)
    names = feature_names(pipe)
    assert len(names) == expected_n
    assert not set(names) & FORBIDDEN_FEATURES
    assert (set(ENGINEERED) <= set(names)) == engineered
    assert pipe.predict_proba(X).shape == (len(X), 2)


def test_unknown_type_is_rejected():
    X, y = get_xy(synthetic())
    pipe = build_model_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    bad = X.iloc[:1].copy()
    bad["type"] = "Z"
    with pytest.raises(ValueError):
        pipe.predict_proba(bad)