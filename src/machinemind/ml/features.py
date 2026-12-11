
"""Feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from machinemind.data_io import (
    IDENTIFIERS,
    MODE_FLAGS,
    SENSOR_FEATURES,
    TARGET,
)

TYPE_CATEGORIES = ["H", "L", "M"]

INPUT_COLUMNS = ["type"] + SENSOR_FEATURES

ENGINEERED = [
    "temp_diff_k",
    "power_w",
    "wear_x_torque",
]

FORBIDDEN_FEATURES = set(MODE_FLAGS) | set(IDENTIFIERS) | {TARGET}

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:

    missing = [c for c in INPUT_COLUMNS if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    out = df.copy()

    out["temp_diff_k"] = (
        out["process_temp_k"] - out["air_temp_k"]
    )

    out["power_w"] = (
        out["torque_nm"]
        * out["rot_speed_rpm"]
        * 2 * np.pi / 60
    )

    out["wear_x_torque"] = (
        out["tool_wear_min"] * out["torque_nm"]
    )

    return out

def get_xy(df: pd.DataFrame):

    X = df[INPUT_COLUMNS].copy()
    y = df[TARGET].copy()

    return X, y

def build_preprocessor(
    use_engineered: bool = True,
    scale: bool = True
) -> Pipeline:

    numeric = SENSOR_FEATURES + (
        ENGINEERED if use_engineered else []
    )

    columns = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler() if scale else "passthrough",
                numeric,
            ),
            (
                "cat",
                OneHotEncoder(
                    categories=[TYPE_CATEGORIES],
                    handle_unknown="error",
                    sparse_output=False,
                ),
                ["type"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline([
        (
            "engineer",
            FunctionTransformer(
                add_engineered_features,
                validate=False,
            ),
        ),
        ("columns", columns),
    ])

def build_model_pipeline(
    estimator,
    use_engineered: bool = True,
    scale: bool = True,
) -> Pipeline:

    return Pipeline([
        (
            "features",
            build_preprocessor(use_engineered, scale),
        ),
        ("model", estimator),
    ])

def feature_names(pipeline: Pipeline) -> list[str]:

    return list(
        pipeline.named_steps["features"]
        .named_steps["columns"]
        .get_feature_names_out()
    )