
"""Stratified train/validation/test split (70/15/15)."""

from __future__ import annotations

import pandas as pd

from sklearn.model_selection import train_test_split

from machinemind.config import PROCESSED_DIR, RANDOM_SEED
from machinemind.data_io import TARGET

def make_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    val_size: float = 0.15,
    test_size: float = 0.15,
):

    train, temp = train_test_split(
        df,
        test_size=val_size + test_size,
        stratify=df[TARGET],
        random_state=seed,
    )

    val, test = train_test_split(
        temp,
        test_size=test_size / (val_size + test_size),
        stratify=temp[TARGET],
        random_state=seed,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )

def load_split(name: str) -> pd.DataFrame:

    if name not in {"train", "val", "test"}:
        raise ValueError(
            "name must be 'train', 'val' or 'test'"
        )

    path = PROCESSED_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/make_split.py"
        )

    return pd.read_csv(path)