import numpy as np
import pandas as pd
import pytest

from machinemind.data_io import TARGET
from machinemind.ml.split import make_splits


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    n = 10_000
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=340, replace=False)] = 1
    return pd.DataFrame({"udi": np.arange(n), TARGET: y})


def test_sizes_and_disjointness(df):
    tr, va, te = make_splits(df)
    assert (len(tr), len(va), len(te)) == (7000, 1500, 1500)
    assert not (set(tr.udi) & set(va.udi) or set(tr.udi) & set(te.udi) or set(va.udi) & set(te.udi))
    assert len(set(tr.udi) | set(va.udi) | set(te.udi)) == len(df)


def test_stratification_preserves_failure_rate(df):
    for part in make_splits(df):
        assert part[TARGET].mean() == pytest.approx(df[TARGET].mean(), abs=0.003)


def test_reproducible_with_same_seed_and_different_otherwise(df):
    a = make_splits(df, seed=42)[0].udi.tolist()
    assert a == make_splits(df, seed=42)[0].udi.tolist()
    assert a != make_splits(df, seed=7)[0].udi.tolist()