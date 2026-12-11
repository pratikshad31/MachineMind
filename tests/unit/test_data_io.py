import pandas as pd
import pytest

from machinemind.data_io import COLUMN_MAP, rename_columns


def _raw_frame():
    return pd.DataFrame([{c: 0 for c in COLUMN_MAP}])


def test_rename_columns_produces_snake_case():
    out = rename_columns(_raw_frame())
    assert list(out.columns) == list(COLUMN_MAP.values())


def test_rename_columns_fails_on_missing_column():
    df = _raw_frame().drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError, match="missing columns"):
        rename_columns(df)