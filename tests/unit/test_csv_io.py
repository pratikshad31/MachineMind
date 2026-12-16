
import pandas as pd
import pytest

from machinemind.tools.csv_io import (
    parse_csv_bytes,
    sanitize_cell,
    sanitize_frame,
)


def test_parse_valid_csv():
    data = b"temperature,torque\n80,40\n85,45\n"
    df = parse_csv_bytes(data)

    assert len(df) == 2
    assert list(df.columns) == ["temperature", "torque"]
    assert df.iloc[0]["temperature"] == 80


def test_parse_utf8_bom_csv():
    data = b"\xef\xbb\xbftemperature,torque\n80,40\n"
    df = parse_csv_bytes(data)

    assert list(df.columns) == ["temperature", "torque"]


@pytest.mark.parametrize("data", [b"", b"   ", b"\n"])
def test_reject_empty_csv(data):
    with pytest.raises(ValueError, match="empty"):
        parse_csv_bytes(data)


def test_reject_binary_content():
    with pytest.raises(ValueError, match="binary content"):
        parse_csv_bytes(b"temperature,torque\n80,\x00")


def test_reject_invalid_utf8():
    with pytest.raises(ValueError, match="UTF-8"):
        parse_csv_bytes(b"temperature\n\xff")


def test_reject_too_many_rows():
    data = b"value\n1\n2\n3\n"

    with pytest.raises(ValueError, match="Too many rows"):
        parse_csv_bytes(data, max_rows=2)


def test_reject_too_many_columns():
    data = b"a,b,c\n1,2,3\n"

    with pytest.raises(ValueError, match="Too many columns"):
        parse_csv_bytes(data, max_cols=2)


def test_reject_malformed_csv():
    data = b'a,b\n"unterminated,2\n'

    with pytest.raises(ValueError, match="Could not parse"):
        parse_csv_bytes(data)


@pytest.mark.parametrize(
    "value",
    ["=1+1", "+SUM(A1:A2)", "-danger", "@SUM(A1)", "\tformula", "\rformula"],
)
def test_sanitize_dangerous_strings(value):
    assert sanitize_cell(value) == "'" + value


def test_sanitize_normal_string():
    assert sanitize_cell("normal text") == "normal text"


@pytest.mark.parametrize("value", [10, -10, 2.5, None])
def test_sanitize_preserves_non_strings(value):
    assert sanitize_cell(value) == value


def test_sanitize_frame_columns_and_text():
    df = pd.DataFrame({
        "=formula": ["=1+1", "normal"],
        "temperature": [80, 90],
    })

    result = sanitize_frame(df)

    assert result.columns.tolist() == ["'=formula", "temperature"]
    assert result.iloc[0, 0] == "'=1+1"
    assert result.iloc[1, 0] == "normal"
    assert result["temperature"].tolist() == [80, 90]


def test_sanitize_frame_does_not_modify_original():
    df = pd.DataFrame({"value": ["=1+1"]})

    result = sanitize_frame(df)

    assert df.iloc[0, 0] == "=1+1"
    assert result.iloc[0, 0] == "'=1+1"
