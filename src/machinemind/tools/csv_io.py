
"""CSV parsing with content checks, and export sanitising. No web framework imports."""
from __future__ import annotations

import io

import pandas as pd

from machinemind.config import MAX_UPLOAD_ROWS

# Cells starting with these can be executed as formulas by spreadsheet software.
_DANGEROUS_PREFIX = ("=", "+", "-", "@", "\t", "\r")


def parse_csv_bytes(data: bytes, max_rows: int = MAX_UPLOAD_ROWS, max_cols: int = 50) -> pd.DataFrame:
    """Raises ValueError with a user-safe message. Content checks, not just extension checks."""
    if not data or not data.strip():
        raise ValueError("The file is empty.")
    if b"\x00" in data:
        raise ValueError("The file is not a text CSV (binary content detected).")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("The file is not valid UTF-8 text.") from None
    try:
        df = pd.read_csv(io.StringIO(text), nrows=max_rows + 1, on_bad_lines="error")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not parse the CSV: {str(exc)[:200]}") from None
    if df.shape[1] > max_cols:
        raise ValueError(f"Too many columns ({df.shape[1]}; limit {max_cols}).")
    if len(df) > max_rows:
        raise ValueError(f"Too many rows (more than {max_rows}).")
    return df


def sanitize_cell(value):
    """Neutralise spreadsheet formula injection by prefixing an apostrophe. Strings only:
    real numeric cells (including negatives) are left alone."""
    if isinstance(value, str) and value and value[0] in _DANGEROUS_PREFIX:
        return "'" + value
    return value


def sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [sanitize_cell(str(c)) for c in out.columns]
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(sanitize_cell)
    return out
