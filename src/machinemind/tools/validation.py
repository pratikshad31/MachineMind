
"""Validate uploaded sensor data. Never imputes: bad values are rejected with clear messages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from machinemind.config import MAX_UPLOAD_ROWS
from machinemind.data_io import COLUMN_MAP, SENSOR_FEATURES
from machinemind.ml.features import INPUT_COLUMNS, TYPE_CATEGORIES

# Loose physical-plausibility bounds: catch unit errors and corruption,
# not to define "normal". AI4I values sit well inside these.
RANGES = {
    "air_temp_k": (200.0, 400.0),
    "process_temp_k": (200.0, 450.0),
    "rot_speed_rpm": (0.0, 20000.0),
    "torque_nm": (0.0, 500.0),
    "tool_wear_min": (0.0, 2000.0),
}
MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    clean: pd.DataFrame | None = None


def _rows(mask: pd.Series, n: int = 5) -> str:
    pos = [int(i) + 1 for i in mask.to_numpy().nonzero()[0][:n]]
    return f"first data rows (1-based): {pos}"


def validate_sensor_frame(df: pd.DataFrame, max_rows: int = MAX_UPLOAD_ROWS) -> ValidationResult:
    if df is None or len(df) == 0:
        return ValidationResult(False, ["The file contains no data rows."])
    if len(df) > max_rows:
        return ValidationResult(False, [f"Too many rows: {len(df)} (limit {max_rows})."])

    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        return ValidationResult(
            False,
            [
                f"Missing required columns: {missing}. "
                f"Expected: {INPUT_COLUMNS} (or the original AI4I headers)."
            ],
        )

    clean = df[INPUT_COLUMNS].copy()  # label, mode flags and IDs are dropped here
    errors, warnings = [], []

    clean["type"] = clean["type"].astype(str).str.strip().str.upper()
    bad = ~clean["type"].isin(TYPE_CATEGORIES)
    if bad.any():
        errors.append(
            f"'type': {int(bad.sum())} invalid values "
            f"(allowed {TYPE_CATEGORIES}); {_rows(bad)}"
        )

    for col in SENSOR_FEATURES:
        num = pd.to_numeric(clean[col], errors="coerce")
        bad = num.isna()
        if bad.any():
            errors.append(
                f"'{col}': {int(bad.sum())} missing or non-numeric values; {_rows(bad)}"
            )
        lo, hi = RANGES[col]
        out = num.notna() & ((num < lo) | (num > hi))
        if out.any():
            errors.append(
                f"'{col}': {int(out.sum())} values outside plausible range "
                f"[{lo}, {hi}] (wrong unit?); {_rows(out)}"
            )
        clean[col] = num

    if errors:
        return ValidationResult(False, errors, warnings)

    dups = int(clean.duplicated().sum())
    if dups:
        warnings.append(f"{dups} duplicated rows found (kept).")

    return ValidationResult(True, [], warnings, clean.reset_index(drop=True))
