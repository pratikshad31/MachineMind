
from __future__ import annotations

from typing import TypedDict

import pandas as pd


class InvestigationState(TypedDict, total=False):
    # inputs
    raw_df: pd.DataFrame
    machine_id: str
    machine_type: str
    row_index: int | None
    use_llm: bool

    # working state
    status: str
    validation_errors: list
    validation_warnings: list
    df: pd.DataFrame
    predictions: pd.DataFrame
    anomalies: pd.DataFrame
    focus_index: int
    prediction: dict
    anomaly: dict
    explanation: dict
    risk: dict
    pending: list
    deviations: list
    docs: list
    docs_by_hint: dict
    retrieval_error: str | None
    similar: dict
    evidence_check: dict
    report: dict
    trace: list
    timings: dict
