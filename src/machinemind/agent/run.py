
"""Public entry point for one investigation."""
from __future__ import annotations

import pandas as pd

from machinemind.agent.graph import build_graph
from machinemind.tools import Resources

_graphs: dict = {}


def run_investigation(
    df: pd.DataFrame,
    res: Resources,
    *,
    machine_id: str = "unspecified",
    machine_type: str = "machining",
    row_index: int | None = None,
    use_llm: bool = False,
    llm=None
) -> dict:
    """Run one investigation and return its result."""

    key = (id(res), id(llm))

    if key not in _graphs:
        _graphs[key] = build_graph(res, llm)

    if use_llm and llm is None:
        from machinemind.agent.llm import OllamaClient

        llm = OllamaClient()
        key = (id(res), id(llm))
        _graphs[key] = build_graph(res, llm)

    final = _graphs[key].invoke({
        "raw_df": df,
        "machine_id": machine_id,
        "machine_type": machine_type,
        "row_index": row_index,
        "use_llm": use_llm,
        "trace": [],
        "timings": {}
    })

    return {
        "status": final.get("status", "error"),
        "errors": final.get("validation_errors", []),
        "warnings": final.get("validation_warnings", []),
        "report": final.get("report"),
        "trace": final.get("trace", []),
        "timings": final.get("timings", {})
    }
