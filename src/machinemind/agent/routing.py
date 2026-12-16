
"""Routing decisions are computed from numbers, never from LLM output."""

PLAN = [
    "investigate_measurements",
    "retrieve_docs",
    "retrieve_similar",
]


def is_triggered(
    above_threshold: bool,
    risk_category: str,
    anomaly_flagged: bool,
) -> bool:
    return bool(
        above_threshold
        or risk_category in {"elevated", "high"}
        or anomaly_flagged
    )


def plan_steps(triggered: bool) -> list[str]:
    """Nothing notable -> skip all investigation tools (saves time, avoids noise)."""
    return list(PLAN) if triggered else []


def next_step(pending: list[str]) -> str:
    return pending[0] if pending else "validate_evidence"
