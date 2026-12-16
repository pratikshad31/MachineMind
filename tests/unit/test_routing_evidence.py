
from machinemind.agent.hints import derive_hints
from machinemind.agent.routing import (
    is_triggered,
    next_step,
    plan_steps
)
from machinemind.tools.core import validate_evidence


def test_routing_skips_everything_when_nothing_notable():
    assert not is_triggered(False, "low", False)

    assert plan_steps(False) == []
    assert next_step([]) == "validate_evidence"

    assert is_triggered(False, "low", True)
    assert is_triggered(True, "high", False)

    assert plan_steps(True)[0] == "investigate_measurements"


def test_derive_hints_orders_by_deviation_then_shap_and_caps():
    devs = [
        {"feature": "torque_nm", "robust_z": 4.0},
        {"feature": "tool_wear_min", "robust_z": -3.5}
    ]

    shap = [
        {"feature": "process_temp_k", "direction": "higher"},
        {"feature": "rot_speed_rpm", "direction": "lower"},
        {"feature": "power_w", "direction": "higher"}
    ]

    assert derive_hints(devs, shap) == [
        "overload",
        "tool_wear_load",
        "heat_dissipation"
    ]

    assert derive_hints(
        [],
        [{"feature": "type_L", "direction": "higher"}]
    ) == []


def kw(**o):
    base = dict(
        triggered=True,
        above_threshold=True,
        anomaly_flagged=False,
        deviations=[{"x": 1}],
        explanation={"available": True},
        docs=[{"ref": "D1"}],
        hints=["overload"],
        docs_by_hint={"overload": ["D1"]},
        similar={"available": True, "n_failures": 2}
    )

    return {**base, **o}


def test_evidence_levels():
    assert validate_evidence(**kw())["level"] == "supported"

    assert validate_evidence(
        **kw(deviations=[], docs=[], docs_by_hint={})
    )["level"] == "limited"

    assert validate_evidence(
        **kw(
            deviations=[],
            above_threshold=False,
            docs=[],
            docs_by_hint={},
            similar={"available": False}
        )
    )["level"] == "insufficient"

    assert validate_evidence(
        **kw(triggered=False)
    )["level"] == "none_triggered"


def test_warnings_for_missing_docs_and_retrieval_error():
    w = validate_evidence(
        **kw(docs=[], docs_by_hint={"overload": []})
    )["warnings"]

    assert any(
        "No sufficiently relevant documentation" in x
        for x in w
    )

    w = validate_evidence(
        **kw(retrieval_error="boom")
    )["warnings"]

    assert any(
        "Document retrieval unavailable" in x
        for x in w
    )
