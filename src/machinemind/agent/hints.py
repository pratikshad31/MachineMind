
"""Investigation hints: which mechanism a measurement points to, a retrieval query for it,
and a cautious inspection step. Steps are only shown as 'supported' if a matching document
(doc_ids) was actually retrieved for that hint."""
from __future__ import annotations

MAX_HINTS = 3

FEATURE_TO_HINT = {
    "tool_wear_min": "tool_wear_load",
    "wear_x_torque": "tool_wear_load",
    "torque_nm": "overload",
    "temp_diff_k": "heat_dissipation",
    "process_temp_k": "heat_dissipation",
    "air_temp_k": "heat_dissipation",
    "rot_speed_rpm": "speed_deviation",
    "power_w": "power_anomaly",
}

HINTS = {
    "tool_wear_load": {
        "title": "Tool wear combined with load",
        "query": "tool wear increasing torque and cutting force; overstrain with a worn tool",
        "doc_ids": ["SYN-01", "SYN-04"],
        "step": "Have qualified personnel compare the tool's accumulated wear with the site's "
                "tool-life limit and review the programmed cutting parameters, once the machine "
                "has been made safe according to site procedure.",
    },
    "overload": {
        "title": "Mechanical overload (high torque)",
        "query": "high torque overstrain overload contributing factors",
        "doc_ids": ["SYN-04"],
        "step": "Ask qualified staff to review cutting parameters, material batch and workholding. "
                "Do not raise load limits to keep running.",
    },
    "heat_dissipation": {
        "title": "Reduced heat dissipation",
        "query": "temperature difference heat dissipation cooling low rotational speed coolant",
        "doc_ids": ["SYN-02", "SYN-10"],
        "step": "Have qualified personnel check coolant level and flow, filters, fan operation and "
                "ventilation paths per site procedure, and compare with recent normal operation.",
    },
    "speed_deviation": {
        "title": "Rotational speed deviation",
        "query": "rotational speed below setpoint under load drive motor belt",
        "doc_ids": ["SYN-07"],
        "step": "Compare actual rotational speed with the programmed setpoint and review drive alarms.",
    },
    "power_anomaly": {
        "title": "Unusual mechanical power",
        "query": "unusually low or high mechanical power torque speed underload",
        "doc_ids": ["SYN-03"],
        "step": "Compare the power with what is typical for this operation and have qualified staff "
                "check tool engagement and drive transmission.",
    },
    "general_review": {
        "title": "Unusual reading without a specific mechanism",
        "query": "interpreting anomaly flags and sensor data quality checks",
        "doc_ids": ["SYN-08", "SYN-14"],
        "step": "Confirm units, plausible ranges and sensor calibration, then compare with other "
                "measurements taken at the same time.",
    },
}


def derive_hints(
    deviations: list[dict],
    shap_items: list[dict],
    max_hints: int = MAX_HINTS,
) -> list[str]:
    """Order: measurement deviations (largest first), then features pushing risk UP in SHAP."""
    ordered = [
        FEATURE_TO_HINT.get(d["feature"])
        for d in sorted(deviations, key=lambda d: -abs(d["robust_z"]))
    ]

    ordered += [
        FEATURE_TO_HINT.get(x["feature"])
        for x in shap_items
        if x["direction"] == "higher"
    ]

    out: list[str] = []
    for h in ordered:
        if h and h not in out:
            out.append(h)

    return out[:max_hints]
