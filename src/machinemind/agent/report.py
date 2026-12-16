
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from machinemind.agent.hints import FEATURE_TO_HINT, HINTS
from machinemind.ml.explain import FEATURE_LABELS
from machinemind.tools.core import analyze_sensor_trends

LEVEL_TEXT = {
    "none_triggered": "No investigation was triggered: the risk score is low and no anomaly was flagged for the examined reading.",
    "insufficient": "Insufficient evidence: an investigation was triggered, but the sensor evidence and documentation do not corroborate each other.",
    "limited": "Limited evidence: some, but not all, evidence sources agree.",
    "supported": "Several signals agree (model score or anomaly, unusual measurements, and relevant documentation). This still does not confirm a fault.",
}


class Evidence(BaseModel):
    id: str
    kind: str
    text: str
    hint: str | None = None


class Cause(BaseModel):
    hint: str
    title: str
    explanation: str
    evidence_ids: list[str]


class Step(BaseModel):
    text: str
    supported_by: list[str] = Field(default_factory=list)


class Source(BaseModel):
    ref: str
    citation: str
    similarity: float
    excerpt: str


class InvestigationReport(BaseModel):
    machine: dict
    summary: str
    prediction: dict
    anomaly: dict
    explanation: dict
    possible_causes: list[Cause]
    similar_observations: dict
    inspection_steps: list[Step]
    sources: list[Source]
    uncertainty: dict
    evidence: list[Evidence]
    generation: dict


def excerpt(text: str, section: str, limit: int = 300) -> str:
    body = text[len(section) + 1:] if section and text.startswith(section + "\n") else text
    body = " ".join(body.split())
    return body if len(body) <= limit else body[:limit].rsplit(" ", 1)[0] + "..."


def build_evidence(d: dict) -> list[Evidence]:
    ev: list[Evidence] = []
    b, p, m, a = d["batch"], d["prediction"], d["meta"], d["anomaly"]

    ev.append(Evidence(
        id="B1",
        kind="batch",
        text=(
            f"{d['n_readings']} reading(s) analysed; {b['n_above']} at or above the decision threshold; "
            f"{b['n_anomalies']} flagged as unusual; examined reading is row {d['focus_index'] + 1}."
        )
    ))

    ev.append(Evidence(
        id="R1",
        kind="risk",
        text=(
            f"Model risk score {p['risk_probability']:.3f} (category: {p['risk_category']}); "
            f"decision threshold {m['threshold']:.3f}."
        )
    ))

    ev.append(Evidence(
        id="A1",
        kind="anomaly",
        text=(
            f"Isolation Forest anomaly score {a['score']:.3f}; flag threshold {a['threshold']:.3f}; "
            f"flagged: {'yes' if a['flagged'] else 'no'}."
        )
    ))

    for i, dev in enumerate(d["deviations"], 1):
        label, unit = FEATURE_LABELS.get(dev["feature"], (dev["feature"], ""))
        side = "above" if dev["robust_z"] > 0 else "below"

        ev.append(Evidence(
            id=f"M{i}",
            kind="measurement",
            hint=FEATURE_TO_HINT.get(dev["feature"]),
            text=(
                f"{label.capitalize()} is {dev['value']:.1f} {unit}, "
                f"{abs(dev['robust_z']):.1f} robust deviations {side} "
                f"the reference median {dev['reference_median']:.1f} {unit} "
                f"(reference 1st to 99th percentile: "
                f"{dev['reference_p1']:.1f} to {dev['reference_p99']:.1f})."
            )
        ))

    for i, x in enumerate(d["explanation"].get("items", []), 1):
        ev.append(Evidence(
            id=f"X{i}",
            kind="explanation",
            hint=FEATURE_TO_HINT.get(x["feature"]),
            text=x["text"]
        ))

    for doc in d["docs"]:
        ev.append(Evidence(
            id=doc["ref"],
            kind="document",
            text=f"[{doc['title']}, section: {doc['section']}] {doc['excerpt']}"
        ))

    s = d["similar"]

    if s.get("available"):
        ev.append(Evidence(
            id="S1",
            kind="similar",
            text=(
                f"Among the {len(s['neighbours'])} most similar reference observations, "
                f"{s['n_failures']} had machine failure = 1 "
                f"(reference prevalence {s['reference_failure_rate'] * 100:.1f} percent)."
            )
        ))

    return ev


def _summary(d: dict, level: str) -> str:
    p = d["prediction"]

    return (
        f"{d['n_readings']} reading(s) were analysed; "
        f"{d['batch']['n_above']} at or above the decision threshold and "
        f"{d['batch']['n_anomalies']} flagged as unusual. "
        f"The examined reading (row {d['focus_index'] + 1}) has a risk score of "
        f"{p['risk_probability']:.3f} (category: {p['risk_category']}). "
        f"{LEVEL_TEXT[level]}"
    )


def _causes(d: dict, ev: list[Evidence]) -> list[Cause]:
    if not d["triggered"]:
        return []

    out = []

    for h in d["hints"]:
        doc_refs = d["docs_by_hint"].get(h, [])
        ids = [e.id for e in ev if e.hint == h or e.id in doc_refs]

        facts = [
            e.text for e in ev
            if e.hint == h and e.kind in {"measurement", "explanation"}
        ]

        text = " ".join(facts) if facts else (
            "This possible factor is suggested by the overall pattern behind the risk score "
            "rather than by a single extreme measurement."
        )

        text += (
            f" Related general documentation: {', '.join(doc_refs)}."
            if doc_refs else
            " No sufficiently relevant documentation was retrieved for this possible factor."
        )

        out.append(Cause(
            hint=h,
            title=HINTS[h]["title"],
            explanation=text,
            evidence_ids=ids
        ))

    return out


def _steps(d: dict) -> list[Step]:
    if not d["triggered"]:
        return []

    by_ref = {x["ref"]: x for x in d["docs"]}
    steps = []

    for h in d["hints"]:
        spec = HINTS[h]

        supp = [
            r for r in d["docs_by_hint"].get(h, [])
            if by_ref[r]["doc_id"] in spec["doc_ids"]
        ]

        steps.append(Step(
            text=spec["step"] if supp else
            "General suggestion (no supporting document retrieved): " + spec["step"],
            supported_by=supp
        ))

    return steps


def template_report(d: dict) -> InvestigationReport:
    p, m, a = d["prediction"], d["meta"], d["anomaly"]
    level = d["evidence_check"]["level"]

    ev = build_evidence(d)
    calibrated = m["calibration"] != "none"

    cat_text = {
        "high": "At or above the decision threshold: flagged for investigation.",
        "elevated": "Between half the threshold and the threshold: worth monitoring.",
        "low": "Below half the threshold: the model does not trigger an investigation."
    }

    if calibrated:
        score_text = (
            f"Estimated failure probability {p['risk_probability'] * 100:.1f} percent "
            f"(calibration method: {m['calibration']}; fitted on synthetic data)."
        )
    else:
        score_text = (
            "Uncalibrated risk score; this is a ranking score, NOT a probability. "
            "Calibration was not adopted because it did not demonstrably help."
        )

    synthetic = any(x.get("doc_type") == "synthetic" for x in d["docs"])
    trend = analyze_sensor_trends(None)

    return InvestigationReport(
        machine={
            "machine_id": d["machine_id"],
            "machine_type": d["machine_type"],
            "analysed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_readings": d["n_readings"],
            "examined_row": d["focus_index"] + 1,
            "note": "Only one reading (the highest-risk row unless chosen) is examined in detail."
        },

        summary=_summary(d, level),

        prediction={
            "risk_score": p["risk_probability"],
            "risk_category": p["risk_category"],
            "above_threshold": p["above_threshold"],
            "decision_threshold": m["threshold"],
            "calibrated": calibrated,
            "statement": f"{score_text} {cat_text[p['risk_category']]}",
            "batch_n_above_threshold": d["batch"]["n_above"],
            "limitations": [
                f"Threshold tuned on a small validation set (validation recall "
                f"{m['validation_recall']:.2f}, precision {m['validation_precision']:.2f}); "
                "these figures are uncertain.",
                "Trained on synthetic data; does not demonstrate real-world performance."
            ]
        },

        anomaly={
            "flagged": a["flagged"],
            "score": a["score"],
            "flag_threshold": a["threshold"],
            "batch_n_flagged": d["batch"]["n_anomalies"],
            "deviations": d["deviations"],
            "trend_note": trend["reason"]
        },

        explanation={
            "available": d["explanation"]["available"],
            "items": [x["text"] for x in d["explanation"].get("items", [])],
            "note": (
                "SHAP describes what influenced the model's score, not physical causation. "
                "It is computed on the uncalibrated model."
            )
        },

        possible_causes=_causes(d, ev),

        similar_observations={
            "available": d["similar"].get("available", False),
            "note": "Nearest rows in the reference dataset; NOT real maintenance history.",
            "summary": next(
                (e.text for e in ev if e.id == "S1"),
                "No sufficiently similar reference observations."
            ),
            "neighbours": d["similar"].get("neighbours", [])
        },

        inspection_steps=_steps(d),

        sources=[
            Source(
                ref=x["ref"],
                citation=x["citation_text"],
                similarity=x["similarity"],
                excerpt=x["excerpt"]
            )
            for x in d["docs"]
        ],

        uncertainty={
            "evidence_level": level,
            "evidence_level_text": LEVEL_TEXT[level],
            "signals": d["evidence_check"]["signals"],
            "warnings": d["evidence_check"]["warnings"],
            "missing_information": [
                "No machine history, maintenance records or operating context were provided.",
                "No vibration, acoustic or oil-analysis data.",
                "No trend analysis: " + trend["reason"]
            ],
            "statements": [
                "This report is a suggestion for qualified personnel. It does not predict that a "
                "machine will fail, does not verify any machine's physical condition, and does not "
                "authorise or instruct repairs.",
                "The model, anomaly detector and reference observations come from the synthetic AI4I "
                "2020 dataset (UCI, CC BY 4.0); results do not demonstrate real industrial performance.",
                "Retrieved documentation is general and not specific to this machine."
                + (" The reference corpus is synthetic." if synthetic else "")
            ]
        },

        evidence=ev,

        generation={
            "mode": "template",
            "llm_model": None,
            "fallback_reason": None,
            "attempts": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_seconds": 0.0
        }
    )


def generate_investigation_report(d: dict, llm=None) -> InvestigationReport:
    """Template first. If an LLM client is given, try to improve the narrative;
    any failure keeps the template text."""

    report = template_report(d)

    if llm is None:
        return report

    from machinemind.agent.narrative import (
        apply_narrative,
        build_pack,
        generate_narrative
    )

    gen = report.generation
    gen["llm_model"] = getattr(llm, "model", None)

    if not llm.is_available():
        gen["fallback_reason"] = "ollama_unavailable"
        return report

    pack = build_pack(
        report.evidence,
        d["hints"] if d["triggered"] else []
    )

    narrative, stats = generate_narrative(pack, report.evidence, llm)

    gen.update({
        k: stats[k]
        for k in (
            "attempts",
            "prompt_tokens",
            "completion_tokens",
            "llm_seconds"
        )
    })

    if narrative is None:
        gen["fallback_reason"] = stats["error"]
        return report

    apply_narrative(report, narrative)
    gen["mode"] = "llm"

    return report


def render_markdown(r: InvestigationReport) -> str:
    L = ["# Investigation report", ""]
    mi = r.machine

    L += [
        "## A. Machine information",
        f"- Machine ID (as provided): {mi['machine_id']}",
        f"- Machine type: {mi['machine_type']}",
        f"- Analysed (UTC): {mi['analysed_at_utc']}",
        f"- Readings analysed: {mi['n_readings']} "
        f"(examined in detail: row {mi['examined_row']})",
        "",
        "## Summary",
        r.summary,
        ""
    ]

    pr = r.prediction

    L += [
        "## B. Prediction",
        f"- Risk score: {pr['risk_score']:.3f}; "
        f"category: {pr['risk_category']}; "
        f"decision threshold: {pr['decision_threshold']:.3f}",
        f"- {pr['statement']}"
    ] + [
        f"- Limitation: {x}" for x in pr["limitations"]
    ] + [""]

    an = r.anomaly

    L += [
        "## C. Anomaly analysis",
        f"- Flagged unusual: {'yes' if an['flagged'] else 'no'} "
        f"(score {an['score']:.3f}, threshold {an['flag_threshold']:.3f}); "
        f"{an['batch_n_flagged']} reading(s) flagged in this upload",
        f"- Trends: {an['trend_note']}"
    ]

    L += [
        f"- Unusual measurement: {e.text}"
        for e in r.evidence
        if e.kind == "measurement"
    ]

    if not an["deviations"]:
        L.append("- No individual measurement deviates strongly from the reference data.")

    L += ["", "## D. Explanation"]

    L += [
        f"- {t}" for t in r.explanation["items"]
    ] or ["- Not available."]

    L += [
        f"- Note: {r.explanation['note']}",
        "",
        "## E. Possible causes (suggested, not confirmed)"
    ]

    for c in r.possible_causes:
        L.append(
            f"- **{c.title}**: {c.explanation} "
            f"(evidence: {', '.join(c.evidence_ids)})"
        )

    if not r.possible_causes:
        L.append("- None suggested.")

    L += [
        f"- Similar reference observations: "
        f"{r.similar_observations['summary']} "
        f"({r.similar_observations['note']})",
        "",
        "## F. Suggested inspection steps"
    ]

    for s in r.inspection_steps:
        L.append(
            f"- {s.text}"
            + (f" (supported by {', '.join(s.supported_by)})"
               if s.supported_by else "")
        )

    if not r.inspection_steps:
        L.append("- None suggested.")

    L += ["", "## G. Sources and uncertainty"]

    L += [
        f"- [{s.ref}] {s.citation}"
        for s in r.sources
    ] or ["- No relevant documentation retrieved."]

    u = r.uncertainty

    L += [
        f"- Evidence level: {u['evidence_level']}. "
        f"{u['evidence_level_text']}"
    ]

    L += [f"- Warning: {w}" for w in u["warnings"]]
    L += [f"- Missing information: {w}" for w in u["missing_information"]]
    L += [f"- {w}" for w in u["statements"]]

    g = r.generation

    L += [
        "",
        f"_Report mode: {g['mode']}"
        + (f" (model {g['llm_model']})" if g["mode"] == "llm" else "")
        + ". Numbers, citations and inspection steps are assembled by code._"
    ]

    return "\n".join(L)
