
import re

from machinemind.agent.llm import LLMError
from machinemind.agent.narrative import (
    Narrative, build_pack, check_narrative, generate_narrative
)
from machinemind.agent.report import (
    Evidence, generate_investigation_report, render_markdown
)

EV = [
    Evidence(id="R1", kind="risk", text="Model risk score 0.812 (category: high); decision threshold 0.400."),
    Evidence(id="M1", kind="measurement", hint="overload", text="Torque is 62.3 Nm, 4.1 robust deviations above the reference median 40.0 Nm."),
    Evidence(id="D1", kind="document", text="[Overstrain and Overload, section: Overstrain] High torque is a direct indicator.")
]


def note(expl="This possible factor relates to the listed torque evidence.", ids=("M1",), hint="overload",
         summary="The reading shows an elevated risk score, listed in the evidence below."):
    return Narrative(summary=summary, cause_notes=[{"hint": hint, "explanation": expl, "evidence_ids": list(ids)}])


def test_valid_narrative_passes():
    assert check_narrative(note(), EV, ["overload"]) == []


def test_numbers_not_in_evidence_are_rejected_but_ids_are_ignored():
    assert check_narrative(note(expl="Torque of 99.9 Nm is seen here (M1)."), EV, ["overload"])
    assert check_narrative(note(expl="Torque of 62.3 Nm is seen here (M1) and (D1)."), EV, ["overload"]) == []


def test_forbidden_wording_unknown_ids_and_hints_are_rejected():
    assert check_narrative(note(expl="The machine will definitely fail soon."), EV, ["overload"])
    assert check_narrative(note(expl="You should replace the tool right away."), EV, ["overload"])
    assert check_narrative(note(ids=("Z9",)), EV, ["overload"])
    assert check_narrative(note(hint="cooling"), EV, ["overload"])


class Fake:
    def __init__(self, replies):
        self.replies, self.calls, self.model = list(replies), 0, "fake"

    def is_available(self):
        return True

    def chat_json(self, messages):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, {"prompt_tokens": 10, "completion_tokens": 5, "seconds": 0.1}


GOOD = note().model_dump_json()


def test_retry_once_then_success_and_token_accounting():
    llm = Fake(["not json", GOOD])
    n, stats = generate_narrative(build_pack(EV, ["overload"]), EV, llm)
    assert n is not None and stats["attempts"] == 2 and stats["prompt_tokens"] == 20


def test_two_invalid_outputs_give_none():
    n, stats = generate_narrative(build_pack(EV, ["overload"]), EV, Fake(["{}", "{}"]))
    assert n is None and stats["attempts"] == 2 and "validation_failed" in stats["error"]


def test_llm_error_is_not_retried():
    llm = Fake([LLMError("timeout")])
    n, stats = generate_narrative(build_pack(EV, ["overload"]), EV, llm)
    assert n is None and llm.calls == 1 and "llm_error" in stats["error"]


def data(triggered=True, docs=True):
    d = {
        "machine_id": "M-1", "machine_type": "machining", "n_readings": 10, "focus_index": 2,
        "batch": {"n_above": 1, "n_anomalies": 0, "max_score": 0.8},
        "prediction": {"risk_probability": 0.812, "above_threshold": triggered,
                       "risk_category": "high" if triggered else "low"},
        "meta": {"threshold": 0.4, "calibration": "none", "model": "rf",
                 "validation_recall": 0.9, "validation_precision": 0.5},
        "anomaly": {"score": 0.5, "flagged": False, "threshold": 0.6},
        "deviations": [{"feature": "torque_nm", "value": 62.3, "robust_z": 4.1, "reference_median": 40.0,
                        "reference_p1": 20.0, "reference_p99": 60.0}] if triggered else [],
        "explanation": {"available": True, "items": [{"feature": "torque_nm", "value": 62.3, "shap": .2,
                        "direction": "higher", "text": "Torque of 62.3 Nm contributed to a higher risk estimate."}]},
        "hints": ["overload"] if triggered else [],
        "triggered": triggered,
        "docs": [{
            "ref": "D1", "chunk_id": "c", "doc_id": "SYN-04", "title": "Overstrain and Overload",
            "section": "Overstrain", "page": 0, "doc_type": "synthetic", "similarity": 0.6,
            "citation_text": "Overstrain and Overload [synthetic] (doc SYN-04), page not available.",
            "excerpt": "High torque is a direct indicator."
        }] if docs else [],
        "docs_by_hint": {"overload": ["D1"] if docs else []},
        "similar": {"available": False},
        "evidence_check": {"level": "supported" if triggered else "none_triggered",
                           "signals": {}, "warnings": []}
    }
    return d


def test_template_report_triggered_has_cited_step_and_safety_statements():
    r = generate_investigation_report(data())
    assert r.generation["mode"] == "template"
    assert r.inspection_steps[0].supported_by == ["D1"]
    md = render_markdown(r)
    assert "synthetic" in md.lower() and "does not authorise" in md
    assert "uncalibrated" in md.lower() and "NOT a probability" in md
    assert not re.search(
    r"(?<!does not predict that a machine )\bwill (definitely )?fail\b",
    md,
    re.I
)


def test_template_report_without_docs_labels_step_as_general_and_cites_nothing():
    r = generate_investigation_report(data(docs=False))
    assert r.inspection_steps[0].supported_by == []
    assert r.inspection_steps[0].text.startswith("General suggestion")
    assert r.sources == []


def test_not_triggered_report_has_no_steps_or_causes():
    r = generate_investigation_report(data(triggered=False, docs=False))
    assert r.inspection_steps == [] and r.possible_causes == []


def test_llm_narrative_replaces_text_but_not_citations_and_fallback_keeps_template():
    ok = generate_investigation_report(data(), llm=Fake([GOOD]))
    assert ok.generation["mode"] == "llm" and ok.summary.startswith("The reading shows")
    assert ok.sources[0].citation.startswith("Overstrain and Overload")
    bad = generate_investigation_report(data(), llm=Fake(["{}", "{}"]))
    assert bad.generation["mode"] == "template" and "validation_failed" in bad.generation["fallback_reason"]
