
import json

import pandas as pd
import pytest

from machinemind.agent.llm import OllamaClient
from machinemind.agent.run import run_investigation
from machinemind.ml.split import load_split
from machinemind.tools import Resources, detect_anomalies, predict_machine_failure


@pytest.fixture(scope="module")
def res():
    try:
        return Resources()
    except FileNotFoundError as exc:
        pytest.skip(f"artefacts missing: {exc}")


def pick(res, high: bool) -> pd.DataFrame:
    val = load_split("val")
    p, a = predict_machine_failure(val, res), detect_anomalies(val, res)
    idx = p.index[p.above_threshold] if high else p.index[(p.risk_category == "low") & ~a.is_anomaly]
    if len(idx) == 0:
        pytest.skip("no suitable validation row")
    return val.loc[[idx[0]]].reset_index(drop=True)


def test_low_risk_row_skips_investigation_tools(res):
    out = run_investigation(pick(res, high=False), res)
    assert out["status"] == "ok"
    assert not {"retrieve_docs", "retrieve_similar", "investigate_measurements"} & set(out["trace"])
    assert out["report"]["uncertainty"]["evidence_level"] == "none_triggered"
    assert out["report"]["inspection_steps"] == []


def test_high_risk_row_runs_investigation_path(res):
    out = run_investigation(pick(res, high=True), res)
    assert out["trace"][-3:] == ["retrieve_similar", "validate_evidence", "generate_report"] or \
        {"retrieve_docs", "retrieve_similar"} <= set(out["trace"])
    assert out["report"]["generation"]["mode"] == "template"
    json.dumps(out["report"], default=str)


def test_bad_csv_returns_invalid_input_without_report(res):
    out = run_investigation(pd.DataFrame({"foo": [1]}), res)
    assert out["status"] == "invalid_input" and out["report"] is None and out["errors"]


def test_bad_machine_id_rejected(res):
    out = run_investigation(pick(res, high=True), res, machine_id="x; DROP TABLE")
    assert out["status"] == "invalid_input"


def test_ollama_down_falls_back_to_template(res):
    dead = OllamaClient(base_url="http://127.0.0.1:9", timeout=1)
    out = run_investigation(pick(res, high=True), res, use_llm=True, llm=dead)
    g = out["report"]["generation"]
    assert g["mode"] == "template" and g["fallback_reason"] == "ollama_unavailable"


def test_retrieval_failure_is_reported_not_raised(res, monkeypatch):
    class Boom:
        def retrieve(self, *a, **k):
            raise RuntimeError("index missing")

    monkeypatch.setattr(res, "_retriever", Boom())
    out = run_investigation(pick(res, high=True), res)
    warns = out["report"]["uncertainty"]["warnings"]
    assert any("Document retrieval unavailable" in w for w in warns)
    assert out["report"]["sources"] == []
