
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import services
from api.app import create_app
from api.settings import Settings
from db.models import Investigation
from helpers_api import canned_report
from machinemind.ml.features import INPUT_COLUMNS
from machinemind.ml.split import load_split

KEY = "test-key-0123456789abcdef"


def df0() -> pd.DataFrame:
    return pd.DataFrame({
        "type": ["L", "M", "H"],
        "air_temp_k": [300.1, 300.2, 300.3],
        "process_temp_k": [310.1, 310.2, 310.3],
        "rot_speed_rpm": [1500, 1600, 1700],
        "torque_nm": [40.0, 41.0, 42.0],
        "tool_wear_min": [10, 20, 30]
    })


def files(data: bytes, name="d.csv"):
    return {"file": (name, data, "text/csv")}


@pytest.fixture
def make_client(tmp_path):
    made = []

    def _make(resources=None, load_resources=False, db_url=None, **overrides):
        s = Settings(
            database_url=db_url or f"sqlite:///{tmp_path / 't.db'}",
            api_key=KEY,
            upload_dir=tmp_path / "uploads",
            auto_create_tables=db_url is None,
            **overrides
        )
        c = TestClient(
            create_app(s, resources=resources, load_resources=load_resources),
            raise_server_exceptions=False
        )
        c.__enter__()
        c.headers.update({"X-API-Key": KEY})
        made.append(c)
        return c

    yield _make

    for c in made:
        c.__exit__(None, None, None)


def wait_done(c, inv_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        inv = c.get(f"/investigations/{inv_id}").json()
        if inv["status"] in {"succeeded", "failed"}:
            return inv
        time.sleep(0.2)
    raise AssertionError("investigation did not finish")


# ---------- awkward CSV inputs ----------

CASES = [
    ("header only", df0().iloc[0:0].to_csv(index=False).encode(), 422, "no data rows"),
    ("all values missing", df0().assign(torque_nm=float("nan")).to_csv(index=False).encode(), 422, "torque_nm"),
    ("negative torque", df0().assign(torque_nm=-5.0).to_csv(index=False).encode(), 422, "plausible range"),
    ("celsius temperatures", df0().assign(air_temp_k=27.0).to_csv(index=False).encode(), 422, "air_temp_k"),
    ("semicolon delimiter", df0().to_csv(index=False, sep=";").encode(), 422, "Missing required columns"),
    ("windows-1252 byte", b"type,air_temp_k\nL,\xe9\n", 422, "UTF-8"),
    ("text in numeric column", df0().assign(torque_nm=["a", "b", "c"]).to_csv(index=False).encode(), 422, "torque_nm"),
    ("lowercase type accepted", df0().assign(type=["l", "m", "h"]).to_csv(index=False).encode(), 201, None),
    ("CRLF and BOM accepted", ("\ufeff" + df0().to_csv(index=False, lineterminator="\r\n")).encode(), 201, None),
]


@pytest.mark.parametrize("name,data,status,needle", CASES, ids=[c[0] for c in CASES])
def test_awkward_csv_inputs(make_client, tmp_path, name, data, status, needle):
    c = make_client()
    r = c.post("/uploads", files=files(data))
    assert r.status_code == status, r.text

    if needle:
        assert needle in str(r.json())
        assert list((tmp_path / "uploads").glob("*.csv")) == []


# ---------- degraded environments ----------

def test_missing_model_artefacts_leave_api_up_but_degraded(
    make_client, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "machinemind.ml.predict.MODEL_PATH",
        tmp_path / "missing.joblib"
    )
    c = make_client(load_resources=True)
    h = c.get("/health", headers={"X-API-Key": ""}).json()

    assert h["status"] == "degraded"
    assert h["model_loaded"] is False

    up = c.post(
        "/uploads",
        files=files(df0().to_csv(index=False).encode())
    ).json()

    assert c.get(
        f"/uploads/{up['id']}/predictions"
    ).status_code == 503


def test_database_down_gives_503_not_a_crash(make_client, tmp_path):
    c = make_client(
        db_url=f"sqlite:///{tmp_path / 'no_such_dir' / 'x.db'}"
    )

    assert c.get("/health", headers={"X-API-Key": ""}).json()["database"] is False

    r = c.get("/machines")
    assert r.status_code == 503
    assert "Traceback" not in r.text


# ---------- serialisation of heavy jobs ----------

def test_investigation_jobs_never_run_concurrently(make_client, monkeypatch):
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    def slow(df, res, **kw):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])

        time.sleep(0.15)

        with lock:
            state["now"] -= 1

        return {
            "status": "ok",
            "errors": [],
            "warnings": [],
            "report": canned_report(),
            "trace": ["x"],
            "timings": {"x": 0.1}
        }

    monkeypatch.setattr("api.services.run_investigation", slow)

    c = make_client(resources=object())
    up = c.post(
        "/uploads",
        files=files(df0().to_csv(index=False).encode())
    ).json()

    with c.app.state.session_factory() as db:
        ids = []
        for _ in range(4):
            inv = Investigation(upload_id=up["id"], status="queued")
            db.add(inv)
            db.flush()
            ids.append(inv.id)
        db.commit()

    threads = [
        threading.Thread(
            target=services.execute_investigation,
            args=(c.app.state, i)
        )
        for i in ids
    ]

    [t.start() for t in threads]
    [t.join(30) for t in threads]

    assert state["max"] == 1
    assert [
        c.get(f"/investigations/{i}").json()["status"] for i in ids
    ] == ["succeeded"] * 4


# ---------- with real artefacts ----------

@pytest.fixture(scope="module")
def real_res():
    from machinemind.tools import Resources

    try:
        return Resources()
    except FileNotFoundError as exc:
        pytest.skip(f"artefacts missing: {exc}")


@pytest.fixture(scope="module")
def high_risk_csv(real_res) -> bytes:
    from machinemind.tools import predict_machine_failure

    val = load_split("val")
    p = predict_machine_failure(val, real_res)
    idx = p.index[p.above_threshold]

    if len(idx) == 0:
        pytest.skip("no validation row above the threshold")

    return val.loc[[idx[0]], INPUT_COLUMNS].to_csv(index=False).encode()


def test_ollama_down_through_the_api_gives_template_report(
    make_client, real_res, high_risk_csv
):
    c = make_client(
        resources=real_res,
        ollama_url="http://127.0.0.1:9",
        llm_timeout_s=1.0
    )

    up = c.post("/uploads", files=files(high_risk_csv)).json()
    inv = wait_done(
        c,
        c.post(
            "/investigations",
            json={"upload_id": up["id"], "use_llm": True}
        ).json()["id"]
    )

    assert inv["status"] == "succeeded"

    gen = c.get(f"/reports/{inv['report_id']}").json()["report"]["generation"]

    assert gen["mode"] == "template"
    assert gen["fallback_reason"] == "ollama_unavailable"


def test_retrieval_down_through_the_api_is_reported_not_fatal(
    make_client, real_res, high_risk_csv, monkeypatch
):
    def boom(*a, **k):
        raise RuntimeError("index missing")

    monkeypatch.setattr(real_res, "_retriever", None)
    monkeypatch.setattr("machinemind.rag.retriever.retrieve", boom)

    c = make_client(resources=real_res)
    up = c.post("/uploads", files=files(high_risk_csv)).json()

    inv = wait_done(
        c,
        c.post(
            "/investigations",
            json={"upload_id": up["id"]}
        ).json()["id"]
    )

    rep = c.get(f"/reports/{inv['report_id']}").json()["report"]

    assert inv["status"] == "succeeded"
    assert rep["sources"] == []
    assert any(
        "Document retrieval unavailable" in w
        for w in rep["uncertainty"]["warnings"]
    )
    assert c.get(
        "/documents/search", params={"q": "torque"}
    ).status_code == 503


def test_results_csv_uses_one_based_row_numbers(make_client, real_res):
    c = make_client(resources=real_res)

    up = c.post(
        "/uploads",
        files=files(df0().to_csv(index=False).encode())
    ).json()

    lines = c.get(
        f"/uploads/{up['id']}/results.csv"
    ).text.splitlines()

    assert lines[0].split(",")[0] == "row_number"
    assert lines[1].split(",")[0] == "1"
