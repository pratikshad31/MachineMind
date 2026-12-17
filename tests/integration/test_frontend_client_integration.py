import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.settings import Settings
from mm_client import ApiClient, ApiError

KEY = "test-key-0123456789abcdef"


def csv_bytes(n=10, drop=None) -> bytes:
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"type": np.resize(["L", "M", "H"], n), "air_temp_k": rng.normal(300, 1, n).round(1),
                       "process_temp_k": rng.normal(310, 1, n).round(1),
                       "rot_speed_rpm": rng.integers(1300, 1700, n),
                       "torque_nm": rng.normal(40, 5, n).round(1).clip(1),
                       "tool_wear_min": rng.integers(0, 200, n)})
    return (df.drop(columns=[drop]) if drop else df).to_csv(index=False).encode()


@pytest.fixture
def api(tmp_path):
    s = Settings(database_url=f"sqlite:///{tmp_path / 't.db'}", api_key=KEY,
                 upload_dir=tmp_path / "u", auto_create_tables=True)
    with TestClient(create_app(s, load_resources=False)) as tc:
        yield ApiClient(base_url="http://testserver", api_key=KEY, http=tc)


def test_health_without_model(api):
    h = api.health()
    assert h["status"] == "degraded" and h["model_loaded"] is False and h["database"] is True


def test_upload_list_validate_roundtrip(api):
    up = api.upload(csv_bytes(), "d.csv", "LINE-1")
    assert up["n_rows"] == 10 and up["machine_id"] == "LINE-1"
    assert [u["id"] for u in api.list_uploads()] == [up["id"]]
    assert [m["machine_id"] for m in api.list_machines()] == ["LINE-1"]
    assert api.validate(csv_bytes(), "d.csv")["ok"] is True
    bad = api.validate(csv_bytes(drop="torque_nm"), "d.csv")
    assert bad["ok"] is False and "Missing required columns" in bad["errors"][0]


def test_rejected_upload_raises_with_error_list(api):
    with pytest.raises(ApiError) as e:
        api.upload(csv_bytes(drop="torque_nm"), "d.csv")
    assert e.value.status == 422 and e.value.errors


def test_wrong_key_and_missing_model_map_to_api_errors(api):
    wrong = ApiClient(base_url="http://testserver", api_key="x" * 20, http=api.http)
    with pytest.raises(ApiError) as e:
        wrong.list_machines()
    assert e.value.status == 401
    up = api.upload(csv_bytes(), "d.csv")
    for call in (lambda: api.predictions(up["id"]), lambda: api.search_documents("torque"),
                 lambda: api.create_investigation(up["id"], None, False)):
        with pytest.raises(ApiError) as e:
            call()
        assert e.value.status == 503
    assert api.list_investigations() == []