import httpx
import pytest

from mm_client import ApiClient, ApiError

KEY = "k" * 20


def make(handler):
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api.test")
    return ApiClient(base_url="http://api.test", api_key=KEY, http=http)


def test_sends_api_key_and_drops_none_params():
    seen = {}

    def h(req):
        seen.update(key=req.headers.get("x-api-key"), params=dict(req.url.params))
        return httpx.Response(200, json=[])
    make(h).list_investigations(machine_id=None, status="failed", limit=5)
    assert seen["key"] == KEY and seen["params"] == {"status": "failed", "limit": "5"}


def test_401_has_actionable_message():
    with pytest.raises(ApiError) as e:
        make(lambda r: httpx.Response(401, json={"detail": "x"})).list_machines()
    assert e.value.status == 401 and "API_KEY" in e.value.message


def test_dict_and_list_error_details_are_parsed():
    with pytest.raises(ApiError) as e:
        make(lambda r: httpx.Response(422, json={"detail": {"message": "The file was rejected.",
                                                             "errors": ["bad column"]}})).upload(b"x", "a.csv")
    assert e.value.message == "The file was rejected." and e.value.errors == ["bad column"]
    with pytest.raises(ApiError) as e:
        make(lambda r: httpx.Response(422, json={"detail": [{"loc": ["body", "k"], "msg": "too small"}]})
             ).search_documents("ab")
    assert e.value.errors == ["body.k: too small"]


def test_connection_failure_becomes_status_zero_and_health_never_raises():
    def boom(req):
        raise httpx.ConnectError("down")
    c = make(boom)
    with pytest.raises(ApiError) as e:
        c.list_machines()
    assert e.value.status == 0 and "Cannot reach" in e.value.message
    assert c.health()["status"] == "unreachable"