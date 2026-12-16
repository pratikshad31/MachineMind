
def test_health_is_public(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200


def test_machines_requires_api_key(api_client):
    response = api_client.get("/machines")

    assert response.status_code == 401


def test_machines_rejects_invalid_api_key(api_client):
    response = api_client.get(
        "/machines",
        headers={"X-API-Key": "wrong-api-key-123456"},
    )

    assert response.status_code == 401


def test_create_and_list_machine(api_client, auth_headers):
    payload = {
        "machine_id": "TEST-CNC-001",
        "machine_type": "machining",
        "description": "Test machine",
    }

    created = api_client.post(
        "/machines",
        json=payload,
        headers=auth_headers,
    )

    assert created.status_code == 201
    assert created.json()["machine_id"] == "TEST-CNC-001"

    listed = api_client.get(
        "/machines",
        headers=auth_headers,
    )

    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["machine_id"] == "TEST-CNC-001"


def test_get_missing_machine_returns_404(api_client, auth_headers):
    response = api_client.get(
        "/machines/UNKNOWN-001",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_duplicate_machine_returns_409(api_client, auth_headers):
    payload = {
        "machine_id": "TEST-CNC-002",
        "machine_type": "machining",
    }

    first = api_client.post(
        "/machines",
        json=payload,
        headers=auth_headers,
    )

    second = api_client.post(
        "/machines",
        json=payload,
        headers=auth_headers,
    )

    assert first.status_code == 201
    assert second.status_code == 409
