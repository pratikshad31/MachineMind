
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.app import create_app
from api.settings import Settings
from db.models import Base

TEST_API_KEY = "test-api-key-1234567890"


@pytest.fixture
def api_client(tmp_path):
    db_path = tmp_path / "test.db"
    database_url = f"sqlite:///{db_path.as_posix()}"

    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    session_factory = sessionmaker(
        bind=engine,
        expire_on_commit=False,
        autoflush=False,
    )

    settings = Settings(
        database_url=database_url,
        api_key=TEST_API_KEY,
        upload_dir=tmp_path / "uploads",
        auto_create_tables=False,
    )

    app = create_app(
        settings=settings,
        resources=None,
        load_resources=False,
    )

    app.state.engine.dispose()
    app.state.engine = engine
    app.state.session_factory = session_factory

    with TestClient(app) as client:
        yield client

    engine.dispose()


@pytest.fixture
def auth_headers():
    return {"X-API-Key": TEST_API_KEY}


def canned_report():
    return {
    "machine": {
    "machine_id": "TEST-001",
    "machine_type": "L",
    "analysed_at_utc": "2026-12-17T00:00:00Z",
    "n_readings": 3,
    "examined_row": 1,
    },
        "summary": "A test report with limited evidence.",
    "prediction": {
    "risk_score": 0.75,
    "risk_category": "high",
    "decision_threshold": 0.5,
    "statement": "The predicted risk is high.",
    "limitations": ["This is a test prediction."],
    "failure_predicted": True,
	},
    "anomaly": {
    "score": 0.8,
    "flag_threshold": 0.5,
    "flagged": True,
    "batch_n_flagged": 1,
    "trend_note": "No significant trend established.",
    "deviations": [],
     },
    "explanation": {
    "available": False,
    "items": [],
    "note": "No feature-level explanation is available in this test.",
    },
        "possible_causes": [
            {
                "hint": "tool_wear",
                "title": "Possible tool wear",
                "explanation": (
                    "The test report contains a possible tool wear signal."
                ),
                "evidence_ids": ["R1"],
            }
        ],
                "similar_observations": {
            "available": False,
            "neighbours": [],
            "n_failures": 0,
            "reference_failure_rate": 0.0,
            "summary": "No similar reference observations are available.",
            "note": "Similarity retrieval is unavailable in this test.",
        },
        "inspection_steps": [
            {
                "text": "General suggestion: review the sensor readings.",
                "supported_by": [],
            }
        ],
        "sources": [],
        "uncertainty": {
            "evidence_level": "limited",
            "evidence_level_text": "The available evidence is limited.",
            "warnings": [],
            "missing_information": [],
            "statements": [
                "This does not authorise repairs.",
                "The data is synthetic and does not establish a real fault.",
            ],
        },
        "evidence": [
            {
                "id": "R1",
                "kind": "risk",
                "text": "Test risk evidence.",
                "hint": None,
            }
        ],
        "generation": {
            "mode": "template",
            "llm_model": None,
            "attempts": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        },
    }
