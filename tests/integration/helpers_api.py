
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
