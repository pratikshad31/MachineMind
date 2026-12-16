import os

import pytest
from sqlalchemy import create_engine, inspect, text


@pytest.fixture
def postgres_engine():
    url = os.getenv("TEST_DATABASE_URL")

    if not url:
        pytest.skip("TEST_DATABASE_URL is not configured.")

    engine = create_engine(url, pool_pre_ping=True)

    try:
        yield engine
    finally:
        engine.dispose()


def test_postgres_connection_and_schema(postgres_engine):
    with postgres_engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar_one() == 1

    tables = set(inspect(postgres_engine).get_table_names())

    expected_tables = {
        "machines",
        "uploads",
        "prediction_results",
        "investigations",
        "reports",
        "documents",
        "alembic_version",
    }

    assert expected_tables.issubset(tables)