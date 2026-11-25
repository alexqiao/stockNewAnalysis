from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from alembic import command
from trade_news_analysis.config import get_settings
from trade_news_analysis.db import SCHEMA_REVISION, check_database_compatibility
from trade_news_analysis.models import Base


@pytest.mark.parametrize("precreated", [False, True])
def test_budget_migration_preserves_history_and_refuses_to_erase_bills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreated: bool,
) -> None:
    url = f"sqlite:///{tmp_path / 'budget-migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    engine = create_engine(url)
    config = Config("alembic.ini")
    table = Base.metadata.tables["llm_budget_reservations"]
    try:
        command.upgrade(config, "b71c84e9d602")
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE IF EXISTS llm_budget_reservations"))
            connection.execute(text(
                "INSERT INTO event_earnings_revisions "
                "(event_id,security_id,evidence_version,input_fingerprint,payload,recorded_at) "
                "VALUES (1,1,4,'input','{}','2026-10-22')"
            ))
        with pytest.raises(RuntimeError, match="llm_budget_reservations"):
            check_database_compatibility(engine)
        if precreated:
            Base.metadata.create_all(engine, tables=[table])
        command.upgrade(config, "head")
        check_database_compatibility(engine)
        inspector = inspect(engine)
        columns = {column["name"]: column for column in inspector.get_columns(table.name)}
        assert set(columns) == set(table.columns.keys())
        for column in table.columns:
            if not column.primary_key:
                assert columns[column.name]["nullable"] == column.nullable
        assert {index["name"] for index in inspector.get_indexes(table.name)} == {
            index.name for index in table.indexes
        }
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM event_earnings_revisions")) == 1
            assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
                SCHEMA_REVISION
            )
        with engine.begin() as connection:
            connection.execute(table.insert().values(
                reservation_id="test-reservation", model="test-model", purpose="event",
                status="reserved", request_day="2026-11-03", reserved_micro_usd=100_000,
            ))
        with pytest.raises(RuntimeError, match="审计"):
            command.downgrade(config, "b71c84e9d602")
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM llm_budget_reservations")) == 1
        with engine.begin() as connection:
            connection.execute(table.delete())
        command.downgrade(config, "b71c84e9d602")
        assert table.name not in inspect(engine).get_table_names()
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM event_earnings_revisions")) == 1
    finally:
        engine.dispose()
        get_settings.cache_clear()
