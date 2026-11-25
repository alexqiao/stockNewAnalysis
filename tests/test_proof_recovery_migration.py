from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, insert, inspect, text

from alembic import command
from trade_news_analysis.config import get_settings
from trade_news_analysis.models import Base, Event

REVISION = "a8d31f62c904"
PREVIOUS = "6f2c0b8d94e1"
TABLES = ("event_proof_revisions", "analysis_recovery_batches", "analysis_recovery_items")


@pytest.mark.parametrize("precreated", [False, True])
def test_proof_recovery_migration_preserves_events_and_matches_orm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreated: bool,
) -> None:
    url = f"sqlite:///{tmp_path / 'p1.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    engine = create_engine(url)
    config = Config("alembic.ini")
    try:
        command.upgrade(config, PREVIOUS)
        with engine.begin() as connection:
            # Old create_all-based migrations may already create current tables.
            for name in reversed(TABLES):
                connection.execute(text(f"DROP TABLE IF EXISTS {name}"))
            connection.execute(insert(Event).values(
                id=1, event_key="preserved", title="历史失败事件", status="error",
                evidence_version=4, analysis_attempts=3, analysis_stale=True,
            ))
        if precreated:
            Base.metadata.create_all(engine, tables=[Base.metadata.tables[name] for name in TABLES])
        command.upgrade(config, REVISION)
        inspector = inspect(engine)
        for name in TABLES:
            columns = {column["name"]: column for column in inspector.get_columns(name)}
            assert set(columns) == set(Base.metadata.tables[name].columns.keys())
            for column in Base.metadata.tables[name].columns:
                assert columns[column.name]["nullable"] == column.nullable
        with engine.connect() as connection:
            assert connection.execute(text(
                "SELECT title,evidence_version,analysis_attempts,status FROM events WHERE id=1"
            )).one() == ("历史失败事件", 4, 3, "error")
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO event_proof_revisions (event_id,evidence_version,fact_fingerprint,"
                "input_fingerprint,payload,recorded_at) "
                "VALUES (1,4,'fact','input','{}','2026-10-22')"
            ))
        with pytest.raises(RuntimeError, match="审计记录"):
            command.downgrade(config, PREVIOUS)
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM event_proof_revisions"))
        command.downgrade(config, PREVIOUS)
        assert not set(TABLES) & set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
        get_settings.cache_clear()
