from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from alembic import command
from trade_news_analysis.config import get_settings
from trade_news_analysis.models import Base


@pytest.mark.parametrize("precreated", [False, True])
def test_order_scenario_migration_preserves_existing_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreated: bool,
) -> None:
    url = f"sqlite:///{tmp_path / 'earnings-migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    engine = create_engine(url)
    config = Config("alembic.ini")
    try:
        command.upgrade(config, "a8d31f62c904")
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE IF EXISTS event_earnings_revisions"))
            connection.execute(text(
                "INSERT INTO event_proof_revisions (event_id,evidence_version,fact_fingerprint,"
                "input_fingerprint,payload,recorded_at) "
                "VALUES (1,4,'fact','input','{}','2026-10-22')"
            ))
        if precreated:
            Base.metadata.create_all(
                engine, tables=[Base.metadata.tables["event_earnings_revisions"]],
            )
        command.upgrade(config, "head")
        inspector = inspect(engine)
        columns = {column["name"] for column in inspector.get_columns("event_earnings_revisions")}
        assert columns == set(Base.metadata.tables["event_earnings_revisions"].columns.keys())
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM event_proof_revisions")) == 1
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO event_earnings_revisions "
                "(event_id,security_id,evidence_version,input_fingerprint,payload,recorded_at) "
                "VALUES (1,1,4,'input','{}','2026-10-22')"
            ))
        with pytest.raises(RuntimeError, match="审计记录"):
            command.downgrade(config, "a8d31f62c904")
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM event_earnings_revisions"))
        command.downgrade(config, "a8d31f62c904")
        assert "event_earnings_revisions" not in inspect(engine).get_table_names()
    finally:
        engine.dispose()
        get_settings.cache_clear()
