from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from alembic import command
from trade_news_analysis.config import get_settings
from trade_news_analysis.db import SCHEMA_REVISION, check_database_compatibility
from trade_news_analysis.models import Base

TABLES = ("company_research_profiles", "company_profile_revisions", "company_research_snapshots")


@pytest.mark.parametrize("precreated", [False, True])
def test_company_research_migration_preserves_legacy_and_refuses_to_erase_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreated: bool,
) -> None:
    url = f"sqlite:///{tmp_path / 'company-research-migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    engine = create_engine(url)
    config = Config("alembic.ini")
    try:
        command.upgrade(config, "c94d2a7e5f10")
        with engine.begin() as connection:
            for name in reversed(TABLES):
                connection.execute(text(f"DROP TABLE IF EXISTS {name}"))
            connection.execute(text(
                "INSERT INTO event_earnings_revisions "
                "(event_id,security_id,evidence_version,input_fingerprint,payload,recorded_at) "
                "VALUES (1,1,4,'input','{}','2026-10-22')"
            ))
        with pytest.raises(RuntimeError, match="company_"):
            check_database_compatibility(engine)
        if precreated:
            Base.metadata.create_all(engine, tables=[Base.metadata.tables[name] for name in TABLES])
        command.upgrade(config, "head")
        assert check_database_compatibility(engine) == "current"
        inspector = inspect(engine)
        for name in TABLES:
            table = Base.metadata.tables[name]
            columns = {column["name"]: column for column in inspector.get_columns(name)}
            assert set(columns) == set(table.columns.keys())
            for column in table.columns:
                if not column.primary_key:
                    assert columns[column.name]["nullable"] == column.nullable
            assert {index["name"] for index in inspector.get_indexes(name)} == {
                index.name for index in table.indexes
            }
        with engine.begin() as connection:
            assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
                SCHEMA_REVISION
            )
            assert connection.scalar(text("SELECT COUNT(*) FROM event_earnings_revisions")) == 1
            connection.execute(text(
                "INSERT INTO company_research_snapshots "
                "(security_id,profile_revision,rule_version,input_hash,payload,recorded_at) "
                "VALUES (1,0,'test','hash','{}','2026-11-05')"
            ))
        with pytest.raises(RuntimeError, match="审计记录"):
            command.downgrade(config, "c94d2a7e5f10")
        with engine.begin() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM company_research_snapshots")) == 1
            connection.execute(text("DELETE FROM company_research_snapshots"))
        command.downgrade(config, "c94d2a7e5f10")
        assert not set(TABLES) & set(inspect(engine).get_table_names())
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM event_earnings_revisions")) == 1
    finally:
        engine.dispose()
        get_settings.cache_clear()
