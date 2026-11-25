from __future__ import annotations

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import DateTime, create_engine, inspect, text

from alembic import command
from trade_news_analysis.config import get_settings

from .test_reliability_migration import (
    _assert_old_values_unchanged,
    _seed_business_rows,
    _stored_rows,
)

REVISION = "6f2c0b8d94e1"
PREVIOUS = "e83f20a7b691"


def test_deadline_migration_preserves_existing_dates_and_rejects_lossy_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = f"sqlite:///{tmp_path / 'deadline-migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    config = Config("alembic.ini")
    engine = create_engine(url)
    try:
        command.upgrade(config, PREVIOUS)
        # Older migration helpers can create current ORM columns on an empty DB.
        with engine.begin() as connection:
            operations = Operations(MigrationContext.configure(connection))
            for table in ("research_action_tasks", "x_research_claims"):
                extra = {"review_deadline_status", "review_deadline_note"}
                extra.add("review_anchor_at" if table == "research_action_tasks"
                          else "review_due_manual")
                columns = {column["name"] for column in inspect(connection).get_columns(table)}
                with operations.batch_alter_table(table) as batch:
                    for column in sorted(extra & columns):
                        batch.drop_column(column)
                    batch.alter_column("review_due_at", existing_type=DateTime(), nullable=False)
        _seed_business_rows(engine, with_new_columns=True)
        before = _stored_rows(engine)
        command.upgrade(config, REVISION)
        _assert_old_values_unchanged(engine, before)
        with engine.begin() as connection:
            for table in ("research_action_tasks", "x_research_claims"):
                reflected = {column["name"]: column
                             for column in inspect(connection).get_columns(table)}
                assert reflected["review_due_at"]["nullable"]
                assert connection.scalar(text(f"SELECT review_due_manual FROM {table}")) == 1
                connection.execute(text(
                    f"UPDATE {table} SET review_due_at=NULL, "
                    "review_deadline_status='calendar_unavailable'"
                ))
        with pytest.raises(RuntimeError, match="未知复核期限"):
            command.downgrade(config, PREVIOUS)
        with engine.begin() as connection:
            for table in ("research_action_tasks", "x_research_claims"):
                connection.execute(text(
                    f"UPDATE {table} SET review_due_at='2026-12-01 12:00:00'"
                ))
        command.downgrade(config, PREVIOUS)
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT note FROM x_research_claims")) == "已核实反证"
            assert connection.scalar(text("SELECT note FROM research_action_tasks")) == (
                "保留人工复核期限和备注"
            )
    finally:
        engine.dispose()
        get_settings.cache_clear()
