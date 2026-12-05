from __future__ import annotations

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from pytest import MonkeyPatch
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from alembic import command
from trade_news_analysis.config import Settings, get_settings
from trade_news_analysis.db import SCHEMA_REVISION, build_engine, initialize_database
from trade_news_analysis.models import PEAnalysisProfile, Security, Watchlist


def test_pe_basis_migration_preserves_existing_assumptions_and_has_one_head(
    tmp_path: Path, monkeypatch: MonkeyPatch,
) -> None:
    url = f"sqlite:///{tmp_path / 'pe-basis.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    config = Config("alembic.ini")
    engine = build_engine(url)
    try:
        assert ScriptDirectory.from_config(config).get_heads() == [SCHEMA_REVISION]
        command.upgrade(config, "d63b7e2c910a")
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO pe_analysis_profiles (security_id, price_override, assumptions, "
                "source_name, source_status, updated_at) VALUES "
                "(1, 88, :assumptions, 'fixture', 'ready', '2026-01-01')"
            ), {"assumptions": '[{"year_offset":1,"pe_low":12}]'})
        command.upgrade(config, "head")
        with Session(engine) as session:
            profile = session.scalars(select(PEAnalysisProfile)).one()
            assert profile.price_override == 88
            assert profile.assumptions == [{"year_offset": 1, "pe_low": 12}]
            assert profile.source_basis is profile.override_basis is None
    finally:
        engine.dispose()
        get_settings.cache_clear()


def test_settings_revision_upgrade_keeps_preexisting_profile_and_list_values(
    tmp_path: Path, monkeypatch: MonkeyPatch,
) -> None:
    url = f"sqlite:///{tmp_path / 'settings-upgrade.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    config, engine = Config("alembic.ini"), build_engine(url)
    try:
        command.upgrade(config, "ec4710b5a692")
        with engine.begin() as connection:
            tables = ("pe_analysis_profiles", "portfolio_risk_profiles", "security_risk_profiles")
            for table in tables:
                if "revision" in {col["name"] for col in inspect(connection).get_columns(table)}:
                    connection.execute(text(f"ALTER TABLE {table} DROP COLUMN revision"))
            connection.execute(text(
                "INSERT INTO portfolio_risk_profiles (id, total_value, updated_at) "
                "VALUES (1, 125, '2026-01-01')"
            ))
            connection.execute(text(
                "INSERT INTO security_risk_profiles (security_id, stop_price, updated_at) "
                "VALUES (7, 32, '2026-01-01')"
            ))
            connection.execute(text(
                "INSERT INTO watchlist (security_id, position, active, holding_status, created_at) "
                "VALUES (7, 3, 1, 'long', '2026-01-01')"
            ))
        command.upgrade(config, "head")
        with engine.connect() as conn:
            portfolio = conn.execute(text(
                "SELECT total_value, revision FROM portfolio_risk_profiles"
            ))
            single = conn.execute(text("SELECT stop_price, revision FROM security_risk_profiles"))
            watchlist = conn.execute(text("SELECT position, holding_status FROM watchlist"))
            assert portfolio.one() == (125, 0)
            assert single.one() == (32, 0)
            assert watchlist.one() == (3, "long")
            assert inspect(conn).has_table("watchlist_revision")
            assert conn.scalar(text("SELECT version_num FROM alembic_version")) == SCHEMA_REVISION
    finally:
        engine.dispose()
        get_settings.cache_clear()


def test_upgrade_handles_tables_created_before_migrations(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    database_path = tmp_path / "migration.db"
    database_url = f"sqlite:///{database_path}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    config = Config("alembic.ini")

    try:
        command.upgrade(config, "c18f4d7a3b20")
        engine = build_engine(database_url)
        initialize_database(
            engine,
            Settings(database_url=database_url, scheduler_enabled=False),
        )
        engine.dispose()

        get_settings.cache_clear()
        command.upgrade(config, "head")

        engine = build_engine(database_url)
        inspector = inspect(engine)
        article_columns = {column["name"] for column in inspector.get_columns("articles")}
        assert {
            "content_kind",
            "evidence_role",
            "author_handle",
            "analysis_eligible",
        } <= article_columns
        event_columns = {column["name"] for column in inspector.get_columns("events")}
        assert {
            "demand_status",
            "evidence_grade",
            "evidence_score",
            "missing_proof",
        } <= event_columns
        watchlist_columns = {
            column["name"] for column in inspector.get_columns("watchlist")
        }
        assert {"position", "holding_status"} <= watchlist_columns
        profile_columns = {
            column["name"] for column in inspector.get_columns("pe_analysis_profiles")
        }
        assert "manual_price_updated_at" in profile_columns
        with engine.connect() as connection:
            assert connection.scalar(text("select version_num from alembic_version")) == (
                SCHEMA_REVISION
            )
        engine.dispose()
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("columns_already_exist", [False, True])
def test_holding_status_migration_preserves_watchlist(
    tmp_path: Path, monkeypatch: MonkeyPatch, columns_already_exist: bool
) -> None:
    database_url = f"sqlite:///{tmp_path / 'holdings.db'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    config = Config("alembic.ini")
    engine = build_engine(database_url)

    try:
        command.upgrade(config, "c18f4d7a3b20")
        initialize_database(
            engine,
            Settings(
                database_url=database_url,
                scheduler_enabled=False,
                seed_watchlist="AAPL,MSFT",
            ),
        )
        command.upgrade(config, "4a1c9d8e7f20")
        with Session(engine) as session:
            securities = list(
                session.scalars(
                    select(Security)
                    .where(Security.symbol.in_(["AAPL", "MSFT"]))
                    .order_by(Security.symbol)
                )
            )
            session.add_all(
                [
                    Watchlist(
                        security_id=securities[0].id,
                        position=9,
                        active=True,
                        holding_status="long",
                    ),
                    Watchlist(
                        security_id=securities[1].id,
                        position=2,
                        active=False,
                        holding_status="flat",
                    ),
                    PEAnalysisProfile(security_id=securities[0].id, price_override=150),
                ]
            )
            session.commit()

        if not columns_already_exist:
            # Historical revisions import current models; remove the new columns
            # to reproduce a database created before this model change.
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE watchlist DROP COLUMN holding_status"))
                connection.execute(
                    text("ALTER TABLE pe_analysis_profiles DROP COLUMN manual_price_updated_at")
                )

        command.upgrade(config, "head")

        with Session(engine) as session:
            entries = list(session.scalars(select(Watchlist).order_by(Watchlist.position)))
            assert [entry.position for entry in entries] == [2, 9]
            assert [entry.active for entry in entries] == [False, True]
            assert [entry.holding_status for entry in entries] == (
                ["flat", "long"] if columns_already_exist else ["unknown", "unknown"]
            )
            profile = session.scalar(select(PEAnalysisProfile))
            assert profile is not None
            assert profile.price_override == 150
            assert profile.manual_price_updated_at is None
        assert next(
            column
            for column in inspect(engine).get_columns("pe_analysis_profiles")
            if column["name"] == "manual_price_updated_at"
        )["nullable"] is True
    finally:
        engine.dispose()
        get_settings.cache_clear()
