from __future__ import annotations

import multiprocessing
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic_settings import SettingsConfigDict
from sqlalchemy import create_engine, inspect, select

from trade_news_analysis.budget_models import LLMBudgetReservation
from trade_news_analysis.config import Settings
from trade_news_analysis.models import Base
from trade_news_analysis.services import llm_budget
from trade_news_analysis.services.llm_budget import (
    LLMBudget,
    LLMBudgetExceeded,
    LLMBudgetUnavailable,
    dollars_to_micros,
)


@pytest.fixture
def ledger(settings: Settings) -> Iterator[LLMBudget]:
    engine = create_engine(settings.database_url)
    Base.metadata.create_all(engine, tables=[Base.metadata.tables["llm_budget_reservations"]])
    try:
        yield LLMBudget(settings, engine)
    finally:
        engine.dispose()


def _clock(monkeypatch: pytest.MonkeyPatch, instant: str) -> None:
    value = datetime.fromisoformat(instant).replace(tzinfo=UTC)
    monkeypatch.setattr(llm_budget, "utc_now", lambda: value)


def _row(ledger: LLMBudget, identity: str) -> dict[str, Any]:
    with ledger.engine.connect() as connection:
        row = connection.execute(select(LLMBudgetReservation.__table__).where(
            LLMBudgetReservation.reservation_id == identity,
        )).mappings().one()
        return dict(row)


@pytest.mark.parametrize(("value", "expected"), [
    (0, 0), (Decimal("1"), 1_000_000), (0.1, 100_000),
    ("0.0000001", 1), ("0.1234561", 123_457), ("1e-10000000", 1),
])
def test_dollars_round_up_to_integer_micros(value: object, expected: int) -> None:
    assert dollars_to_micros(value) == expected


@pytest.mark.parametrize("value", [
    None, True, False, "", "bad", -1, "-0.01", "NaN", "sNaN", "Infinity",
    float("inf"), float("nan"), "1e10000000", [], {},
])
def test_invalid_prices_are_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        dollars_to_micros(value)


def test_reservations_limit_total_before_requests(ledger: LLMBudget) -> None:
    ledger.reserve(600_000, "test-model", "event")
    with pytest.raises(LLMBudgetExceeded):
        ledger.reserve(400_001, "test-model", "company")
    ledger.reserve(400_000, "test-model", "company")
    snapshot = ledger.snapshot()
    assert snapshot["reserved_micro_usd"] == 1_000_000
    assert snapshot["pending_requests"] == 2
    assert snapshot["remaining_micro_usd"] == 0
    assert snapshot["block_reason"] == "daily_limit"


def test_actual_cost_releases_only_unused_reserve_and_settlement_is_idempotent(
    ledger: LLMBudget,
) -> None:
    identity = ledger.reserve(700_000, "test-model", "event")
    ledger.settle(identity, 250_001, "generation-1", 100, 30)
    ledger.settle(identity, 250_001, "generation-1", 999, 999)
    row = _row(ledger, identity)
    assert row["actual_micro_usd"] == 250_001
    assert row["status"] == "settled"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (100, 30)
    assert ledger.snapshot()["remaining_micro_usd"] == 749_999
    assert ledger.snapshot()["reserved_micro_usd"] == 0
    ledger.mark_uncertain(identity)
    assert _row(ledger, identity)["status"] == "settled"


@pytest.mark.parametrize("change_receipt", [False, True])
def test_conflicting_settlement_preserves_original_bill_and_blocks(
    ledger: LLMBudget, settings: Settings, change_receipt: bool,
) -> None:
    identity = ledger.reserve(700_000, "test-model", "event")
    ledger.settle(identity, 250_000, "generation-1")
    with pytest.raises(LLMBudgetUnavailable, match="冲突"):
        ledger.settle(
            identity, 250_000 if change_receipt else 250_001,
            "generation-2" if change_receipt else "generation-1",
        )
    assert _row(ledger, identity)["actual_micro_usd"] == 250_000
    assert _row(ledger, identity)["provider_request_id"] == "generation-1"
    assert ledger.snapshot()["spent_micro_usd"] == 250_000
    restarted = LLMBudget(settings, ledger.engine)
    with pytest.raises(LLMBudgetUnavailable):
        restarted.reserve(1, "test-model", "company")


def test_pending_reserve_survives_restart_and_many_midnights(
    ledger: LLMBudget, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clock(monkeypatch, "2026-11-03T15:59:00")
    identity = ledger.reserve(700_000, "test-model", "event")
    ledger.engine.dispose()
    _clock(monkeypatch, "2026-11-10T16:01:00")
    restarted = LLMBudget(settings, ledger.engine)
    snapshot = restarted.snapshot()
    assert snapshot["budget_day"] == "2026-11-11"
    assert snapshot["reserved_micro_usd"] == 700_000
    assert snapshot["remaining_micro_usd"] == 300_000
    assert _row(restarted, identity)["request_day"] == "2026-11-03"
    with pytest.raises(LLMBudgetExceeded):
        restarted.reserve(300_001, "test-model", "event")


def test_midnight_settlement_charges_both_days_and_same_day_only_once(
    ledger: LLMBudget, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clock(monkeypatch, "2026-11-03T15:59:00")
    identity = ledger.reserve(800_000, "test-model", "event")
    _clock(monkeypatch, "2026-11-03T16:01:00")
    assert ledger.snapshot()["remaining_micro_usd"] == 200_000
    ledger.settle(identity, 600_000)
    assert ledger.snapshot()["budget_day"] == "2026-11-04"
    assert ledger.snapshot()["spent_micro_usd"] == 600_000
    assert ledger.snapshot()["remaining_micro_usd"] == 400_000
    second = ledger.reserve(100_000, "test-model", "event")
    ledger.settle(second, 50_000)
    assert ledger.snapshot()["spent_micro_usd"] == 650_000
    _clock(monkeypatch, "2026-11-03T15:59:30")
    assert ledger.snapshot()["spent_micro_usd"] == 600_000
    _clock(monkeypatch, "2026-11-04T16:01:00")
    assert ledger.snapshot()["spent_micro_usd"] == 0
    assert ledger.snapshot()["remaining_micro_usd"] == 1_000_000


def test_unknown_bill_blocks_globally_after_restart_until_confirmed(
    ledger: LLMBudget, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clock(monkeypatch, "2026-11-03T12:00:00")
    identity = ledger.reserve(100_000, "test-model", "event")
    ledger.mark_uncertain(identity, provider_request_id="generation-unknown")
    ledger.mark_uncertain(identity)
    _clock(monkeypatch, "2026-11-04T16:01:00")
    restarted = LLMBudget(settings, ledger.engine)
    snapshot = restarted.snapshot()
    assert snapshot["reserved_micro_usd"] == 100_000
    assert snapshot["block_reason"] == "uncertain"
    assert _row(restarted, identity)["provider_request_id"] == "generation-unknown"
    with pytest.raises(LLMBudgetUnavailable):
        restarted.reserve(0, "free-model", "company")
    restarted.settle(identity, 80_000)
    assert _row(restarted, identity)["provider_request_id"] == "generation-unknown"
    assert restarted.snapshot()["blocked"] is False
    assert restarted.snapshot()["spent_micro_usd"] == 80_000
    restarted.reserve(920_000, "test-model", "event")


def test_unknown_bill_cannot_be_settled_with_another_receipt(ledger: LLMBudget) -> None:
    identity = ledger.reserve(100_000, "test-model", "event")
    ledger.mark_uncertain(identity, "generation-original")
    with pytest.raises(LLMBudgetUnavailable):
        ledger.settle(identity, 80_000, "generation-other")
    assert _row(ledger, identity)["actual_micro_usd"] is None
    assert ledger.snapshot()["uncertain_requests"] == 1


def test_overrun_is_recorded_and_remains_blocked_on_later_days(
    ledger: LLMBudget, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clock(monkeypatch, "2026-11-03T15:59:00")
    identity = ledger.reserve(100_000, "test-model", "event")
    with pytest.raises(LLMBudgetUnavailable, match="超过预留"):
        ledger.settle(identity, 100_001, "generation-overrun")
    row = _row(ledger, identity)
    assert row["actual_micro_usd"] == 100_001
    assert row["status"] == "overrun"
    ledger.mark_uncertain(identity)
    ledger.settle(identity, 100_001, "generation-overrun")
    _clock(monkeypatch, "2026-11-04T16:01:00")
    restarted = LLMBudget(settings, ledger.engine)
    assert restarted.snapshot()["block_reason"] == "overrun"
    with pytest.raises(LLMBudgetUnavailable):
        restarted.reserve(1, "test-model", "event")


def test_invalid_actual_fee_retains_reserve_and_blocks(ledger: LLMBudget) -> None:
    identity = ledger.reserve(100_000, "test-model", "event")
    with pytest.raises(LLMBudgetUnavailable):
        ledger.settle(identity, -1)
    assert ledger.snapshot()["uncertain_requests"] == 1
    assert ledger.snapshot()["reserved_micro_usd"] == 100_000


def test_invalid_receipt_retains_reserve_and_blocks(ledger: LLMBudget) -> None:
    identity = ledger.reserve(100_000, "test-model", "event")
    invalid_receipt: Any = 123
    with pytest.raises(LLMBudgetUnavailable):
        ledger.settle(identity, 80_000, invalid_receipt)
    assert ledger.snapshot()["uncertain_requests"] == 1


@pytest.mark.parametrize("limit", [Decimal("2"), Decimal("-1"), Decimal("NaN")])
def test_service_limit_cannot_bypass_configuration_validation(
    ledger: LLMBudget, settings: Settings, limit: Decimal,
) -> None:
    unvalidated = settings.model_copy(update={"llm_daily_budget_usd": limit})
    with pytest.raises(LLMBudgetUnavailable):
        LLMBudget(unvalidated, ledger.engine)


def test_other_database_dialects_fail_closed(
    ledger: LLMBudget, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ledger.engine.dialect, "name", "postgresql")
    with pytest.raises(LLMBudgetUnavailable, match="SQLite"):
        LLMBudget(settings, ledger.engine)


def test_missing_table_never_creates_a_replacement_ledger(settings: Settings) -> None:
    engine = create_engine(settings.database_url)
    try:
        service = LLMBudget(settings, engine)
        with pytest.raises(LLMBudgetUnavailable):
            service.reserve(1, "test-model", "event")
        with pytest.raises(LLMBudgetUnavailable):
            service.snapshot()
        assert inspect(engine).get_table_names() == []
    finally:
        engine.dispose()


@pytest.mark.parametrize("url", [
    "sqlite://", "sqlite:///:memory:",
    "sqlite:///file::memory:?cache=shared&uri=true",
    "sqlite:///file:budget?mode=memory&cache=shared&uri=true",
])
def test_nonpersistent_sqlite_is_rejected(settings: Settings, url: str) -> None:
    engine = create_engine(url)
    try:
        with pytest.raises(LLMBudgetUnavailable, match="持久化"):
            LLMBudget(settings, engine)
    finally:
        engine.dispose()


def test_database_lock_failure_blocks_without_reservation(
    ledger: LLMBudget, settings: Settings,
) -> None:
    other = create_engine(settings.database_url, connect_args={"timeout": 0})
    try:
        with ledger.engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            with pytest.raises(LLMBudgetUnavailable):
                LLMBudget(settings, other).reserve(10, "test-model", "event")
            connection.rollback()
        assert ledger.snapshot()["pending_requests"] == 0
    finally:
        other.dispose()


class _ProcessSettings(Settings):
    model_config = SettingsConfigDict(env_file=None)


def _reserve_process(database_url: str, start: Any, results: Any) -> None:
    service = LLMBudget(_ProcessSettings(database_url=database_url))
    try:
        if not start.wait(timeout=10):
            results.put("start_timeout")
            return
        try:
            service.reserve(600_000, "test-model", "process-race")
        except LLMBudgetExceeded:
            results.put("exceeded")
        except Exception as exc:
            results.put(type(exc).__name__)
        else:
            results.put("reserved")
    finally:
        service.engine.dispose()


def test_two_independent_processes_cannot_both_spend_the_remaining_budget(
    ledger: LLMBudget, settings: Settings,
) -> None:
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    workers = [context.Process(
        target=_reserve_process, args=(settings.database_url, start, results),
    ) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        start.set()
        outcomes = sorted(results.get(timeout=20) for _ in workers)
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
        assert outcomes == ["exceeded", "reserved"]
        assert ledger.snapshot()["reserved_micro_usd"] == 600_000
        assert ledger.snapshot()["pending_requests"] == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        results.close()
