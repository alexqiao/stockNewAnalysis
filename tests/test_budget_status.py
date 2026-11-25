from decimal import Decimal
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.models import Event
from trade_news_analysis.services.analysis_window import NewsWindow
from trade_news_analysis.services.coordinator import PipelineCoordinator
from trade_news_analysis.services.llm_budget import (
    LLMBudget,
    LLMBudgetExceeded,
    LLMBudgetUnavailable,
)


@pytest.mark.parametrize("amount", ["-0.01", "1.000001", "2", "NaN", "Infinity"])
def test_daily_budget_cannot_exceed_one_dollar(amount: str) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_daily_budget_usd=Decimal(amount))


def test_health_and_status_show_persisted_budget_while_paused(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    paused = settings.model_copy(update={"llm_enabled": False, "auto_analyze": False})
    budget = LLMBudget(paused)
    settled = budget.reserve(200_000, "test/model", "test")
    budget.settle(settled, 125_000)
    budget.reserve(300_000, "test/model", "test")
    with patch("trade_news_analysis.services.llm_gateway.OpenAI") as client_class:
        with TestClient(create_app(paused, session_factory)) as client:
            response = client.get("/api/v1/health")
            assert response.status_code == 200
            health = response.json()
            assert health["llm_enabled"] is False
            assert health["llm_configured"] is False
            assert health["llm_budget"]["timezone"] == "Asia/Shanghai"
            assert health["llm_budget"]["limit_micro_usd"] == 1_000_000
            assert health["llm_budget"]["spent_micro_usd"] == 125_000
            assert health["llm_budget"]["reserved_micro_usd"] == 300_000
            assert health["llm_budget"]["remaining_micro_usd"] == 575_000
            page = client.get("/status")
            assert page.status_code == 200
            assert "已暂停" in page.text
            assert "每日模型预算" in page.text
            assert "$0.125000" in page.text and "$0.300000" in page.text
            assert "$0.575000" in page.text and "00:00" in page.text
    client_class.assert_not_called()


def test_health_displays_unknown_fee_without_resetting_it(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    budget = LLMBudget(settings)
    identity = budget.reserve(80_000, "test/model", "test")
    budget.mark_uncertain(identity)
    with TestClient(create_app(settings, session_factory)) as client:
        assert client.get("/api/v1/health").json()["llm_budget"]["blocked"] is True
        assert "核清账单前暂停模型分析" in client.get("/status").text
    assert budget.snapshot()["reserved_micro_usd"] == 80_000


def test_health_keeps_news_service_visible_when_ledger_is_unavailable(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    with TestClient(create_app(settings, session_factory)) as client:
        with patch.object(LLMBudget, "snapshot", side_effect=LLMBudgetUnavailable("账本不可用")):
            health = client.get("/api/v1/health").json()
            assert health["service_status"] == "ok"
            assert health["llm_budget"]["blocked"] is True
            assert "账本不可用" in client.get("/status").text


def test_manual_budget_pause_is_visible_without_claiming_queued_work(settings: Settings) -> None:
    from trade_news_analysis.api import _analysis_refresh_status

    event = Event(status="complete", error="预算暂停：今日预算不足")
    window: NewsWindow = {
        "eligible": True, "reason": "recent", "published_at": "2026-11-03T00:00:00+00:00",
        "window_start": "2026-10-27T00:00:00+00:00", "window_end": "2026-11-03T00:00:00+00:00",
    }
    state = _analysis_refresh_status(event, settings, window=window)
    assert state["label"] == "预算暂停，保留已有结果"
    assert state["budget_reason"] == event.error
    assert state["reason"] == "recent"
    assert state["activity"] is None and state["automatic"] is False


def test_verified_batch_stops_on_budget_and_clears_unstarted_activity(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    coordinator = PipelineCoordinator(session_factory, settings)
    operation = Mock(side_effect=LLMBudgetExceeded("今日预算不足"))
    try:
        with patch.object(coordinator, "_execute_analysis", operation):
            future = coordinator.submit_verified_analyses([1, 2, 3])
            with pytest.raises(LLMBudgetExceeded):
                future.result(timeout=5)
        operation.assert_called_once_with(1)
        assert coordinator.analysis_activity([1, 2, 3]) == {}
        assert not coordinator.busy
    finally:
        coordinator.shutdown()
