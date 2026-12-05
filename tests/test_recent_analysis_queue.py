from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from threading import Event as Gate
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Event, EventSecurityImpact, SecuritySignalSnapshot
from trade_news_analysis.services import analysis, analysis_window
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.coordinator import PipelineCoordinator
from trade_news_analysis.services.scoring import SCORING_VERSION

from .test_analysis import VALID_EVENT_PAYLOAD, add_pending_event, completion


def _pending_event(
    session_factory: SessionFactory, *, published_at: datetime | None = None,
) -> int:
    with session_factory() as session:
        return add_pending_event(session, published_at=published_at).id


def _discovery_completion() -> Mock:
    return Mock(return_value=json.dumps({**VALID_EVENT_PAYLOAD, "candidates": []}))


@pytest.mark.parametrize("preceding_completes_event", [False, True])
def test_pending_analysis_queues_once_and_rechecks_after_busy_work(
    settings: Settings, session_factory: SessionFactory, preceding_completes_event: bool,
) -> None:
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    event_id = _pending_event(session_factory)
    model = _discovery_completion()
    coordinator = PipelineCoordinator(
        session_factory, settings, analyzer=EventAnalyzer(settings, completion=model),
    )
    started, release = Gate(), Gate()

    def preceding_work() -> int:
        started.set()
        assert release.wait(10)
        if preceding_completes_event:
            with session_factory() as session:
                event = session.get(Event, event_id)
                assert event is not None
                event.status = "complete"
                event.analysis_stale = False
                session.commit()
        return 0

    try:
        with patch.object(coordinator, "_execute_evaluation", side_effect=preceding_work):
            preceding = coordinator.submit_evaluation()
            assert started.wait(5)
            queued = coordinator.submit_analysis_retry()
            assert queued is not None
            assert coordinator.submit_analysis_retry() is queued
            assert not queued.running() and not queued.done()
            assert coordinator.busy is True
            assert coordinator.analysis_activity([event_id]) == {}
            release.set()
            preceding.result(10)
            assert queued.result(10) == (0 if preceding_completes_event else 1)
        assert model.call_count == (0 if preceding_completes_event else 1)
        assert coordinator.analysis_activity([event_id]) == {}
        assert coordinator.busy is False
        with session_factory() as reader:
            persisted = reader.get(Event, event_id)
            assert persisted is not None and persisted.status == "complete"
    finally:
        release.set()
        coordinator.shutdown()


def test_queued_analysis_skips_news_that_expires_before_execution(
    settings: Settings, session_factory: SessionFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    clock = [datetime(2026, 10, 22, 12, tzinfo=UTC)]
    monkeypatch.setattr(analysis, "utc_now", lambda: clock[0])
    monkeypatch.setattr(analysis_window, "utc_now", lambda: clock[0])
    event_id = _pending_event(
        session_factory, published_at=clock[0] - timedelta(days=7) + timedelta(minutes=1),
    )
    model = _discovery_completion()
    coordinator = PipelineCoordinator(
        session_factory, settings, analyzer=EventAnalyzer(settings, completion=model),
    )
    started, release = Gate(), Gate()

    def preceding_work() -> int:
        started.set()
        assert release.wait(10)
        return 0

    try:
        with patch.object(coordinator, "_execute_evaluation", side_effect=preceding_work):
            preceding = coordinator.submit_evaluation()
            assert started.wait(5)
            queued = coordinator.submit_analysis_retry()
            assert queued is not None
            clock[0] += timedelta(minutes=2)
            release.set()
            preceding.result(10)
            assert queued.result(10) == 0
        model.assert_not_called()
        assert coordinator.analysis_activity([event_id]) == {}
        assert coordinator.busy is False
        with session_factory() as reader:
            persisted = reader.get(Event, event_id)
            assert persisted is not None and persisted.status == "pending"
            assert persisted.analysis_attempts == 0
    finally:
        release.set()
        coordinator.shutdown()


@pytest.mark.parametrize("entry", ["automatic", "manual", "pipeline"])
@pytest.mark.parametrize("fails", [False, True])
def test_actual_analysis_activity_is_cleared_after_success_or_exception(
    settings: Settings, session_factory: SessionFactory, entry: str, fails: bool,
) -> None:
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    event_id = _pending_event(session_factory)
    analyzer = EventAnalyzer(settings, completion=_discovery_completion())
    coordinator = PipelineCoordinator(session_factory, settings, analyzer=analyzer)
    started, release = Gate(), Gate()
    analyze_event = analyzer.analyze_event

    def gated_analysis(session: Session, event: Event, *, retry: bool = False) -> Event:
        started.set()
        assert release.wait(10)
        if fails:
            raise RuntimeError("isolated persistence failure")
        return analyze_event(session, event, retry=retry)

    try:
        with patch.object(analyzer, "analyze_event", side_effect=gated_analysis), patch.object(
            coordinator.ingestion, "execute_run", return_value=None,
        ), patch.object(coordinator.evaluator, "evaluate", return_value=0):
            if entry == "automatic":
                future = coordinator.submit_analysis_retry()
            elif entry == "manual":
                future = coordinator.submit_analysis(event_id)
            else:
                coordinator.submit_pipeline("test")
                future = coordinator._pipeline_future
            assert future is not None
            assert started.wait(5)
            assert coordinator.analysis_activity([event_id]) == {
                event_id: {
                    "status": "running", "kind": "manual" if entry == "manual" else "automatic",
                },
            }
            assert coordinator.busy is True
            release.set()
            if fails:
                with pytest.raises(RuntimeError, match="isolated persistence failure"):
                    future.result(10)
            else:
                future.result(10)
        assert coordinator.analysis_activity([event_id]) == {}
        assert coordinator.busy is False
        if not fails:
            with session_factory() as reader:
                persisted = reader.get(Event, event_id)
                assert persisted is not None and persisted.status == "complete"
    finally:
        release.set()
        coordinator.shutdown()


def test_analysis_commits_impacts_and_signals_when_research_refresh_is_disabled(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    event_id = _pending_event(session_factory)
    coordinator = PipelineCoordinator(
        session_factory, settings, analyzer=EventAnalyzer(settings, completion=completion),
    )
    try:
        with patch(
            "trade_news_analysis.services.research_cycle.capture_research_state",
        ) as capture:
            future = coordinator.submit_analysis_retry()
            assert future is not None and future.result(10) == 1
            capture.assert_not_called()
        with session_factory() as reader:
            persisted = reader.get(Event, event_id)
            assert persisted is not None and persisted.status == "complete"
            impacts = list(reader.scalars(select(EventSecurityImpact).where(
                EventSecurityImpact.event_id == event_id,
                EventSecurityImpact.is_current.is_(True),
            )))
            assert len(impacts) == 1
            assert impacts[0].status == "complete"
            snapshots = list(reader.scalars(select(SecuritySignalSnapshot).where(
                SecuritySignalSnapshot.security_id == impacts[0].security_id,
            )))
            assert {snapshot.horizon for snapshot in snapshots} == {1, 5, 20}
            assert all(
                snapshot.components["scoring_rule_version"] == SCORING_VERSION
                for snapshot in snapshots
            )
            assert any(event_id in snapshot.evidence_event_ids for snapshot in snapshots)
    finally:
        coordinator.shutdown()


@pytest.mark.parametrize(("reason", "counts"), [
    ("auto_analyze_disabled", (1, 0, 0, 0, 0, 0)),
    ("llm_not_configured", (1, 1, 0, 0, 0, 1)),
    ("budget_exhausted", (1, 1, 0, 0, 0, 0)),
    ("completed", (1, 1, 2, 1, 1, 0)),
    ("no_eligible_events", (0, 0, 0, 0, 0, 0)),
])
def test_pipeline_funnel_identifies_first_blocker(
    settings: Settings, session_factory: SessionFactory, reason: str, counts: tuple[int, ...],
) -> None:
    from fastapi.testclient import TestClient

    from trade_news_analysis.main import create_app
    from trade_news_analysis.services.llm_budget import LLMBudgetExceeded

    settings = settings.model_copy(update={"auto_analyze": reason != "auto_analyze_disabled",
                                           "research_refresh_enabled": False})
    if reason != "no_eligible_events":
        _pending_event(session_factory)
    model = None if reason == "llm_not_configured" else completion
    if reason == "budget_exhausted":
        model = Mock(side_effect=LLMBudgetExceeded("预算不足"))
    coordinator = PipelineCoordinator(session_factory, settings, analyzer=EventAnalyzer(
        settings, completion=model), source_factory=lambda *_: [])
    with TestClient(create_app(settings, session_factory, coordinator)) as client, patch.object(
        coordinator.evaluator, "evaluate", return_value=0,
    ):
        run_id = coordinator.submit_pipeline("test")
        coordinator.wait_for_pipeline()
        summary = client.get(f"/api/v1/runs/{run_id}").json()["summary"]
        keys = ("window_eligible", "claimed", "llm_called", "candidates_matched",
                "impacts_created", "failed")
        assert tuple(summary[key] for key in keys) == counts
        assert summary["stop_reason"] == reason
        assert bool(summary["oldest_pending_at"]) == bool(counts[0])
        health = client.get("/api/v1/health").json()
        assert health["analysis"]["funnel"]["stop_reason"] == reason
        assert health["analysis"]["first_blocker"] == (None if reason == "completed" else reason)
        assert health["analysis"]["recent_effective_impacts"] == counts[4]
        page = client.get("/status").text
        assert "实际模型请求" in page
        assert ("当前有效个股分析为 0" in page) == (counts[4] == 0)
