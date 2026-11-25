from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Event, EventSecurityImpact, Security, XPost
from trade_news_analysis.recovery_models import AnalysisRecoveryBatch, AnalysisRecoveryItem
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.analysis_recovery import (
    create_analysis_recovery,
    run_analysis_recovery,
)
from trade_news_analysis.services.llm_budget import LLMBudgetExceeded, LLMBudgetUnavailable

from .test_analysis import VALID_IMPACT_PAYLOAD, add_pending_event, completion
from .test_analysis_consistency import payload
from .test_analysis_recovery import failed_event
from .test_x_posts import SCREENING, FakeFetcher, browser_post, x_service


def stage(prompt: str) -> str:
    if "canonical_title" in prompt:
        return "discovery"
    return "AAPL" if " / AAPL" in prompt else "MSFT"


@pytest.mark.parametrize("failure_at", ["discovery", "discovery_repair", "impact", "impact_repair"])
@pytest.mark.parametrize("error_type", [LLMBudgetExceeded, LLMBudgetUnavailable])
def test_budget_failure_is_not_an_analysis_failure_or_retry(
    session: Session, settings: Settings, failure_at: str,
    error_type: type[LLMBudgetExceeded] | type[LLMBudgetUnavailable],
) -> None:
    event = add_pending_event(session)
    calls: list[str] = []

    def blocked(_system: str, prompt: str) -> str:
        calls.append(prompt)
        if "原输出" in prompt:
            raise error_type("每日预算不足，已暂停")
        if "canonical_title" in prompt:
            if failure_at == "discovery":
                raise error_type("每日预算不足，已暂停")
            if failure_at == "discovery_repair":
                return "invalid json"
            return json.dumps(payload(["AAPL"]))
        if failure_at == "impact_repair":
            return "invalid json"
        raise error_type("每日预算不足，已暂停")

    with pytest.raises(error_type, match="预算不足"):
        EventAnalyzer(settings, completion=blocked).analyze_event(session, event)

    session.refresh(event)
    assert event.status == "pending"
    assert event.analysis_attempts == 0
    assert event.analysis_next_retry_at is None
    assert (event.error or "").startswith("预算暂停：")
    assert not session.scalars(select(EventSecurityImpact)).all()
    assert len(calls) == {
        "discovery": 1, "discovery_repair": 2, "impact": 2, "impact_repair": 3,
    }[failure_at]


def test_budget_pause_preserves_old_results_and_resumes_only_unfinished_company(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    EventAnalyzer(settings, completion=completion).analyze_event(session, event)
    previous = session.scalar(select(EventSecurityImpact).where(
        EventSecurityImpact.is_current.is_(True),
    ))
    assert previous is not None
    previous_id, previous_title = previous.id, event.title
    previous_raw = json.loads(event.raw_response or "{}")
    calls: list[str] = []
    paused = True

    def complete(_system: str, prompt: str) -> str:
        current = stage(prompt)
        calls.append(current)
        if current == "discovery":
            return json.dumps({**payload(["AAPL", "MSFT"]), "canonical_title": "新的跟踪事实"})
        if current == "MSFT" and paused:
            raise LLMBudgetExceeded("每日预算不足，已暂停")
        return json.dumps(VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    with pytest.raises(LLMBudgetExceeded):
        analyzer.analyze_event(session, event)

    assert event.status == "complete" and event.analysis_attempts == 1
    assert (event.error or "").startswith("预算暂停：")
    assert event.title == previous_title
    current = session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.is_current.is_(True),
    )).all()
    assert [impact.id for impact in current] == [previous_id]
    saved = json.loads(event.raw_response or "{}")
    assert {
        key: value for key, value in saved.items() if key != "_budget_checkpoint"
    } == previous_raw
    assert len(saved["_budget_checkpoint"]["impacts"]) == 1
    assert calls == ["discovery", "AAPL", "MSFT"]

    paused = False
    analyzer.analyze_event(session, event)

    assert calls == ["discovery", "AAPL", "MSFT", "MSFT"]
    assert event.status == "complete" and event.title == "新的跟踪事实"
    assert event.error is None
    assert "_budget_checkpoint" not in json.loads(event.raw_response or "{}")
    current = session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.is_current.is_(True),
    )).all()
    assert {impact.security.symbol for impact in current} == {"AAPL", "MSFT"}
    session.refresh(previous)
    assert not previous.is_current


@pytest.mark.parametrize("changed", ["evidence", "company", "model"])
def test_budget_checkpoint_is_not_reused_with_changed_inputs(
    session: Session, settings: Settings, changed: str,
) -> None:
    event = add_pending_event(session)
    calls: list[str] = []
    paused = True

    def complete(_system: str, prompt: str) -> str:
        current = stage(prompt)
        calls.append(current)
        if current == "discovery":
            return json.dumps(payload(["AAPL", "MSFT"]))
        if current == "MSFT" and paused:
            raise LLMBudgetExceeded("预算不足")
        return json.dumps(VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    with pytest.raises(LLMBudgetExceeded):
        analyzer.analyze_event(session, event)
    if changed == "evidence":
        event.evidence_version += 1
    elif changed == "company":
        security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
        assert security is not None
        security.business_summary = "公司已完成新的业务重组"
    else:
        analyzer.settings = settings.model_copy(update={"llm_model": "different-model"})
    session.commit()
    paused = False
    calls.clear()

    analyzer.analyze_event(session, event)

    assert calls == (["AAPL", "MSFT"] if changed == "company" else ["discovery", "AAPL", "MSFT"])
    assert event.status == "complete"


def test_pending_batch_stops_at_budget_without_marking_remaining_events_failed(
    session: Session, settings: Settings,
) -> None:
    events = [failed_event(session), failed_event(session)]
    for event in events:
        event.status, event.error = "pending", None
        event.analysis_attempts = 0
        event.analysis_stale = False
        event.analysis_next_retry_at = None
    session.commit()
    complete = Mock(side_effect=LLMBudgetExceeded("预算不足"))
    finish = Mock()
    analyzer = EventAnalyzer(settings, completion=complete)

    assert analyzer.analyze_pending(session, on_event_finish=finish) == 0

    complete.assert_called_once()
    finish.assert_called_once()
    assert analyzer.last_processed_event_ids == []
    assert all(event.status == "pending" and event.analysis_attempts == 0 for event in events)


@pytest.mark.parametrize("failure_at", ["first", "after_success", "repair"])
def test_x_budget_pause_preserves_pending_post_versions_and_completed_screening(
    session_factory: SessionFactory, settings: Settings, failure_at: str,
) -> None:
    service = x_service(session_factory, settings, FakeFetcher([
        browser_post("99081"), browser_post("99082"), browser_post("99083"),
    ]))
    service.execute(screen_posts=False)
    with session_factory() as session:
        original_versions = {
            post.id: post.screening_version for post in session.scalars(select(XPost))
        }
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1 and failure_at == "after_success":
            return json.dumps(SCREENING)
        if len(calls) == 1 and failure_at == "repair":
            return "invalid json"
        raise LLMBudgetExceeded("预算不足")

    service.screener._completion = complete
    service.screen_pending()

    assert len(calls) == (1 if failure_at == "first" else 2)
    with session_factory() as session:
        posts = session.scalars(select(XPost)).all()
        pending = [post for post in posts if post.screening_status == "pending"]
        assert len(pending) == (2 if failure_at == "after_success" else 3)
        assert all(post.screening_version == original_versions[post.id] for post in pending)
        assert all(not post.screening for post in pending)
        assert all("error" not in post.screening for post in posts)


@pytest.mark.parametrize("deny_at", [1, 3])
def test_recovery_budget_pause_restores_attempts_and_resumes_queued_batch(
    session_factory: SessionFactory, settings: Settings, deny_at: int,
) -> None:
    with session_factory() as session:
        events = [failed_event(session), failed_event(session)]
        event_ids = [event.id for event in events]
        created_batch = create_analysis_recovery(session, [
            {"event_id": event.id, "expected_evidence_version": event.evidence_version}
            for event in events
        ], idempotency_key="budget-recovery")
        session.commit()
        batch_id = created_batch.id
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        current = stage(prompt)
        calls.append(current)
        if len(calls) == deny_at:
            raise LLMBudgetExceeded("每日预算不足，已暂停")
        return json.dumps(
            payload(["AAPL", "MSFT"]) if current == "discovery" else VALID_IMPACT_PAYLOAD
        )

    analyzer = EventAnalyzer(settings, completion=complete)
    run_analysis_recovery(session_factory, analyzer, batch_id)

    assert len(calls) == deny_at
    with session_factory() as session:
        batch = session.get(AnalysisRecoveryBatch, batch_id)
        assert batch is not None and batch.status == "pending_model" and batch.active_slot == 1
        assert "预算不足" in (batch.error or "")
        assert batch.completed_at is None and batch.counts["queued"] == 2
        items = session.scalars(select(AnalysisRecoveryItem).order_by(
            AnalysisRecoveryItem.id,
        )).all()
        assert all(item.status == "queued" and item.attempts == 0 for item in items)
        assert all(item.attempt_history == [] and item.completed_at is None for item in items)
        for event_id in event_ids:
            event = session.get(Event, event_id)
            assert event is not None and event.analysis_attempts == 3 and event.status == "error"
            if event_id == items[0].event_id:
                assert (event.error or "").startswith("预算暂停：")
            else:
                assert event.error == "old TimeoutError"

    run_analysis_recovery(session_factory, analyzer, batch_id)

    assert calls[deny_at:] == (
        ["discovery", "AAPL", "MSFT", "discovery", "AAPL", "MSFT"] if deny_at == 1
        else ["MSFT", "discovery", "AAPL", "MSFT"]
    )
    with session_factory() as session:
        batch = session.get(AnalysisRecoveryBatch, batch_id)
        assert batch is not None and batch.status == "completed" and batch.active_slot is None
        items = session.scalars(select(AnalysisRecoveryItem)).all()
        assert all(item.status == "completed" and item.attempts == 1 for item in items)
        assert all(
            [attempt["status"] for attempt in item.attempt_history] == ["started", "completed"]
            for item in items
        )


def test_budget_resume_keeps_previous_real_failure_in_the_same_attempt(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    calls: list[str] = []
    paused = True

    def complete(_system: str, prompt: str) -> str:
        current = stage(prompt)
        calls.append(current)
        if current == "discovery":
            return json.dumps(payload(["AAPL", "MSFT"]))
        if current == "AAPL":
            raise TimeoutError("upstream timed out")
        if paused:
            raise LLMBudgetExceeded("预算不足")
        return json.dumps(VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    with pytest.raises(LLMBudgetExceeded):
        analyzer.analyze_event(session, event)
    assert event.analysis_attempts == 0 and event.status == "pending"
    paused = False
    analyzer.analyze_event(session, event)

    assert calls == ["discovery", "AAPL", "MSFT", "MSFT"]
    assert event.status == "partial" and event.analysis_attempts == 1
    assert event.analysis_next_retry_at is not None
    failed = session.scalar(select(EventSecurityImpact).where(
        EventSecurityImpact.status == "error",
    ))
    assert failed is not None and failed.retryable and "TimeoutError" in (failed.error or "")


def test_budget_pause_does_not_overwrite_concurrent_evidence_update(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    initial_version = event.evidence_version

    def complete(_system: str, prompt: str) -> str:
        if stage(prompt) == "discovery":
            return json.dumps(payload(["AAPL"]))
        with Session(session.get_bind()) as writer:
            current = writer.get(Event, event.id)
            assert current is not None
            current.evidence_version += 1
            current.title = "人工更新后的事实"
            current.error = "新的证据等待分析"
            writer.commit()
        raise LLMBudgetExceeded("预算不足")

    with pytest.raises(LLMBudgetExceeded):
        EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert event.evidence_version == initial_version + 1
    assert event.title == "人工更新后的事实"
    assert event.error == "新的证据等待分析"
    assert event.analysis_attempts == 0
    assert "_budget_checkpoint" not in (event.raw_response or "")
