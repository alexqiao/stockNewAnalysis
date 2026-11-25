from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from threading import Event as Gate
from typing import Any
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Article, Event, EventArticle, EventSecurityImpact, Security
from trade_news_analysis.recovery_models import AnalysisRecoveryBatch, AnalysisRecoveryItem
from trade_news_analysis.services import analysis_recovery
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.analysis_recovery import (
    RecoveryBusyError,
    RecoveryConflictError,
    create_analysis_recovery,
    preview_analysis_recovery,
    recover_interrupted_recoveries,
    recovery_batch_payload,
    resume_analysis_recovery,
    run_analysis_recovery,
)
from trade_news_analysis.services.coordinator import PipelineCoordinator

from .test_analysis import completion


def failed_event(
    session: Session, *, age: int = 1, linked: bool = True, eligible: bool = True,
) -> Event:
    identity = uuid4().hex
    timestamp = datetime.now(UTC) - timedelta(days=age)
    article = Article(fingerprint=identity, canonical_url=f"https://example.com/{identity}",
                      source="Wire", title="Apple launches paid service",
                      summary="Customers started paying.", story_cluster_id=identity,
                      published_at=timestamp, analysis_eligible=eligible)
    event = Event(event_key=identity, title=article.title, status="error", error="old TimeoutError",
                  occurred_at=timestamp, model="previous-model", analysis_attempts=3,
                  analysis_next_retry_at=timestamp, raw_response="old model response",
                  analysis_stale=True, analysis_stale_reason="older failed analysis")
    session.add_all([article, event])
    session.flush()
    session.add(EventArticle(event_id=event.id, article_id=article.id))
    if linked:
        apple = session.scalar(select(Security).where(Security.symbol == "AAPL"))
        assert apple is not None
        session.add(EventSecurityImpact(event_id=event.id, security_id=apple.id, status="error",
                                        error="original impact error", model="previous-model",
                                        is_current=False, retryable=True))
    session.commit()
    return event


def selection(event: Event) -> list[dict[str, int]]:
    return [{"event_id": event.id, "expected_evidence_version": event.evidence_version}]


def batch_for(session: Session, event: Event, key: str = "test") -> AnalysisRecoveryBatch:
    batch = create_analysis_recovery(session, selection(event), idempotency_key=key)
    session.commit()
    return batch


def test_preview_is_read_only_and_uses_original_sources_and_historical_watchlist_links(
    session: Session,
) -> None:
    recent = failed_event(session)
    failed_event(session, age=15)
    failed_event(session, age=250)
    failed_event(session, eligible=False)
    no_link = failed_event(session, linked=False)
    no_link.raw_response = '{"candidates": [{"symbol": "AAPL", "market": "US"}]}'
    undated = failed_event(session)
    undated.occurred_at = None
    undated.article_links[0].article.published_at = None
    session.commit()

    preview = preview_analysis_recovery(session)

    assert [item["event_id"] for item in preview["candidates"]] == [recent.id]
    assert preview["total_eligible"] == 1
    assert preview["exclusions"] == {"outside_recent_window": 2, "no_eligible_source": 1,
                                     "no_active_watchlist_link": 1, "missing_news_time": 1}
    assert preview["candidates"][0]["related_securities"][0]["symbol"] == "AAPL"
    assert recent.analysis_attempts == 3 and not session.dirty
    assert session.scalar(select(func.count()).select_from(AnalysisRecoveryBatch)) == 0
    assert session.scalar(select(func.count()).select_from(AnalysisRecoveryItem)) == 0


def test_request_limits_versions_idempotency_and_active_batch_mutual_exclusion(
    session: Session,
) -> None:
    event = failed_event(session)
    with pytest.raises(ValueError, match="1 和 100"):
        preview_analysis_recovery(session, 101)
    with pytest.raises(RecoveryConflictError, match="证据版本"):
        create_analysis_recovery(session, [{"event_id": event.id, "expected_evidence_version": 99}],
                                 idempotency_key="stale")
    batch = batch_for(session, event)
    repeated = create_analysis_recovery(session, selection(event), idempotency_key="test")
    assert repeated.id == batch.id
    with pytest.raises(RecoveryConflictError, match="不同"):
        create_analysis_recovery(session, selection(event), idempotency_key="test", max_events=100)
    with pytest.raises(RecoveryBusyError):
        create_analysis_recovery(session, selection(event), idempotency_key="other")
    assert session.scalar(select(func.count()).select_from(AnalysisRecoveryBatch)) == 1


def test_legacy_failed_batch_keeps_idempotent_replay_without_reclassifying_its_scope(
    session: Session,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event, "legacy")
    batch.counts = {key: value for key, value in batch.counts.items()
                    if key not in {"mode", "window_start", "window_end", "lookback_days"}}
    normalized = [(event.id, event.evidence_version)]
    batch.request_hash = hashlib.sha256(json.dumps([normalized, 20]).encode()).hexdigest()
    session.commit()
    replay = create_analysis_recovery(session, selection(event), idempotency_key="legacy")
    assert replay.id == batch.id
    payload = recovery_batch_payload(session, replay)
    assert payload["mode"] == "failed" and payload["window_start"] is None
    with pytest.raises(RecoveryConflictError, match="不同"):
        create_analysis_recovery(session, selection(event), idempotency_key="legacy",
                                 mode="recent_stale")


def test_preview_batches_database_reads_and_omits_raw_model_responses(
    session: Session, session_factory: SessionFactory,
) -> None:
    for _ in range(30):
        failed_event(session)
    statements: list[str] = []

    def record(
        _connection: Any, _cursor: Any, statement: str, _parameters: Any,
        _context: Any, _executemany: Any,
    ) -> None:
        statements.append(statement)

    bind = session.get_bind()
    sqlalchemy_event.listen(bind, "before_cursor_execute", record)
    try:
        with session_factory() as reader:
            preview = preview_analysis_recovery(reader)
    finally:
        sqlalchemy_event.remove(bind, "before_cursor_execute", record)
    assert preview["total_eligible"] == 30 and len(preview["candidates"]) == 20
    assert len(statements) <= 7
    assert all("raw_response" not in statement for statement in statements)


def test_recovery_restarts_budget_and_keeps_original_failure_audit(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    original = session.scalar(select(AnalysisRecoveryItem)).original_state  # type: ignore[union-attr]
    analyzer = EventAnalyzer(settings, completion=completion)

    run_analysis_recovery(session_factory, analyzer, batch.id)

    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "completed"
    assert payload["counts"] == {"queued": 0, "running": 0, "completed": 1, "failed": 0,
                                 "skipped": 0, "total": 1}
    assert payload["items"][0]["attempts"] == 1
    assert payload["items"][0]["original_state"] == {
        key: value for key, value in original.items() if key != "raw_response"
    }
    saved_item = session.scalar(select(AnalysisRecoveryItem))
    assert saved_item is not None and saved_item.original_state == original
    assert original["analysis_attempts"] == 3 and original["model"] == "previous-model"
    assert original["error"] == "old TimeoutError"
    assert original["impacts"][0]["error"] == "original impact error"
    assert event.status == "complete" and event.analysis_attempts == 1
    assert event.analysis_next_retry_at is None


def test_transient_recovery_is_bounded_with_backoff_and_no_normal_retry_leak(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    model = Mock(side_effect=TimeoutError("temporary failure"))
    analyzer = EventAnalyzer(settings, completion=model)
    with patch("trade_news_analysis.services.analysis_recovery._retry_backoff") as backoff:
        run_analysis_recovery(session_factory, analyzer, batch.id, after_analysis=Mock())
        run_analysis_recovery(session_factory, analyzer, batch.id, after_analysis=Mock())
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "failed" and payload["counts"]["failed"] == 1
    assert payload["items"][0]["attempts"] == 3
    assert payload["items"][0]["retryable"] is False
    assert model.call_count == 3
    assert [call.args[0] for call in backoff.call_args_list] == [1, 2]
    assert event.analysis_attempts == 3 and event.analysis_next_retry_at is None
    with pytest.raises(RecoveryConflictError):
        resume_analysis_recovery(session, batch.id)


def test_permanent_error_stops_after_one_attempt(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    model = Mock(side_effect=ValueError("permanent invalid input"))
    with patch("trade_news_analysis.services.analysis_recovery._retry_backoff") as backoff:
        run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id)
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["items"][0]["attempts"] == 1
    assert payload["items"][0]["retryable"] is False
    assert payload["status"] == "failed"
    assert event.analysis_next_retry_at is None
    backoff.assert_not_called()


def test_failed_attempt_still_refreshes_withdrawn_impacts(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    event.impacts[0].is_current = True
    session.commit()
    batch = batch_for(session, event)
    model = Mock(side_effect=ValueError("permanent input error"))
    refresh = Mock()
    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id,
                          after_analysis=refresh)
    refresh.assert_called_once()
    session.expire_all()
    assert event.impacts[0].is_current is False and batch.status == "failed"


def test_interrupted_snapshot_refresh_can_resume_without_more_model_attempts(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    model = Mock(side_effect=completion)
    analyzer = EventAnalyzer(settings, completion=model)
    refresh = Mock(side_effect=[RuntimeError("snapshot unavailable"), None])
    run_analysis_recovery(session_factory, analyzer, batch.id, after_analysis=refresh)
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "interrupted" and payload["refresh_pending"]
    assert payload["counts"]["completed"] == 1
    calls = model.call_count
    resume_analysis_recovery(session, batch.id)
    session.commit()
    run_analysis_recovery(session_factory, EventAnalyzer(settings), batch.id,
                          after_analysis=refresh)
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "completed" and not payload["refresh_pending"]
    assert payload["items"][0]["attempts"] == 1
    assert refresh.call_count == 2 and model.call_count == calls


@pytest.mark.parametrize("legacy_missing_marker", [False, True])
def test_final_item_commit_then_process_restart_preserves_refresh_without_repeating_model(
    session: Session, session_factory: SessionFactory, settings: Settings,
    legacy_missing_marker: bool,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)

    def inspect_attempt(*args: Any, **kwargs: Any) -> Any:
        with session_factory() as reader:
            durable_batch = reader.get(AnalysisRecoveryBatch, batch.id)
            durable_item = reader.scalar(select(AnalysisRecoveryItem))
            assert durable_batch is not None and durable_batch.counts["refresh_pending"]
            assert durable_item is not None and durable_item.status == "running"
        return completion(*args, **kwargs)

    model = Mock(side_effect=inspect_attempt)
    analyzer = EventAnalyzer(settings, completion=model)
    original_run_item = analysis_recovery._run_item

    def crash_after_commit(
        worker: Session, worker_analyzer: EventAnalyzer, worker_batch: AnalysisRecoveryBatch,
        item: AnalysisRecoveryItem,
    ) -> None:
        original_run_item(worker, worker_analyzer, worker_batch, item)
        raise KeyboardInterrupt("process terminated after final item commit")

    refresh = Mock()
    with patch.object(analysis_recovery, "_run_item", side_effect=crash_after_commit):
        with pytest.raises(KeyboardInterrupt, match="final item commit"):
            run_analysis_recovery(session_factory, analyzer, batch.id, after_analysis=refresh)
    refresh.assert_not_called()
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "running" and payload["refresh_pending"]
    assert payload["items"][0]["status"] == "completed"
    calls = model.call_count

    if legacy_missing_marker:
        batch.counts = {**batch.counts, "refresh_pending": False}
        session.commit()
    recover_interrupted_recoveries(session)
    session.commit()
    assert batch.counts["refresh_pending"]
    resume_analysis_recovery(session, batch.id)
    session.commit()
    assert not analysis_recovery.recovery_requires_model(session, batch.id)
    run_analysis_recovery(session_factory, EventAnalyzer(settings), batch.id,
                          after_analysis=refresh)

    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "completed" and not payload["refresh_pending"]
    assert payload["items"][0]["attempts"] == 1 and model.call_count == calls
    refresh.assert_called_once()


@pytest.mark.parametrize("failure", [False, True])
def test_terminal_pending_refresh_can_resume_without_retrying_any_model_item(
    session: Session, session_factory: SessionFactory, settings: Settings, failure: bool,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    model = Mock(side_effect=ValueError("permanent") if failure else completion)
    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id)
    session.expire_all()
    status = "failed" if failure else "completed"
    assert batch.status == status and batch.counts["refresh_pending"]
    attempts = recovery_batch_payload(session, batch)["items"][0]["attempts"]
    calls = model.call_count
    resume_analysis_recovery(session, batch.id)
    session.commit()
    assert not analysis_recovery.recovery_requires_model(session, batch.id)
    refresh = Mock()
    run_analysis_recovery(session_factory, EventAnalyzer(settings), batch.id,
                          after_analysis=refresh)
    session.expire_all()
    assert batch.status == status and not batch.counts["refresh_pending"]
    assert recovery_batch_payload(session, batch)["items"][0]["attempts"] == attempts
    assert model.call_count == calls
    refresh.assert_called_once()
    with pytest.raises(RecoveryConflictError):
        resume_analysis_recovery(session, batch.id)


def test_coordinator_dispatches_snapshot_only_resume_without_model_configuration(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    refresh = Mock(side_effect=RuntimeError("snapshot unavailable"))
    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=completion), batch.id,
                          after_analysis=refresh)
    session.expire_all()
    assert batch.status == "interrupted" and batch.counts["refresh_pending"]
    configured = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured)
    assert not configured.llm_configured
    try:
        with patch.object(coordinator.analyzer, "analyze_event") as analyze, patch(
            "trade_news_analysis.services.coordinator.rebuild_signal_snapshots",
        ) as rebuild:
            coordinator.resume_analysis_recovery(batch.id)
            assert coordinator._recovery_future is not None
            coordinator._recovery_future.result(10)
        analyze.assert_not_called()
        rebuild.assert_called_once()
        session.expire_all()
        payload = recovery_batch_payload(session, batch)
        assert payload["status"] == "completed" and not payload["refresh_pending"]
        assert payload["items"][0]["attempts"] == 1
    finally:
        coordinator.shutdown()


@pytest.mark.parametrize("change,reason", [
    ("version", "evidence_version_changed"), ("watchlist", "no_active_watchlist_link"),
    ("expired", "outside_recent_window"), ("source", "no_eligible_source"),
])
def test_execution_rechecks_selected_evidence_and_eligibility(
    session: Session, session_factory: SessionFactory, settings: Settings, change: str, reason: str,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    if change == "version":
        event.evidence_version += 1
    elif change == "watchlist":
        event.impacts[0].security.watchlist_entry.active = False  # type: ignore[union-attr]
    elif change == "expired":
        event.article_links[0].article.published_at = datetime.now(UTC) - timedelta(days=250)
    else:
        event.article_links[0].article.analysis_eligible = False
    session.commit()
    model = Mock(side_effect=AssertionError("must not call model"))

    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id)

    session.expire_all()
    item = recovery_batch_payload(session, batch)["items"][0]
    assert item["status"] == "skipped" and item["skip_reason"] == reason
    assert item["attempts"] == 0 and event.analysis_attempts == 3
    model.assert_not_called()


def test_unconfigured_batch_is_persisted_without_empty_model_attempts(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    coordinator = PipelineCoordinator(session_factory, settings)
    try:
        payload = coordinator.submit_analysis_recovery(selection(event), idempotency_key="pending")
        repeated = coordinator.submit_analysis_recovery(selection(event), idempotency_key="pending")
        assert payload["status"] == "pending_model" and repeated["id"] == payload["id"]
        assert payload["counts"]["queued"] == 1
        assert "LLM" in payload["error"] and payload["items"][0]["attempts"] == 0
        assert coordinator._recovery_future is None
        coordinator.analyzer = EventAnalyzer(settings, completion=completion)
        future = coordinator.dispatch_analysis_recovery()
        assert future is not None
        future.result(10)
        session.expire_all()
        assert session.get(AnalysisRecoveryBatch, payload["id"]).status == "completed"  # type: ignore[union-attr]
    finally:
        coordinator.shutdown()


def test_busy_pipeline_preserves_and_runs_recovery_with_scheduler_disabled(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    started, release = Gate(), Gate()
    configured = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured,
                                      analyzer=EventAnalyzer(configured, completion=completion))

    def block(_event_id: int) -> None:
        started.set()
        assert release.wait(5)

    try:
        with patch.object(coordinator, "_execute_analysis", side_effect=block):
            prior = coordinator.submit_analysis(1)
            assert started.wait(5)
            payload = coordinator.submit_analysis_recovery(selection(event), idempotency_key="busy")
            assert payload["status"] == "queued" and payload["counts"]["queued"] == 1
            assert payload["items"][0]["attempts"] == 0
            assert coordinator.submit_analysis_recovery(
                selection(event), idempotency_key="busy",
            )["id"] == payload["id"]
            assert settings.scheduler_enabled is False
            release.set()
            prior.result(5)
            assert coordinator._recovery_future is not None
            coordinator._recovery_future.result(10)
        session.expire_all()
        saved = session.get(AnalysisRecoveryBatch, payload["id"])
        assert saved is not None and saved.status == "completed"
        assert saved.counts["completed"] == 1
        assert not coordinator.busy
    finally:
        release.set()
        coordinator.shutdown()


def test_restart_marks_inflight_interrupted_and_resumes_only_remaining_budget(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    item = session.scalar(select(AnalysisRecoveryItem))
    assert item is not None
    item.status, item.attempts = "running", 2
    item.attempt_history = [{"attempt": 2, "status": "started"}]
    batch.status = "running"
    session.commit()
    recover_interrupted_recoveries(session)
    session.commit()
    assert batch.status == "interrupted" and batch.active_slot is None
    assert item.status == "failed" and item.attempts == 2 and item.retryable
    assert event.analysis_next_retry_at is None
    original = item.original_state
    model = Mock(side_effect=TimeoutError("still failing"))
    coordinator = PipelineCoordinator(session_factory, settings,
                                      analyzer=EventAnalyzer(settings, completion=model))
    try:
        coordinator.resume_analysis_recovery(batch.id)
        assert coordinator._recovery_future is not None
        coordinator._recovery_future.result(10)
        session.expire_all()
        assert item.attempts == 3 and item.status == "failed" and not item.retryable
        assert item.original_state == original and model.call_count == 1
        with pytest.raises(RecoveryConflictError):
            coordinator.resume_analysis_recovery(batch.id)
    finally:
        coordinator.shutdown()


def test_restart_dispatches_durable_queued_work_without_scheduler(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    configured = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured,
                                      analyzer=EventAnalyzer(configured, completion=completion))
    try:
        coordinator.recover_interrupted()
        assert coordinator._recovery_future is not None
        coordinator._recovery_future.result(10)
        session.expire_all()
        assert batch.status == "completed"
    finally:
        coordinator.shutdown()


def test_recent_stale_preview_includes_successful_and_failed_unlinked_news_only(
    session: Session,
) -> None:
    stale = failed_event(session, linked=False)
    stale.status, stale.error = "complete", None
    stale.occurred_at = datetime.now(UTC) - timedelta(days=250)
    stale.first_disclosed_at = stale.occurred_at
    recent_error = failed_event(session, linked=False)
    current = failed_event(session, linked=False)
    current.status, current.error, current.analysis_stale = "complete", None, False
    failed_event(session, linked=False, age=8)
    failed_event(session, linked=False, eligible=False)
    session.commit()

    preview = preview_analysis_recovery(session, mode="recent_stale")

    assert {item["event_id"] for item in preview["candidates"]} == {stale.id, recent_error.id}
    assert all(item["related_securities"] == [] for item in preview["candidates"])
    assert all(item["news_published_at"] == item["occurred_at"]
               for item in preview["candidates"])
    assert preview["mode"] == "recent_stale" and preview["lookback_days"] == 7
    assert preview["exclusions"] == {"outside_recent_window": 1, "no_eligible_source": 1}
    assert preview_analysis_recovery(session)["total_eligible"] == 0
    assert not session.dirty


@pytest.mark.parametrize("mode", ["failed", "recent_stale"])
@pytest.mark.parametrize("offset,reason", [
    (-timedelta(days=7), None), (-timedelta(days=7, microseconds=1), "outside_recent_window"),
    (None, "missing_news_time"), (timedelta(microseconds=1), "future_news_time"),
])
def test_both_modes_enforce_real_publication_time_and_inclusive_seven_day_boundary(
    session: Session, mode: analysis_recovery.RecoveryMode,
    offset: timedelta | None, reason: str | None,
) -> None:
    now = datetime(2026, 10, 22, 12, tzinfo=UTC)
    event = failed_event(session)
    event.occurred_at = event.first_disclosed_at = now
    event.article_links[0].article.published_at = now + offset if offset is not None else None
    session.commit()
    preview = preview_analysis_recovery(session, mode=mode, now=now)
    with patch.object(analysis_recovery, "utc_now", return_value=now):
        if reason:
            assert preview["total_eligible"] == 0 and preview["exclusions"][reason] == 1
            with pytest.raises(RecoveryConflictError, match=reason):
                create_analysis_recovery(session, selection(event), idempotency_key="window",
                                         mode=mode)
        else:
            assert preview["total_eligible"] == 1
            batch = create_analysis_recovery(session, selection(event), idempotency_key="window",
                                             mode=mode)
            assert batch.counts["window_start"] == (now - timedelta(days=7)).isoformat()
            assert batch.counts["window_end"] == now.isoformat()


def test_mode_and_original_window_survive_idempotent_replay_and_successful_reassessment(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session, linked=False)
    event.status, event.error = "complete", None
    session.commit()
    now = datetime.now(UTC)
    with patch.object(analysis_recovery, "utc_now", return_value=now):
        batch = create_analysis_recovery(session, selection(event), idempotency_key="stale",
                                         mode="recent_stale")
        session.commit()
    scope = {key: batch.counts[key] for key in
             ("mode", "window_start", "window_end", "lookback_days")}
    with patch.object(analysis_recovery, "utc_now", return_value=now + timedelta(days=1)):
        replay = create_analysis_recovery(session, selection(event), idempotency_key="stale",
                                          mode="recent_stale")
    assert replay.id == batch.id and all(batch.counts[key] == value for key, value in scope.items())
    with pytest.raises(RecoveryConflictError, match="不同"):
        create_analysis_recovery(session, selection(event), idempotency_key="stale", mode="failed")
    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=completion), batch.id)
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["status"] == "completed" and payload["counts"]["completed"] == 1
    assert all(payload[key] == value == batch.counts[key] for key, value in scope.items())
    assert payload["items"][0]["original_state"]["status"] == "complete"
    assert payload["items"][0]["original_state"]["analysis_attempts"] == 3


@pytest.mark.parametrize("change,reason", [
    ("waited", "outside_recent_window"), ("resolved", "not_stale"),
    ("source", "no_eligible_source"),
])
def test_recent_stale_revalidates_current_window_and_eligibility_before_any_attempt(
    session: Session, session_factory: SessionFactory, settings: Settings, change: str, reason: str,
) -> None:
    event = failed_event(session, linked=False)
    event.status, event.error = "complete", None
    session.commit()
    now = datetime.now(UTC)
    with patch.object(analysis_recovery, "utc_now", return_value=now):
        batch = create_analysis_recovery(session, selection(event), idempotency_key="runtime",
                                         mode="recent_stale")
    if change == "resolved":
        event.analysis_stale = False
    elif change == "source":
        event.article_links[0].article.analysis_eligible = False
    session.commit()
    original_window = batch.counts["window_end"]
    model = Mock(side_effect=AssertionError("must not call model"))
    at_runtime = now + timedelta(days=8) if change == "waited" else now
    with patch.object(analysis_recovery, "utc_now", return_value=at_runtime):
        run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id)
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["items"][0]["skip_reason"] == reason
    assert payload["items"][0]["attempts"] == 0 and payload["counts"]["skipped"] == 1
    assert payload["window_end"] == original_window and payload["mode"] == "recent_stale"
    model.assert_not_called()


def test_recent_stale_restart_keeps_mode_without_watchlist_and_preserves_remaining_budget(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session, linked=False)
    batch = create_analysis_recovery(session, selection(event), idempotency_key="restart-stale",
                                     mode="recent_stale")
    session.commit()
    item = session.scalar(select(AnalysisRecoveryItem))
    assert item is not None
    item.status, item.attempts = "running", 2
    batch.status = "running"
    session.commit()
    recover_interrupted_recoveries(session)
    session.commit()
    resume_analysis_recovery(session, batch.id)
    session.commit()
    model = Mock(side_effect=TimeoutError("still failing"))
    run_analysis_recovery(session_factory, EventAnalyzer(settings, completion=model), batch.id,
                          after_analysis=Mock())
    session.expire_all()
    payload = recovery_batch_payload(session, batch)
    assert payload["mode"] == "recent_stale" and payload["lookback_days"] == 7
    assert payload["items"][0]["attempts"] == 3 and model.call_count == 1
    assert payload["items"][0]["retryable"] is False and payload["status"] == "failed"
    with pytest.raises(RecoveryConflictError):
        resume_analysis_recovery(session, batch.id)
