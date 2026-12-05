from __future__ import annotations

from threading import Event as Gate
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.recovery_models import AnalysisRecoveryBatch, AnalysisRecoveryItem
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.coordinator import PipelineCoordinator

from .test_analysis import completion
from .test_analysis_recovery import batch_for, failed_event, selection

PREFIX = "/api/v1/analysis-recovery"


def test_preview_and_request_validation_are_read_only(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    failed_event(session, linked=False)
    app = create_app(settings=settings, session_factory=session_factory)
    with TestClient(app) as client:
        result = client.get(f"{PREFIX}/preview")
        assert result.status_code == 200
        assert result.json()["total_eligible"] == 1
        assert result.json()["candidates"][0]["event_id"] == event.id
        assert result.json()["model_configured"] is False
        for limit in (0, 101):
            assert client.get(f"{PREFIX}/preview", params={"limit": limit}).status_code == 422
        assert client.get(f"{PREFIX}/preview", params={"mode": "all"}).status_code == 422
        for body in (
            {"idempotency_key": "without-preview", "mode": "failed"},
            {"selections": [], "idempotency_key": "test"},
            {"selections": selection(event), "idempotency_key": "test", "max_events": 101},
            {"selections": [{"event_id": event.id}], "idempotency_key": "test"},
            {"selections": selection(event), "idempotency_key": "test", "force": True},
            {"selections": selection(event), "idempotency_key": "test", "mode": "all"},
        ):
            assert client.post(f"{PREFIX}/batches", json=body).status_code == 422
        assert client.get(f"{PREFIX}/batches").json() == {"items": []}
    assert session.scalar(select(func.count()).select_from(AnalysisRecoveryBatch)) == 0


def test_api_persists_missing_model_batch_idempotently_and_reports_conflicts(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    body = {"selections": selection(event), "idempotency_key": "api-pending"}
    app = create_app(settings=settings, session_factory=session_factory)
    with TestClient(app) as client:
        response = client.post(f"{PREFIX}/batches", json=body)
        assert response.status_code == 202
        payload = response.json()
        assert payload["status"] == "pending_model"
        assert payload["counts"]["queued"] == 1
        assert payload["items"][0]["attempts"] == 0
        assert "LLM" in payload["error"]
        batch_id = payload["id"]
        assert client.post(f"{PREFIX}/batches", json=body).json()["id"] == batch_id
        assert client.post(f"{PREFIX}/batches", json={
            **body, "max_events": 100,
        }).status_code == 409
        assert client.post(f"{PREFIX}/batches", json={
            **body, "idempotency_key": "other",
        }).status_code == 409
        assert client.get(f"{PREFIX}/batches/{batch_id}").json()["counts"]["queued"] == 1
        assert len(client.get(f"{PREFIX}/batches").json()["items"]) == 1
        assert client.get(f"{PREFIX}/batches/999999").status_code == 404
        assert client.post(f"{PREFIX}/batches/999999/resume").status_code == 404
    session.expire_all()
    assert event.analysis_attempts == 3 and event.error == "old TimeoutError"


def test_api_rejects_changed_evidence_without_creating_batch(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    body = {"selections": selection(event), "idempotency_key": "old-preview"}
    event.evidence_version += 1
    session.commit()
    with TestClient(create_app(settings=settings, session_factory=session_factory)) as client:
        response = client.post(f"{PREFIX}/batches", json=body)
        assert response.status_code == 409
        assert "证据版本" in response.json()["detail"]
        assert client.get(f"{PREFIX}/batches").json() == {"items": []}


def test_api_busy_request_is_durable_and_executes_after_prior_task(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    configured = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured,
                                      analyzer=EventAnalyzer(configured, completion=completion))
    app = create_app(settings=configured, session_factory=session_factory, coordinator=coordinator)
    started, release = Gate(), Gate()

    def block(_event_id: int) -> None:
        started.set()
        assert release.wait(5)

    with TestClient(app) as client, patch.object(
        coordinator, "_execute_analysis", side_effect=block,
    ):
        prior = coordinator.submit_analysis(1)
        try:
            assert started.wait(5)
            response = client.post(f"{PREFIX}/batches", json={
                "selections": selection(event), "idempotency_key": "api-busy",
            })
            assert response.status_code == 202
            payload = response.json()
            assert payload["status"] == "queued" and payload["counts"]["queued"] == 1
            saved = client.get(f"{PREFIX}/batches/{payload['id']}").json()
            assert saved["items"][0]["attempts"] == 0
        finally:
            release.set()
        prior.result(5)
        assert coordinator._recovery_future is not None
        coordinator._recovery_future.result(10)
        saved = client.get(f"{PREFIX}/batches/{payload['id']}").json()
        assert saved["status"] == "completed" and saved["counts"]["completed"] == 1
        assert saved["items"][0]["original_state"]["analysis_attempts"] == 3


def test_api_restart_exposes_interruption_and_resume_preserves_budget(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    batch_id = batch.id
    item = session.scalar(select(AnalysisRecoveryItem))
    assert item is not None
    item.status, item.attempts = "running", 1
    item.attempt_history = [{"attempt": 1, "status": "started"}]
    batch.status = "running"
    session.commit()
    configured = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured,
                                      analyzer=EventAnalyzer(configured, completion=completion))
    app = create_app(settings=configured, session_factory=session_factory, coordinator=coordinator)
    with TestClient(app) as client:
        saved = client.get(f"{PREFIX}/batches/{batch_id}").json()
        assert saved["status"] == "interrupted"
        assert saved["items"][0]["attempts"] == 1
        assert coordinator._recovery_future is None
        response = client.post(f"{PREFIX}/batches/{batch_id}/resume")
        assert response.status_code == 202
        assert coordinator._recovery_future is not None
        coordinator._recovery_future.result(10)
        saved = client.get(f"{PREFIX}/batches/{batch_id}").json()
        assert saved["status"] == "completed" and saved["items"][0]["attempts"] == 2
        assert client.post(f"{PREFIX}/batches/{batch_id}/resume").status_code == 409


def test_api_cannot_resume_exhausted_interruption(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    batch.status, batch.active_slot = "interrupted", None
    item = session.scalar(select(AnalysisRecoveryItem))
    assert item is not None
    item.status, item.attempts, item.retryable = "failed", 3, False
    batch.counts = {**batch.counts, "refresh_pending": False}
    session.commit()
    with TestClient(create_app(settings=settings, session_factory=session_factory)) as client:
        response = client.post(f"{PREFIX}/batches/{batch.id}/resume")
        assert response.status_code == 409
        assert "预算" in response.json()["detail"]


def test_api_exhausted_inflight_restart_can_only_refresh_snapshots(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    batch = batch_for(session, event)
    batch.status = "running"
    item = session.scalar(select(AnalysisRecoveryItem))
    assert item is not None
    item.status, item.attempts = "running", 3
    session.commit()
    app = create_app(settings=settings, session_factory=session_factory)
    with TestClient(app) as client:
        coordinator = app.state.coordinator
        with patch.object(coordinator.analyzer, "analyze_event") as analyze:
            response = client.post(f"{PREFIX}/batches/{batch.id}/resume")
            assert response.status_code == 202
            assert coordinator._recovery_future is not None
            coordinator._recovery_future.result(10)
            analyze.assert_not_called()
        saved = client.get(f"{PREFIX}/batches/{batch.id}").json()
        assert saved["status"] == "failed" and not saved["refresh_pending"]
        assert saved["items"][0]["attempts"] == 3
        assert client.post(f"{PREFIX}/batches/{batch.id}/resume").status_code == 409


def test_shutdown_returns_retryable_status_without_losing_idempotent_request(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session)
    coordinator = PipelineCoordinator(session_factory, settings)
    app = create_app(settings=settings, session_factory=session_factory, coordinator=coordinator)
    body = {"selections": selection(event), "idempotency_key": "uncertain-response"}
    with TestClient(app) as client:
        created = client.post(f"{PREFIX}/batches", json=body)
        assert created.status_code == 202
        batch_id = created.json()["id"]
        coordinator._shutting_down = True
        try:
            assert client.post(f"{PREFIX}/batches", json=body).status_code == 503
            assert client.post(f"{PREFIX}/batches/{batch_id}/resume").status_code == 503
        finally:
            coordinator._shutting_down = False
        replay = client.post(f"{PREFIX}/batches", json=body)
        assert replay.status_code == 202 and replay.json()["id"] == batch_id
        assert len(client.get(f"{PREFIX}/batches").json()["items"]) == 1


def test_recent_stale_api_previews_and_durably_queues_all_recent_stale_news(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    event = failed_event(session, linked=False)
    event.status, event.error = "complete", None
    failed_event(session, age=8, linked=False)
    session.commit()
    app = create_app(settings=settings, session_factory=session_factory)
    body = {"selections": selection(event), "idempotency_key": "api-stale",
            "mode": "recent_stale"}
    with TestClient(app) as client:
        assert client.get(f"{PREFIX}/preview").json()["total_eligible"] == 0
        response = client.get(f"{PREFIX}/preview", params={"mode": "recent_stale"})
        assert response.status_code == 200
        preview = response.json()
        assert preview["mode"] == "recent_stale" and preview["lookback_days"] == 7
        assert preview["total_eligible"] == 1
        assert preview["candidates"][0]["event_id"] == event.id
        assert preview["candidates"][0]["related_securities"] == []
        assert preview["candidates"][0]["news_published_at"] is not None
        response = client.post(f"{PREFIX}/batches", json=body)
        assert response.status_code == 202
        payload = response.json()
        assert payload["status"] == "pending_model" and payload["mode"] == "recent_stale"
        assert payload["lookback_days"] == 7 and payload["window_start"] < payload["window_end"]
        assert payload["items"][0]["attempts"] == 0
        assert payload["items"][0]["original_state"]["status"] == "complete"
        repeated = client.post(f"{PREFIX}/batches", json=body).json()
        assert repeated["id"] == payload["id"] and repeated["window_end"] == payload["window_end"]
        assert client.post(f"{PREFIX}/batches", json={**body, "mode": "failed"}).status_code == 409
        assert client.get(f"{PREFIX}/batches/{payload['id']}").json()["mode"] == "recent_stale"
        assert client.get(f"{PREFIX}/batches").json()["items"][0]["mode"] == "recent_stale"
    session.expire_all()
    assert event.status == "complete" and event.analysis_stale and event.analysis_attempts == 3


def test_recent_pending_recovers_unlinked_news_and_excludes_old_or_processed(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    from .test_analysis import add_pending_event

    pending = add_pending_event(session)
    old = failed_event(session, age=10, linked=False)
    old.status = "pending"
    failed_event(session)
    session.commit()
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, settings,
                                      analyzer=EventAnalyzer(settings, completion=completion))
    with TestClient(create_app(settings, session_factory, coordinator)) as client:
        preview = client.get(f"{PREFIX}/preview", params={"mode": "recent_pending"}).json()
        assert [row["event_id"] for row in preview["candidates"]] == [pending.id]
        response = client.post(f"{PREFIX}/batches", json={
            "mode": "recent_pending", "selections": selection(pending),
            "idempotency_key": "recent-unlinked",
        })
        assert response.status_code == 202
        coordinator._recovery_future.result(10)
        result = client.get(f"{PREFIX}/batches/{response.json()['id']}").json()
        assert result["counts"]["completed"] == 1
        assert client.get(f"{PREFIX}/preview", params={"mode": "recent_pending"}).json()[
            "total_eligible"] == 0


def test_one_click_recovery_is_bounded_and_replays_the_original_selection(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    from .test_analysis import add_pending_event

    favored = add_pending_event(session)
    favored.title = "AAPL new disclosure"
    other = failed_event(session, age=0, linked=False)
    other.status, other.title, other.analysis_stale = "pending", "Unrelated news", False
    session.commit()
    settings = settings.model_copy(update={"research_refresh_enabled": False})
    coordinator = PipelineCoordinator(session_factory, settings,
                                      analyzer=EventAnalyzer(settings, completion=completion))
    endpoint = f"{PREFIX}/batches"
    body = {"mode": "recent_pending", "max_events": 1, "idempotency_key": "recover-once"}
    with TestClient(create_app(settings, session_factory, coordinator)) as client:
        assert "一键恢复近期待分析事件" in client.get("/status").text
        first = client.post(endpoint, json=body)
        assert first.status_code == 202
        assert [row["event_id"] for row in first.json()["items"]] == [favored.id]
        coordinator._recovery_future.result(10)
        replay = client.post(endpoint, json=body).json()
        assert replay["id"] == first.json()["id"] and replay["counts"]["completed"] == 1
        assert client.post(endpoint, json={**body, "max_events": 2}).status_code == 409
        second = client.post(endpoint, json={**body, "idempotency_key": "recover-next"}).json()
        assert [row["event_id"] for row in second["items"]] == [other.id]
        coordinator._recovery_future.result(10)
        empty = client.post(endpoint, json={**body, "idempotency_key": "recover-empty"})
        assert empty.status_code == 409 and "没有待分析事件" in empty.json()["detail"]
        assert len(client.get(endpoint).json()["items"]) == 2
