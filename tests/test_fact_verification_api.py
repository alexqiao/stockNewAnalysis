from __future__ import annotations

from datetime import timedelta
from typing import Any, cast

import pytest
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.decision_models import EventTimingRevision
from trade_news_analysis.models import Event
from trade_news_analysis.services.coordinator import PipelineBusyError

from . import test_decisions_api as fixtures
from .test_fact_verification import NOW, PUBLISHED, QUOTE, URL, event_with_article

decisions_client = fixtures.decisions_client


@pytest.fixture(autouse=True)
def fixed_news_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from trade_news_analysis.services import analysis_window

    monkeypatch.setattr(analysis_window, "utc_now", lambda: NOW)


def test_verification_queue_prefills_without_confirming_on_read(
    decisions_client: TestClient, session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        event = event_with_article(session, "api-local-evidence")
        event_id = event.id
        security_id = event.impacts[0].security_id
    response = decisions_client.get("/api/v1/research/verification")
    assert response.status_code == 200
    item = next(row for row in response.json()["items"] if row["event_id"] == event_id)
    assert item["status"] == "review_required"
    assert item["proposal"]["document_id"] == "0000320193-26-000001"
    assert item["proposal"]["first_disclosed_at"] == PUBLISHED.isoformat()
    for url in (f"/events/{event_id}", f"/research?security_id={security_id}"):
        page = BeautifulSoup(decisions_client.get(url).text, "html.parser")
        form = page.select_one(f'[data-fact-review="{event_id}"] form')
        assert form is not None
        quote = form.select_one('[name="source_quote"]')
        version = form.select_one('[name="expected_evidence_version"]')
        confirmation = form.select_one('[data-original-fact-confirmed]')
        assert quote is not None and quote.text == QUOTE
        assert version is not None and version["value"] == "0"
        assert confirmation is not None and confirmation["required"] == ""
    refreshed = decisions_client.post("/api/v1/research/verification/refresh", json={})
    assert refreshed.status_code == 200
    assert refreshed.json()["verified_event_ids"] == []
    with session_factory() as session:
        saved = session.get(Event, event_id)
        assert saved is not None and saved.fact_time_verified is False
        assert session.scalar(select(func.count(EventTimingRevision.id))) == 0


@pytest.mark.parametrize("worker", ["available", "busy", "busy_auto", "no_model"])
def test_confirmed_fact_persists_invalidates_and_explains_reanalysis(
    decisions_client: TestClient, session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch, worker: str,
) -> None:
    with session_factory() as session:
        event = event_with_article(session, f"api-confirm-{worker}")
        event_id = event.id
    state = cast(Any, decisions_client.app).state
    if worker != "no_model":
        monkeypatch.setattr(state.settings, "llm_api_key", SecretStr("fixture-key"))
    if worker == "busy_auto":
        monkeypatch.setattr(state.settings, "scheduler_enabled", True)
        monkeypatch.setattr(state.settings, "auto_analyze", True)
    queued: list[int] = []

    def submit(event_id: int) -> None:
        if worker.startswith("busy"):
            raise PipelineBusyError("已有任务")
        queued.append(event_id)

    monkeypatch.setattr(state.coordinator, "submit_analysis", submit)
    endpoint = f"/api/v1/research/events/{event_id}/timing"
    payload = {
        "first_disclosed_at": PUBLISHED.isoformat(), "source_url": URL,
        "financial_period": "2026-09-30", "source_quote": QUOTE,
        "document_id": "0000320193-26-000001", "note": "已核对原文首次披露",
        "expected_evidence_version": 0,
    }
    result = decisions_client.put(endpoint, json=payload)
    assert result.status_code == 200, result.text
    assert result.json()["reanalysis"]["status"] == {
        "available": "queued", "busy": "pending", "busy_auto": "pending",
        "no_model": "model_unavailable",
    }[worker]
    assert queued == ([event_id] if worker == "available" else [])
    assert result.json()["reanalysis"]["automatic"] is False
    assert result.json()["reanalysis"]["queued_event_ids"] == queued
    if worker.startswith("busy"):
        assert "尚未排队" in result.json()["reanalysis"]["message"]
        assert "自动重评" not in result.json()["reanalysis"]["message"]
    with session_factory() as session:
        saved = session.get(Event, event_id)
        assert saved is not None
        assert saved.fact_time_verified is True
        assert saved.analysis_stale is True
        assert not any(impact.is_current for impact in saved.impacts)
        revision = session.scalar(select(EventTimingRevision))
        assert revision is not None
        assert revision.payload["source_quote"] == QUOTE
        assert revision.payload["document_id"] == payload["document_id"]
    assert decisions_client.put(endpoint, json=payload).status_code == 409
    payload["expected_evidence_version"] = result.json()["evidence_version"]
    repeated = decisions_client.put(endpoint, json=payload)
    assert repeated.status_code == 200
    assert repeated.json()["changed"] is False
    assert repeated.json()["reanalysis"]["status"] == "unchanged"
    with session_factory() as session:
        assert session.scalar(select(func.count(EventTimingRevision.id))) == 1


def test_verification_refresh_validates_requested_securities(decisions_client: TestClient) -> None:
    for ids, status in (([], 422), ([-1], 422), ([999999], 404)):
        assert decisions_client.post(
            "/api/v1/research/verification/refresh", json={"security_ids": ids},
        ).status_code == status


def test_verification_refresh_queues_only_recent_members_of_the_confirmed_batch(
    decisions_client: TestClient, session_factory: SessionFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_news_analysis.services import fact_verification

    with session_factory() as session:
        recent_ids = [event_with_article(session, f"batch-{index}").id for index in range(7)]
        old = event_with_article(session, "batch-old")
        old.article_links[0].article.published_at = NOW - timedelta(days=8)
        session.commit()
        old_id = old.id
    event_ids = [*recent_ids, old_id]
    monkeypatch.setattr(fact_verification, "auto_verify_event_timings", lambda *args: {
        "verified_event_ids": event_ids, "invalidated_event_ids": event_ids,
        "review_required_event_ids": [], "conflict_event_ids": [],
    })
    state = cast(Any, decisions_client.app).state
    monkeypatch.setattr(state.settings, "llm_api_key", SecretStr("fixture-key"))
    queued: list[list[int]] = []
    monkeypatch.setattr(state.coordinator, "submit_verified_analyses", queued.append)
    response = decisions_client.post("/api/v1/research/verification/refresh", json={})
    assert response.status_code == 200
    assert response.json()["reanalysis"]["status"] == "queued"
    assert queued == [recent_ids]
    assert response.json()["reanalysis"]["queued_event_ids"] == recent_ids
    assert response.json()["reanalysis"]["skipped_events"] == [
        {"event_id": old_id, "reason": "outside_recent_window"},
    ]
    assert "另有 1 条" in response.json()["reanalysis"]["message"]


def test_historical_fact_confirmation_is_saved_without_claiming_queued_reanalysis(
    decisions_client: TestClient, session_factory: SessionFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with session_factory() as session:
        event = event_with_article(session, "confirmed-history")
        event.article_links[0].article.published_at = NOW - timedelta(days=8)
        session.commit()
        event_id = event.id
    state = cast(Any, decisions_client.app).state
    monkeypatch.setattr(state.settings, "llm_api_key", SecretStr("fixture-key"))
    queued: list[int] = []
    monkeypatch.setattr(state.coordinator, "submit_analysis", queued.append)
    response = decisions_client.put(f"/api/v1/research/events/{event_id}/timing", json={
        "first_disclosed_at": PUBLISHED.isoformat(), "source_url": URL,
        "financial_period": "2026-09-30", "source_quote": QUOTE,
        "document_id": "0000320193-26-000001", "note": "核验历史事实并保留记录",
        "expected_evidence_version": 0,
    })
    assert response.status_code == 200
    result = response.json()["reanalysis"]
    assert result["status"] == "not_queued" and result["queued_event_ids"] == []
    assert result["skipped_events"] == [{"event_id": event_id, "reason": "outside_recent_window"}]
    assert "尚未排队" in result["message"] and queued == []
    with session_factory() as session:
        saved = session.get(Event, event_id)
        assert saved is not None and saved.fact_time_verified and saved.analysis_stale
        assert session.scalar(select(func.count(EventTimingRevision.id))) == 1
