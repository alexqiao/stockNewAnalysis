from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from trade_news_analysis.api import _analysis_refresh_status
from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Article, Event, EventArticle, EventSecurityImpact, Security
from trade_news_analysis.services.analysis_window import NewsWindow

from .test_decisions_api import decisions_client as decisions_client
from .test_research_batch import select_statements


def _window(reason: Any = "recent") -> NewsWindow:
    now = datetime.now(UTC)
    return {"eligible": reason == "recent", "reason": reason,
            "published_at": now.isoformat(), "window_start": (now - timedelta(days=7)).isoformat(),
            "window_end": now.isoformat()}


@pytest.mark.parametrize("status", ["stale", "error", "partial", "pending", "analyzing",
                                    "unavailable"])
def test_configuration_or_retry_time_never_claims_queued_work(
    settings: Settings, status: str,
) -> None:
    settings.scheduler_enabled = settings.auto_analyze = True
    settings.llm_api_key = SecretStr("test-key")
    event = Event(status=status, analysis_stale=status == "stale",
                  analysis_next_retry_at=datetime.now(UTC) + timedelta(hours=1))
    result = _analysis_refresh_status(event, settings, window=_window())
    assert result["automatic"] is False
    assert result["activity"] is None
    assert "未排队" in result["label"]


@pytest.mark.parametrize("status,label", [
    ("queued", "已排队，等待后台重评"), ("running", "后台重评中"),
])
def test_only_real_activity_displays_background_work(
    settings: Settings, status: str, label: str,
) -> None:
    event = Event(status="stale", analysis_stale=True)
    result = _analysis_refresh_status(event, settings, window=_window(), activity={
        "status": status, "kind": "recent_stale", "batch_id": 4,
    })
    assert result["label"] == label
    assert result["automatic"] is True
    assert result["activity"]["batch_id"] == 4


@pytest.mark.parametrize("reason,label", [
    ("outside_recent_window", "超过7天，不自动重评"),
    ("missing_news_time", "报道发布时间未知，暂不重评"),
    ("future_news_time", "报道发布时间在未来，暂不重评"),
    ("no_eligible_source", "无可用于分析的报道，暂不重评"),
])
def test_out_of_scope_news_does_not_inherit_automatic_labels(
    settings: Settings, reason: str, label: str,
) -> None:
    result = _analysis_refresh_status(Event(status="stale", analysis_stale=True), settings,
        window=_window(reason), activity={"status": "queued", "kind": "automatic"})
    assert result["label"] == label
    assert result["eligible"] is result["automatic"] is False


def _event(session: Session, security_id: int, key: str, published: datetime | None) -> int:
    event = Event(event_key=key, title=key, status="stale", analysis_stale=True,
                  occurred_at=datetime.now(UTC) - timedelta(days=60),
                  first_disclosed_at=datetime.now(UTC) - timedelta(days=60))
    article = Article(fingerprint=key, canonical_url=f"https://example.test/{key}",
        source="fixture", title=key, story_cluster_id=key, published_at=published)
    session.add_all([event, article])
    session.flush()
    session.add_all([EventArticle(event_id=event.id, article_id=article.id),
        EventSecurityImpact(event_id=event.id, security_id=security_id,
                            is_current=False, status="complete")])
    session.flush()
    return event.id


@pytest.mark.parametrize("days,reason,eligible", [
    (1, "recent", True), (8, "outside_recent_window", False),
    (None, "missing_news_time", False), (-1, "future_news_time", False),
])
def test_event_security_pages_and_manual_submission_share_publication_window(
    decisions_client: TestClient, session_factory: SessionFactory, monkeypatch: pytest.MonkeyPatch,
    days: int | None, reason: str, eligible: bool,
) -> None:
    with session_factory() as session:
        security_id = session.scalar(select(Security.id).where(Security.symbol == "AAPL"))
        assert security_id is not None
        published = datetime.now(UTC) - timedelta(days=days) if days is not None else None
        event_id = _event(session, security_id, f"window-{days}", published)
        session.commit()
    calls: list[int] = []
    coordinator = decisions_client.app.state.coordinator
    monkeypatch.setattr(coordinator, "submit_analysis", calls.append)
    result = decisions_client.get(f"/api/v1/events/{event_id}").json()["analysis_refresh"]
    assert result["eligible"] is eligible
    assert result["reason"] == reason
    assert result["automatic"] is False
    security = decisions_client.get(f"/api/v1/securities/{security_id}").json()
    assert security["reanalysis_events"][0]["status_label"] == result["label"]
    event_page = decisions_client.get(f"/events/{event_id}").text
    security_page = decisions_client.get(f"/securities/{security_id}").text
    assert result["label"] in event_page and result["label"] in security_page
    assert "待后台自动重评" not in event_page + security_page
    button = event_page.split('id="reanalyze"', 1)[1].split("</button>", 1)[0]
    assert (" disabled" not in button) is eligible
    response = decisions_client.post(f"/api/v1/events/{event_id}/analyses")
    assert response.status_code == (202 if eligible else 422)
    assert calls == ([event_id] if eligible else [])


def test_security_refresh_status_uses_bounded_queries_for_historical_events(
    decisions_client: TestClient, session_factory: SessionFactory,
) -> None:
    counts = []
    with session_factory() as session:
        security_id = session.scalar(select(Security.id).where(Security.symbol == "AAPL"))
        assert security_id is not None
        engine = session.get_bind()
        assert isinstance(engine, Engine)
    created = 0
    for size in (1, 20, 100):
        with session_factory() as session:
            for index in range(created, size):
                _event(session, security_id, f"batch-refresh-{index}",
                       datetime.now(UTC) - timedelta(days=20))
            session.commit()
        created = size
        with select_statements(engine) as statements:
            response = decisions_client.get(f"/api/v1/securities/{security_id}")
        assert response.status_code == 200
        assert len(response.json()["reanalysis_events"]) == size
        assert sum("count(articles.id)" in sql for sql in statements) == 1
        counts.append(len(statements))
    assert len(set(counts)) == 1, counts
    assert counts[0] <= 35, counts
