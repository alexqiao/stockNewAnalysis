from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import exchange_calendars as xcals
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.risk_models import ActionDecisionSnapshot
from trade_news_analysis.services import review_deadlines
from trade_news_analysis.services.market_research import utc
from trade_news_analysis.services.research_cycle import capture_research_state
from trade_news_analysis.services.research_workflow import (
    claim_page,
    list_claims,
    list_tasks,
    read_action_plan,
    sync_action_tasks,
    sync_x_claims,
    update_claim,
    update_task,
)
from trade_news_analysis.workflow_models import XClaim

from .test_research_workflow import generic_plan, saved_post, security_id

NOW = datetime(2026, 10, 14, 12, tzinfo=UTC)


def bounded_calendar(monkeypatch: pytest.MonkeyPatch, end: str = "2026-10-30") -> None:
    calendar = xcals.get_calendar("XNYS", start="2026-09-01", end=end)
    monkeypatch.setattr(review_deadlines, "calendar_for_market", lambda market: calendar)


def test_deadline_requires_every_requested_session_and_preserves_weekends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    result = review_deadlines.exchange_deadline(NOW, 20, "US")
    assert result.due_at is None and result.status == "calendar_unavailable"
    assert "2026-10-30" in result.note
    friday = datetime(2026, 10, 16, 12, tzinfo=UTC)
    assert review_deadlines.exchange_deadline(friday, 1, "US").due_at == datetime(
        2026, 10, 19, 20, tzinfo=UTC,
    )
    assert review_deadlines.exchange_deadline(NOW - timedelta(days=100), 1, "US").due_at is None


def test_calendar_failure_does_not_mask_unexpected_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(market: str) -> Any:
        raise ValueError("unexpected calendar bug")

    monkeypatch.setattr(review_deadlines, "calendar_for_market", broken)
    with pytest.raises(ValueError, match="unexpected calendar bug"):
        review_deadlines.exchange_deadline(NOW, 5, "US")


def test_shanghai_long_term_deadline_stops_at_confirmed_year_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calendar = xcals.get_calendar("XSHG", start="2026-09-01", end="2026-12-31")
    monkeypatch.setattr(review_deadlines, "calendar_for_market", lambda market: calendar)
    result = review_deadlines.exchange_deadline(NOW, 60, "A")
    assert result.due_at is None and result.status == "calendar_unavailable"
    assert "2026-12-31" in result.note


def test_multimarket_claim_does_not_guess_deadline_from_available_market(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short = xcals.get_calendar("XNYS", start="2026-09-01", end="2026-10-30")
    long = xcals.get_calendar("XNYS", start="2026-09-01", end="2027-03-31")
    monkeypatch.setattr(review_deadlines, "calendar_for_market",
                        lambda market: short if market == "A" else long)
    result = review_deadlines.claim_deadline(NOW, 60, {"US", "A"})
    assert result.status == "calendar_unavailable" and result.due_at is None
    assert "A" in result.note


def test_unknown_task_deadline_can_be_read_reviewed_and_recovered_without_sliding(
    session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    identifier = security_id(session)
    plan = generic_plan()
    first = sync_action_tasks(session, identifier, 20, plan, NOW)
    task = first["tasks"][0]
    assert first["deadline_unavailable"] == 1
    assert task["review_due_at"] is None
    assert task["review_deadline_status"] == "calendar_unavailable"
    update_task(session, task["id"], status="done", note="已核对报价", now=NOW)
    session.commit()
    assert list_tasks(session, now=NOW)[0]["status"] == "done"
    assert read_action_plan(session, identifier, 20, plan, NOW)["tasks"][0]["status"] == "done"
    assert not session.new and not session.dirty
    bounded_calendar(monkeypatch, "2027-03-31")
    recovered = sync_action_tasks(session, identifier, 20, plan, NOW + timedelta(days=40))
    result = recovered["tasks"][0]
    assert recovered["deadline_unavailable"] == 0
    expected = review_deadlines.exchange_deadline(NOW, 20, "US").due_at
    assert expected is not None
    assert datetime.fromisoformat(result["review_due_at"]) == expected
    assert result["status"] == "expired"
    assert [item["reason"] for item in result["history"]][-2:] == [
        "calendar_recovered", "deadline",
    ]


def test_manual_task_deadline_survives_calendar_recovery(
    session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    identifier = security_id(session)
    task = sync_action_tasks(session, identifier, 20, generic_plan(), NOW)["tasks"][0]
    manual = NOW + timedelta(days=80)
    result = update_task(session, task["id"], status="pending", note="等待已确认公告",
                         review_due_at=manual, now=NOW)
    assert result["review_deadline_status"] == "ready"
    bounded_calendar(monkeypatch, "2027-03-31")
    synced = sync_action_tasks(session, identifier, 20, generic_plan(), NOW + timedelta(days=1))
    assert datetime.fromisoformat(synced["tasks"][0]["review_due_at"]) == manual


def test_unavailable_claim_does_not_block_other_claims_or_scoped_action_capture(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    saved_post(session, published_at=NOW, screening={
        "classification": "fact", "factual_claims": ["Long contract"],
        "entities": ["AAPL"], "horizon": "long_term",
    })
    saved_post(session, post_id="1990000000000000001", published_at=NOW,
               screening={"classification": "fact", "factual_claims": ["Short contract"],
                          "entities": ["AAPL"], "horizon": "1d"})
    result = sync_x_claims(session, NOW)
    assert result["created"] == 2 and result["deadline_unavailable"] == 1
    assert result["deadline_diagnostics"][0]["code"] == "calendar_unavailable"
    items = {item["claim_text"]: item for item in list_claims(session, now=NOW)}
    assert items["Long contract"]["review_due_at"] is None
    assert items["Short contract"]["review_due_at"] is not None
    assert len(claim_page(session, status="pending", now=NOW)["items"]) == 2
    monkeypatch.setattr("trade_news_analysis.services.research_workflow._now", lambda now: NOW)
    captured = capture_research_state(session, settings, [security_id(session)])
    assert captured["snapshots"] == 3
    assert len(session.scalars(select(ActionDecisionSnapshot)).all()) == 3


def test_claim_deadline_recovery_expires_from_original_publication(
    session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    saved_post(session, published_at=NOW, screening={
        "classification": "fact", "factual_claims": ["Contract"],
        "entities": ["AAPL"], "horizon": "long_term",
    })
    sync_x_claims(session, NOW)
    bounded_calendar(monkeypatch, "2027-03-31")
    result = sync_x_claims(session, NOW + timedelta(days=120))
    assert result["expired"] == 1 and result["deadline_unavailable"] == 0
    claim = session.scalar(select(XClaim))
    assert claim is not None and claim.status == "expired"
    assert claim.review_due_at is not None
    assert utc(claim.review_due_at) == review_deadlines.claim_deadline(NOW, 60, {"US"}).due_at


def test_manual_claim_deadline_survives_rescreening_and_calendar_recovery(
    session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bounded_calendar(monkeypatch)
    post = saved_post(session, published_at=NOW, screening={
        "classification": "fact", "factual_claims": ["Contract"],
        "entities": ["AAPL"], "horizon": "long_term",
    })
    sync_x_claims(session, NOW)
    claim = session.scalar(select(XClaim))
    assert claim is not None
    unknown = update_claim(session, claim.id, status="pending", note="等待官方资料", now=NOW)
    assert unknown["review_due_at"] is None
    manual = NOW + timedelta(days=90)
    update_claim(session, claim.id, status="pending", note="等待已确认安排",
                 review_due_at=manual, now=NOW)
    post.text += " updated"
    bounded_calendar(monkeypatch, "2027-03-31")
    result = sync_x_claims(session, NOW + timedelta(days=1))
    assert result["deadline_unavailable"] == 0
    assert claim.review_due_at == manual and claim.review_due_manual


def test_claim_without_text_does_not_request_calendar(
    session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_post(session, published_at=NOW, screening={"entities": ["AAPL"], "horizon": "long_term"})

    def unexpected(*args: Any) -> Any:
        raise AssertionError("empty claims must not request deadlines")

    monkeypatch.setattr(review_deadlines, "calendar_for_market", unexpected)
    assert sync_x_claims(session, NOW)["created"] == 0
