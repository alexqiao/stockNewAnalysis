from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Security
from trade_news_analysis.research_data_models import (
    ResearchCalendarRevision,
    ResearchDisclosure,
    ResearchExpectation,
    ResearchFinancialFact,
)
from trade_news_analysis.services.research_data import get_research_data, research_record_page

from . import test_research_api as api_fixtures

decisions_client = api_fixtures.decisions_client
decision_security = api_fixtures.decision_security
OBSERVED = datetime(2026, 1, 5, 10, tzinfo=UTC)
AS_OF = OBSERVED + timedelta(days=1)


def seed_records(session: Session, security_id: int, count: int) -> None:
    calendars = [ResearchCalendarRevision(
        fingerprint=f"calendar-{security_id}-{index}", event_key=f"earnings-{security_id}",
        revision=index + 1, security_id=security_id, source="manual_official",
        source_url="https://www.sec.gov/calendar", title=f"日历-{index}", event_type="earnings",
        scheduled_date=date(2026, 1, 8), timezone="America/New_York", status="confirmed",
        observed_at=OBSERVED + timedelta(seconds=index), available_at=OBSERVED,
        details={"financial_period": "2025Q4"},
    ) for index in range(count)]
    session.add_all(calendars)
    session.flush()
    for index, calendar in enumerate(calendars):
        common: dict[str, Any] = {
            "security_id": security_id, "source": "manual_official",
            "source_url": "https://www.sec.gov/facts",
            "observed_at": OBSERVED + timedelta(seconds=index), "available_at": OBSERVED,
        }
        session.add_all([
            ResearchFinancialFact(
                fingerprint=f"fact-{security_id}-{index}", concept="Revenue", value=index,
                unit="USD", period_end=date(2025, 12, 31), accession="same-report", **common,
            ),
            ResearchDisclosure(
                fingerprint=f"disclosure-{security_id}-{index}", title=f"披露-{index}",
                excerpt="原始披露", **common,
            ),
            ResearchExpectation(
                fingerprint=f"expectation-{security_id}-{index}",
                event_key=calendar.event_key, calendar_revision_id=calendar.id, metric="revenue",
                financial_period="2025Q4", value=index, unit="USD", **common,
            ),
        ])
    session.commit()


@pytest.mark.parametrize("count", [10, 1000])
def test_summary_is_bounded_and_full_data_keeps_all_history(session: Session, count: int) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    seed_records(session, security.id, count)
    summary = get_research_data(session, security.id, AS_OF, summary=True)
    assert len(summary["financial_facts"]) == min(count, 24)
    assert len(summary["disclosures"]) == min(count, 12)
    assert len(summary["expectations"]) == min(count, 20)
    assert summary["calendar_revisions"] == []
    assert len(summary["calendar"]) == 1
    assert summary["calendar"][0]["revision"] == count
    assert summary["record_counts"] == {
        "financial_facts": count, "disclosures": count, "expectations": count,
        "calendar_revisions": count, "calendar": 1,
    }
    full = get_research_data(session, security.id, AS_OF)
    assert "record_counts" not in full
    assert all(len(full[kind]) == count for kind in (
        "financial_facts", "disclosures", "expectations", "calendar_revisions",
    ))
    assert full["calendar"] == summary["calendar"]


@pytest.mark.parametrize("kind", [
    "financial_facts", "disclosures", "calendar_revisions", "expectations",
])
def test_record_pages_cover_history_once_at_fixed_observation_time(
    session: Session, kind: str,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    other = session.scalar(select(Security).where(Security.symbol == "MSFT"))
    assert security is not None and other is not None
    seed_records(session, security.id, 45)
    seed_records(session, other.id, 3)
    pages = []
    cursor = None
    while True:
        page = research_record_page(session, security.id, kind, now=AS_OF, before_id=cursor)
        pages.append(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    ids = [item["id"] for page in pages for item in page["items"]]
    assert [len(page["items"]) for page in pages] == [20, 20, 5]
    assert ids == sorted(set(ids), reverse=True)
    assert all(page["total"] == 45 for page in pages)
    assert all(page["as_of"] == AS_OF.isoformat() for page in pages)
    assert all(item["security_id"] == security.id for page in pages for item in page["items"])


def test_calendar_pages_filter_latest_versions_before_cursor_and_as_of(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    seed_records(session, security.id, 30)
    historical = research_record_page(
        session, security.id, "calendar", now=OBSERVED + timedelta(seconds=10), limit=1,
    )
    assert historical["total"] == 1
    assert historical["items"][0]["revision"] == 11
    assert historical["next_cursor"] is None
    latest = research_record_page(session, security.id, "calendar", now=AS_OF)
    assert latest["items"][0]["revision"] == 30
    older_cursor = research_record_page(
        session, security.id, "calendar", now=AS_OF, before_id=latest["items"][0]["id"],
    )
    assert older_cursor["items"] == []
    assert older_cursor["total"] == 1


def test_summary_calendar_coverage_uses_records_outside_display_limit(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    seed_records(session, security.id, 1)
    company = session.scalar(select(ResearchCalendarRevision).where(
        ResearchCalendarRevision.security_id == security.id,
    ))
    assert company is not None
    company.scheduled_date = date(2026, 3, 1)
    session.add_all([
        ResearchCalendarRevision(
            fingerprint=f"macro-{index}", event_key=f"macro-{index}", revision=1,
            security_id=None, source="manual_official", source_url="https://www.bls.gov/",
            title=f"宏观-{index}", event_type="macro", scheduled_date=date(2026, 1, 7),
            timezone="America/New_York", status="confirmed", observed_at=OBSERVED,
            available_at=OBSERVED, details={},
        ) for index in range(21)
    ])
    session.commit()
    summary = get_research_data(session, security.id, AS_OF, summary=True)
    assert len(summary["calendar"]) == 20
    assert all(row["security_id"] is None for row in summary["calendar"])
    assert summary["record_counts"]["calendar"] == 22
    assert not any(gap["source"] == "company_calendar" for gap in summary["coverage_gaps"])
    full = research_record_page(session, security.id, "calendar", now=AS_OF, limit=100)
    assert any(row["security_id"] == security.id for row in full["items"])


def test_records_api_validates_limits_scope_and_as_of(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory,
) -> None:
    security_id = decision_security[0]
    with session_factory() as session:
        seed_records(session, security_id, 25)
    url = f"/api/v1/research/securities/{security_id}/records"
    response = decisions_client.get(
        url, params={"kind": "financial_facts", "as_of": AS_OF.isoformat()},
    )
    assert response.status_code == 200
    page = response.json()
    assert len(page["items"]) == 20
    assert page["total"] == 25
    next_page = decisions_client.get(url, params={
        "kind": "financial_facts", "as_of": page["as_of"], "before_id": page["next_cursor"],
    })
    assert next_page.status_code == 200
    assert len(next_page.json()["items"]) == 5
    for params in ({"kind": "unknown"}, {"kind": "financial_facts", "limit": 101},
                   {"kind": "financial_facts", "before_id": 0},
                   {"kind": "financial_facts", "as_of": "2026-01-06T00:00:00"}):
        assert decisions_client.get(url, params=params).status_code == 422
    assert decisions_client.get(
        "/api/v1/research/securities/999999/records", params={"kind": "financial_facts"},
    ).status_code == 404


def test_webpage_uses_summary_and_compatible_detail_stays_complete(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory,
) -> None:
    security_id = decision_security[0]
    with session_factory() as session:
        seed_records(session, security_id, 45)
    url = f"/api/v1/research/securities/{security_id}"
    full = decisions_client.get(url)
    assert full.status_code == 200
    assert len(full.json()["data"]["financial_facts"]) == 45
    summary = decisions_client.get(url, params={"summary": "true"})
    assert summary.status_code == 200
    assert len(summary.json()["data"]["financial_facts"]) == 24
    html = decisions_client.get("/research", params={"security_id": security_id})
    assert html.status_code == 200
    assert html.text.count('data-research-records="calendar_revisions"') == 1
    assert "日历-0" not in html.text
    assert "日历-44" in html.text


@pytest.mark.parametrize("count", [10, 1000])
def test_large_history_keeps_api_summary_and_initial_page_bounded(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory, count: int,
) -> None:
    security_id = decision_security[0]
    with session_factory() as session:
        seed_records(session, security_id, count)
    summary = decisions_client.get(
        f"/api/v1/research/securities/{security_id}", params={"summary": "true"},
    )
    assert summary.status_code == 200
    payload = summary.json()
    assert len(payload["data"]["financial_facts"]) <= 24
    assert len(payload["data"]["disclosures"]) <= 12
    assert len(payload["data"]["expectations"]) <= 20
    assert payload["data"]["calendar_revisions"] == []
    assert len(payload["financial_analysis"]["metrics"]) <= 24
    assert len(payload["financial_analysis"]["surprises"]) <= 20
    assert len(summary.content) < 100_000
    page = decisions_client.get("/research", params={"security_id": security_id})
    assert page.status_code == 200
    assert len(page.content) < 150_000
    assert page.text.count('data-research-records="financial_facts"') == 1
