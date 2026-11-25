from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.decision_models import EventTimingRevision
from trade_news_analysis.models import Article, Event, EventArticle
from trade_news_analysis.services.fact_verification import (
    assess_event_timing,
    confirm_event_timing,
    confirmed_discovery,
    revoke_conflicting_fact_timing,
)
from trade_news_analysis.services.ingestion import IngestionService
from trade_news_analysis.services.normalization import NormalizedArticle


def article() -> NormalizedArticle:
    return NormalizedArticle(
        source="Example Wire", title="公司公告签订供货合同",
        summary="甲公司于 10 月 28 日签订金额为 10 亿元的供货合同。",
        url="https://example.com/report", published_at=datetime(2026, 10, 28, 8, tzinfo=UTC),
    )


@pytest.mark.parametrize("status", ["complete", "partial", "error", "pending"])
def test_same_publisher_repeat_is_saved_without_invalidating_analysis(
    session_factory: SessionFactory, settings: Settings, status: str,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    repeated = replace(first, url="https://example.com/reprint", summary=f"  {first.summary}\n")
    with session_factory() as session:
        _, event_id = service._persist_article(session, first)
        event = session.get(Event, event_id)
        assert event is not None
        event.status = status
        session.commit()
        assert len(event.article_links) == 1

        assert service._persist_article(session, repeated) == (True, None)
        session.flush()

        assert event.status == status
        assert event.evidence_version == 0
        assert event.analysis_stale is False
        assert len(event.article_links) == 2
        assert session.scalar(select(func.count()).select_from(EventArticle)) == 2


def test_same_url_formatting_change_preserves_analysis_and_original_text(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    formatted = replace(first, title=f"  {first.title}\n", summary=first.summary.replace(" ", "  "))
    with session_factory() as session:
        _, event_id = service._persist_article(session, first)
        event = session.get(Event, event_id)
        assert event is not None
        event.status = "complete"
        session.commit()

        assert service._persist_article(session, formatted) == (False, None)
        session.flush()

        assert event.status == "complete"
        assert event.evidence_version == 0
        assert session.scalar(select(Article.summary)) == first.summary


def confirmed_event(
    session: Session, service: IngestionService, first: NormalizedArticle,
) -> Event:
    _, event_id = service._persist_article(session, first)
    event = session.get(Event, event_id)
    assert event is not None and first.published_at is not None
    event.observed_demand = first.summary
    event.demand_status = "observed"
    event.raw_response = json.dumps({
        "canonical_title": first.title, "observed_demand": first.summary,
        "demand_status": "observed", "evidence": [first.summary],
    })
    session.flush()
    confirm_event_timing(
        session, event.id, first_disclosed_at=first.published_at,
        source_url=first.url, source_quote=first.summary, note="已核对原始合同披露",
        now=first.published_at + timedelta(days=1),
    )
    event.status, event.analysis_stale = "complete", False
    event.analysis_stale_reason = None
    event.analyzed_evidence_version = event.evidence_version
    session.commit()
    assert assess_event_timing(session, event.id)["status"] == "verified"
    assert confirmed_discovery(session, event) == event.raw_response
    return event


def test_formatting_change_keeps_real_manual_confirmation_valid(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    service = IngestionService(session_factory, settings)
    first = replace(article(), raw_data={"summary": article().summary})
    formatted = replace(
        first, title=f"  {first.title}\n", summary=first.summary.replace(" ", "  "),
        raw_data={"summary": f"\n{first.summary}\n"},
    )
    with session_factory() as session:
        event = confirmed_event(session, service, first)
        version = event.evidence_version
        raw = confirmed_discovery(session, event)

        assert service._persist_article(session, formatted) == (False, None)
        session.commit()

        saved = session.scalar(select(Article))
        assert saved is not None
        assert (saved.title, saved.summary, saved.raw_data) == (
            first.title, first.summary, first.raw_data,
        )
        assert event.status == "complete" and event.evidence_version == version
        assert event.fact_time_verified
        assert assess_event_timing(session, event.id)["status"] == "verified"
        assert confirmed_discovery(session, event) == raw
        assert not revoke_conflicting_fact_timing(session, event.id, require_discovery=True)
        assert session.scalar(select(func.count()).select_from(EventTimingRevision)) == 1


def test_repeat_link_explicitly_invalidates_manually_confirmed_event(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    repeated = replace(first, url="https://example.com/reprint")
    with session_factory() as session:
        event = confirmed_event(session, service, first)
        version = event.evidence_version
        revision = session.scalar(select(EventTimingRevision))
        assert revision is not None
        reviewed_payload = dict(revision.payload)

        assert service._persist_article(session, repeated) == (True, event.id)
        session.commit()

        assert event.status == "stale" and event.analysis_stale
        assert event.evidence_version == version + 1
        assert event.analysis_stale_reason == "事件新增报道"
        assert len(event.article_links) == 2
        assert assess_event_timing(session, event.id)["status"] == "conflict"
        assert confirmed_discovery(session, event) is None
        assert revoke_conflicting_fact_timing(session, event.id, require_discovery=True)
        assert not event.fact_time_verified
        assert revision.payload == reviewed_payload


@pytest.mark.parametrize("change", ["amount", "date", "subject", "denial", "correction"])
@pytest.mark.parametrize("same_url", [True, False])
def test_material_text_changes_still_invalidate(
    session_factory: SessionFactory, settings: Settings, change: str, same_url: bool,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    summaries = {
        "amount": first.summary.replace("10 亿元", "20 亿元"),
        "date": first.summary.replace("28 日", "29 日"),
        "subject": first.summary.replace("甲公司", "乙公司"),
        "denial": "甲公司否认已签订供货合同。",
        "correction": "更正：甲公司披露的合同金额有误，合同尚未生效。",
    }
    changed = replace(
        first, summary=summaries[change],
        url=first.url if same_url else "https://example.com/update",
    )
    with session_factory() as session:
        _, event_id = service._persist_article(session, first)
        event = session.get(Event, event_id)
        assert event is not None
        event.status = "complete"
        session.commit()

        service._persist_article(session, changed)

        assert event.status == "stale"
        assert event.evidence_version == 1


@pytest.mark.parametrize("same_url", [True, False])
@pytest.mark.parametrize("change", ["source", "publication"])
def test_new_source_or_publication_time_still_invalidates(
    session_factory: SessionFactory, settings: Settings, same_url: bool, change: str,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    assert first.published_at is not None
    changed = replace(
        first,
        url=first.url if same_url else "https://example.com/update",
        source="Company announcement" if change == "source" else first.source,
        published_at=(
            first.published_at + timedelta(hours=1)
            if change == "publication" else first.published_at
        ),
    )
    with session_factory() as session:
        _, event_id = service._persist_article(session, first)
        event = session.get(Event, event_id)
        assert event is not None
        event.status = "complete"
        session.commit()

        service._persist_article(session, changed)
        session.flush()

        assert event.status == "stale"
        assert event.evidence_version == 1
        saved = session.scalar(select(Article).where(Article.fingerprint == changed.fingerprint))
        assert saved is not None and saved.source == changed.source
        assert saved.published_at is not None and changed.published_at is not None
        assert saved.published_at.replace(tzinfo=UTC) == changed.published_at


@pytest.mark.parametrize("uncertainty", ["missing_time", "missing_summary", "new_original"])
def test_uncertain_repeats_and_new_original_evidence_are_not_suppressed(
    session_factory: SessionFactory, settings: Settings, uncertainty: str,
) -> None:
    service = IngestionService(session_factory, settings)
    first = article()
    if uncertainty == "missing_time":
        first = replace(first, published_at=None)
    elif uncertainty == "missing_summary":
        first = replace(first, summary="")
    else:
        first = replace(first, source="Company announcement")
    repeated = replace(first, url="https://example.com/second-document")
    with session_factory() as session:
        _, event_id = service._persist_article(session, first)
        event = session.get(Event, event_id)
        assert event is not None
        event.status = "complete"
        session.commit()

        service._persist_article(session, repeated)

        assert event.status == "stale"
        assert event.evidence_version == 1
