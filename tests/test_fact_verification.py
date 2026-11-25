from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.decision_models import EventTimingRevision
from trade_news_analysis.models import Article, Event, EventArticle, EventSecurityImpact, Security
from trade_news_analysis.research_data_models import ResearchDisclosure
from trade_news_analysis.services.analysis_versions import invalidate_event_analysis
from trade_news_analysis.services.fact_verification import (
    FactTimingConflict,
    assess_event_timing,
    auto_verify_event_timings,
    confirm_event_timing,
    confirmed_discovery,
    confirmed_fact_text,
    list_fact_verification_queue,
    revoke_conflicting_fact_timing,
)

NOW = datetime(2026, 10, 22, 12, tzinfo=UTC)
PUBLISHED = NOW - timedelta(days=3)
URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/results.htm"
QUOTE = "The company announced a new contract with delivery in the fourth quarter."


def event_with_article(
    session: Session, key: str, *, url: str = URL, source: str = "SEC EDGAR",
    raw: dict[str, Any] | None = None, period: str | None = "2026-09-30",
    fact: str = "公司宣布新的第四季度交付合同", security_symbol: str = "AAPL",
) -> Event:
    article = Article(
        fingerprint=key, canonical_url=url, source=source, title=f"Disclosure {key}",
        summary=QUOTE, published_at=PUBLISHED, fetched_at=NOW, story_cluster_id=key,
        raw_data=raw if raw is not None else {
            "accessionNumber": "0000320193-26-000001", "reportDate": "2026-09-30",
            "acceptanceDateTime": PUBLISHED.isoformat(), "document_loaded": True,
        },
    )
    event = Event(event_key=key, title=f"Event {key}", status="complete", occurred_at=PUBLISHED,
                  observed_demand=fact, demand_status="observed", financial_period=period)
    session.add_all([event, article])
    session.flush()
    security = session.scalar(select(Security).where(Security.symbol == security_symbol))
    assert security is not None
    session.add(EventArticle(event_id=event.id, article_id=article.id))
    session.add(EventSecurityImpact(
        event_id=event.id, security_id=security.id, status="complete", is_current=True,
        opportunity_score=80,
        impacts={str(h): {"direction": "bullish", "confidence": .8, "reason": "合同"}
                 for h in (1, 5, 20)},
    ))
    session.commit()
    return event


def confirm(session: Session, event: Event, **changes: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "first_disclosed_at": PUBLISHED, "source_url": URL, "source_quote": QUOTE,
        "document_id": "0000320193-26-000001", "financial_period": "2026-09-30",
        "note": "已核对原文与此前披露，确认该合同首次发布", "now": NOW,
    }
    fields.update(changes)
    return confirm_event_timing(session, event.id, **fields)


def test_official_metadata_prefills_document_evidence_without_auto_verification(
    session: Session,
) -> None:
    event = event_with_article(session, "official")
    result = assess_event_timing(session, event.id, now=NOW)
    proposal = result["proposal"]
    assert result["status"] == "review_required"
    assert proposal["document_id"] == "0000320193-26-000001"
    assert proposal["financial_period"] == "2026-09-30"
    assert proposal["first_disclosed_at"] == PUBLISHED.isoformat()
    assert proposal["document_published_at"] == PUBLISHED.isoformat()
    assert proposal["source_quote"] == QUOTE
    assert proposal["time_basis"] == "document_publication_only"
    assert not proposal["can_auto_verify"]
    assert not event.fact_time_verified
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 0


def test_media_and_bls_observation_times_do_not_become_fact_release_times(
    session: Session,
) -> None:
    media = event_with_article(session, "media", url="https://example.com/report", source="Reuters")
    bls = event_with_article(
        session, "bls", url="https://www.bls.gov/news.release/empsit.nr0.htm",
        source="BLS Employment Situation", period="2026-09", raw={
            "reference_year": 2026, "reference_month": 9, "payroll_level_thousands": 150000,
        },
    )
    for event in (media, bls):
        result = assess_event_timing(session, event.id, now=NOW)
        assert result["status"] == "review_required"
        assert result["proposal"]["first_disclosed_at"] is None
    proposal = assess_event_timing(session, bls.id, now=NOW)["proposal"]
    assert proposal["financial_period"] == "2026-09"


def test_related_local_sec_attachment_is_available_in_review(session: Session) -> None:
    event = event_with_article(session, "attachment")
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    session.add(ResearchDisclosure(
        fingerprint="attachment", security_id=security.id, source="sec_attachment",
        source_url=URL.replace("results.htm", "ex99.htm"), title="Results attachment",
        accession="0000320193-26-000001", excerpt="Original results statement",
        content_status="excerpt", published_at=PUBLISHED, available_at=PUBLISHED, observed_at=NOW,
    ))
    session.flush()
    candidates = assess_event_timing(session, event.id, now=NOW)["candidates"]
    assert any(row["source_kind"] == "research_disclosure"
               and row["source_quote"] == "Original results statement" for row in candidates)
    assert not any(row["can_auto_verify"] for row in candidates)


def test_confirmation_invalidates_old_results_and_is_idempotent(session: Session) -> None:
    event = event_with_article(session, "confirm")
    version = event.evidence_version
    result = confirm(session, event, expected_evidence_version=version)
    assert result["changed"] and result["invalidated_event_ids"] == [event.id]
    assert event.fact_time_verified and event.analysis_stale
    assert event.evidence_version == version + 1
    assert not any(impact.is_current for impact in event.impacts)
    revision = session.scalar(select(EventTimingRevision))
    assert revision is not None
    assert revision.payload["source_quote"] == QUOTE
    assert revision.payload["evidence_version_after"] == event.evidence_version
    proposal = assess_event_timing(session, event.id, now=NOW)["proposal"]
    assert proposal["source_url"] == URL and proposal["source_quote"] == QUOTE
    assert proposal["time_basis"] == "recorded_confirmation"
    repeated = confirm(session, event, expected_evidence_version=event.evidence_version)
    assert not repeated["changed"]
    assert repeated["revision_id"] == revision.id
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 1
    session.rollback()
    session.refresh(event)
    assert not event.fact_time_verified  # The service never commits the caller's transaction.


def test_optimistic_conflict_and_later_report_cannot_overwrite_first_release(
    session: Session,
) -> None:
    event = event_with_article(session, "old")
    confirm(session, event, first_disclosed_at=PUBLISHED - timedelta(days=100))
    session.commit()
    with pytest.raises(FactTimingConflict):
        confirm(session, event, expected_evidence_version=0)
    with pytest.raises(ValueError, match="不能用后续报道"):
        confirm(session, event)
    proposal = assess_event_timing(session, event.id, now=NOW)["proposal"]
    assert proposal["first_disclosed_at"] == (PUBLISHED - timedelta(days=100)).isoformat()
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 1


def test_exact_fact_reuses_current_manual_confirmation_and_preserves_old_time(
    session: Session,
) -> None:
    original = event_with_article(session, "original")
    old = PUBLISHED - timedelta(days=100)
    confirm(session, original, first_disclosed_at=old)
    session.commit()
    duplicate = event_with_article(session, "duplicate")
    assessment = assess_event_timing(session, duplicate.id, now=NOW)
    assert assessment["status"] == "auto_ready"
    assert assessment["proposal"]["first_disclosed_at"] == old.isoformat()
    result = auto_verify_event_timings(session, now=NOW)
    assert result["verified_event_ids"] == [duplicate.id]
    assert duplicate.fact_time_verified
    assert duplicate.first_disclosed_at == old
    revision = session.scalar(select(EventTimingRevision).where(
        EventTimingRevision.event_id == duplicate.id,
    ))
    assert revision is not None and revision.payload["inherited_from_event_id"] == original.id


@pytest.mark.parametrize("change", ["fact", "period", "source_version", "source_content"])
def test_different_or_stale_fact_never_inherits_confirmation(session: Session, change: str) -> None:
    original = event_with_article(session, "source")
    confirm(session, original)
    session.commit()
    duplicate = event_with_article(
        session, "different",
        fact="另一项历史订单" if change == "fact" else original.observed_demand,
        period="2025-09-30" if change == "period" else original.financial_period,
    )
    if change == "source_version":
        invalidate_event_analysis(session, [original.id], "官方来源已修订")
    elif change == "source_content":
        original.article_links[0].article.summary = "Corrected original disclosure"
    session.flush()
    assessment = assess_event_timing(session, duplicate.id, now=NOW)
    assert assessment["status"] in {"review_required", "conflict"}
    assert not any(row["can_auto_verify"] for row in assessment["candidates"])


def test_conflicting_manual_times_require_review(session: Session) -> None:
    first = event_with_article(session, "first")
    confirm(session, first)
    second = event_with_article(session, "second")
    confirm(session, second, first_disclosed_at=PUBLISHED - timedelta(days=1))
    duplicate = event_with_article(session, "conflicting")
    assessment = assess_event_timing(session, duplicate.id, now=NOW)
    assert assessment["status"] == "conflict"
    result = auto_verify_event_timings(session, now=NOW)
    assert duplicate.id in result["conflict_event_ids"]
    assert not duplicate.fact_time_verified


def test_automatic_confirmation_is_revoked_when_inherited_evidence_changes(
    session: Session,
) -> None:
    original = event_with_article(session, "revoked-source")
    confirm(session, original)
    session.commit()
    duplicate = event_with_article(session, "revoked-duplicate")
    auto_verify_event_timings(session, now=NOW)
    session.commit()
    # Simulate successful re-analysis, making the duplicate an active candidate again.
    duplicate.status, duplicate.analysis_stale = "complete", False
    duplicate.impacts[0].is_current = True
    invalidate_event_analysis(session, [original.id], "来源修订")
    session.flush()
    result = auto_verify_event_timings(session, now=NOW)
    assert duplicate.id in result["conflict_event_ids"]
    assert duplicate.id in result["invalidated_event_ids"]
    assert not duplicate.fact_time_verified and duplicate.analysis_stale
    assert duplicate.first_disclosed_at is not None


def test_queue_limits_current_active_watchlist_events(session: Session) -> None:
    old = event_with_article(session, "old-queue")
    recent = event_with_article(session, "recent-queue")
    recent.occurred_at = NOW
    session.flush()
    assert [row["event_id"] for row in list_fact_verification_queue(
        session, limit=1, now=NOW,
    )] == [recent.id]
    old.impacts[0].is_current = False
    session.flush()
    ids = [row["event_id"] for row in list_fact_verification_queue(session, now=NOW)]
    assert ids == [recent.id]


def test_auto_reuse_cannot_overwrite_manual_confirmation(session: Session) -> None:
    event = event_with_article(session, "manual-priority")
    confirm(session, event)
    session.commit()
    result = confirm(session, event, actor="automatic", note="自动重复请求")
    assert not result["changed"]
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 1
    revision = session.scalar(select(EventTimingRevision))
    assert revision is not None and revision.payload["actor"] == "manual"


def test_manual_old_fact_period_takes_precedence_over_containing_document_period(
    session: Session,
) -> None:
    event = event_with_article(session, "old-period", period="2025-09-30")
    assert assess_event_timing(session, event.id, now=NOW)["status"] == "conflict"
    confirm(session, event, financial_period="2025-09-30",
            first_disclosed_at=PUBLISHED - timedelta(days=365))
    assessment = assess_event_timing(session, event.id, now=NOW)
    assert assessment["status"] == "verified"
    assert assessment["proposal"]["financial_period"] == "2025-09-30"


@pytest.mark.parametrize("timestamp", [NOW.replace(tzinfo=None), NOW + timedelta(days=1)])
def test_confirmation_requires_known_nonfuture_time(session: Session, timestamp: datetime) -> None:
    event = event_with_article(session, "invalid-time")
    with pytest.raises(ValueError, match="首次披露时间"):
        confirm(session, event, first_disclosed_at=timestamp)
    assert not event.fact_time_verified
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 0


@pytest.mark.parametrize("change", ["fact", "period", "url", "version"])
def test_changed_confirmed_fact_is_revoked_with_original_manual_audit_preserved(
    session: Session, change: str,
) -> None:
    event = event_with_article(session, f"manual-change-{change}")
    confirmation = confirm(session, event)
    session.commit()
    original = session.get(EventTimingRevision, confirmation["revision_id"])
    assert original is not None
    original_payload = dict(original.payload)
    event.status, event.analysis_stale = "complete", False
    event.impacts[0].is_current = True
    if change == "fact":
        event.observed_demand = "公司取消另一笔上年度订单"
    elif change == "period":
        event.financial_period = "2025-09-30"
    elif change == "url":
        event.fact_source_url = URL.replace("results.htm", "another.htm")
    else:
        event.evidence_version += 1
    session.flush()
    assert assess_event_timing(session, event.id, now=NOW)["status"] == "conflict"
    assert confirmed_fact_text(session, event) is None
    result = auto_verify_event_timings(session, now=NOW)
    assert result["invalidated_event_ids"] == [event.id]
    assert not event.fact_time_verified and event.first_disclosed_at is not None
    session.refresh(original)
    assert original.payload == original_payload
    latest = session.scalar(select(EventTimingRevision).where(
        EventTimingRevision.event_id == event.id,
    ).order_by(EventTimingRevision.id.desc()))
    assert latest is not None and latest.payload["action"] == "revoked"
    assert latest.payload["previous_revision_id"] == original.id


def test_reviewed_fact_identity_is_independent_of_model_title_and_summary(session: Session) -> None:
    event = event_with_article(session, "stable-fact")
    confirm(session, event)
    session.commit()
    before = event.observed_demand
    revision = session.scalar(select(EventTimingRevision))
    assert revision is not None
    identity = revision.payload["fact_identity"]
    # The discovery caller uses this snapshot before applying model presentation changes.
    reviewed = confirmed_fact_text(session, event)
    assert reviewed == before
    event.title = "模型重新表述标题"
    event.summary = "模型将相同合同解释得更清楚"
    event.observed_demand = reviewed
    session.flush()
    assert assess_event_timing(session, event.id, now=NOW)["status"] == "verified"
    assert confirmed_fact_text(session, event) == before
    assert revision.payload["fact_identity"] == identity
    assert session.scalar(select(func.count(EventTimingRevision.id))) == 1


def test_pending_queue_is_not_starved_by_newer_verified_events(session: Session) -> None:
    pending = event_with_article(session, "pending-priority")
    verified = event_with_article(session, "verified-newer")
    confirm(session, verified)
    verified.status, verified.analysis_stale = "complete", False
    verified.impacts[0].is_current = True
    verified.occurred_at = NOW
    session.flush()
    queue = list_fact_verification_queue(session, limit=1, now=NOW)
    assert queue[0]["event_id"] == pending.id


def discovery_response(fact: str, *, symbol: str = "AAPL") -> str:
    return json.dumps({
        "canonical_title": "公司公布新合同", "event_type": "contract",
        "observed_demand": fact, "demand_status": "observed", "themes": ["企业软件"],
        "candidates": [{"name": symbol, "symbol": symbol, "market": "US",
                        "supply_chain_role": "合同提供方", "chain_level": 1,
                        "themes": ["企业软件"]}],
        "evidence": [QUOTE], "missing_proof": ["待验证交付"],
    }, ensure_ascii=False)


def test_confirmation_captures_complete_discovery_and_never_mixes_replacement_candidates(
    session: Session,
) -> None:
    event = event_with_article(session, "complete-discovery")
    raw = discovery_response(event.observed_demand)
    event.raw_response = raw
    confirm(session, event)
    session.commit()
    revision = session.scalar(select(EventTimingRevision))
    assert revision is not None and revision.payload["discovery_response"] == raw
    assert confirmed_discovery(session, event) == raw
    assert not revoke_conflicting_fact_timing(session, event.id, require_discovery=True, now=NOW)
    # A later inference cannot replace only the candidates while retaining the old verified fact.
    event.raw_response = discovery_response(event.observed_demand, symbol="MSFT")
    event.title, event.summary = "新的模型标题", "新的模型解释"
    saved = confirmed_discovery(session, event)
    assert saved == raw
    restored = json.loads(saved)
    assert restored["candidates"][0]["symbol"] == "AAPL"
    assert restored["evidence"] == [QUOTE]
    assert restored["observed_demand"] == revision.payload["fact_text"]


@pytest.mark.parametrize("raw", [None, "not json", discovery_response("另一项历史事实")])
def test_missing_invalid_or_different_discovery_is_not_invented(
    session: Session, raw: str | None,
) -> None:
    event = event_with_article(session, "missing-discovery")
    event.raw_response = raw
    confirmation = confirm(session, event)
    session.commit()
    revision = session.get(EventTimingRevision, confirmation["revision_id"])
    assert revision is not None and revision.payload["discovery_response"] is None
    assert confirmed_discovery(session, event) is None
    assert not revoke_conflicting_fact_timing(session, event.id, now=NOW)
    assert revoke_conflicting_fact_timing(session, event.id, require_discovery=True, now=NOW)
    assert not event.fact_time_verified
    audit = session.scalar(select(EventTimingRevision).order_by(EventTimingRevision.id.desc()))
    assert audit is not None
    assert "完整事件分析" in "；".join(audit.payload["conflicts"])
    assert event.first_disclosed_at is not None


def test_source_change_can_revoke_stale_event_outside_current_queue(session: Session) -> None:
    event = event_with_article(session, "stale-discovery")
    event.raw_response = discovery_response(event.observed_demand)
    confirm(session, event)
    session.commit()
    event.article_links[0].article.summary = "The contract was cancelled."
    invalidate_event_analysis(session, [event.id], "官方来源已修订")
    session.commit()
    assert event.status == "stale"
    assert list_fact_verification_queue(session, now=NOW) == []
    before = event.evidence_version
    assert confirmed_discovery(session, event) is None
    assert revoke_conflicting_fact_timing(
        session, event.id, expected_evidence_version=before, require_discovery=True, now=NOW,
    )
    assert event.evidence_version == before + 1 and not event.fact_time_verified
    assert not revoke_conflicting_fact_timing(session, event.id, require_discovery=True, now=NOW)


def test_revoke_respects_expected_evidence_version(session: Session) -> None:
    event = event_with_article(session, "revoke-conflict")
    confirm(session, event)
    with pytest.raises(FactTimingConflict):
        revoke_conflicting_fact_timing(
            session, event.id, expected_evidence_version=0, require_discovery=True, now=NOW,
        )
    assert event.fact_time_verified
