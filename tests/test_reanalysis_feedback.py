from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.models import Article, Event, EventArticle, EventSecurityImpact, Security
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.analysis_context import build_analysis_context
from trade_news_analysis.services.research_cycle import sync_claims_and_reconcile
from trade_news_analysis.services.research_workflow import list_claims, sync_x_claims, update_claim
from trade_news_analysis.workflow_models import XClaim

from .test_analysis import VALID_EVENT_PAYLOAD, VALID_IMPACT_PAYLOAD
from .test_research_workflow import saved_post, support


def _event(session: Session, index: int) -> Event:
    article = Article(
        fingerprint=f"{index:064x}", canonical_url=f"https://example.com/feedback/{index}",
        source="Wire", title=f"New operating fact {index}", summary="Customers started paying.",
        published_at=datetime.now(UTC), story_cluster_id=f"feedback-{index}",
    )
    event = Event(event_key=f"feedback-{index}", title=article.title, status="pending")
    session.add_all([article, event])
    session.flush()
    session.add(EventArticle(event_id=event.id, article_id=article.id))
    session.commit()
    return event


def _analyze(
    session: Session, settings: Settings, event: Event, theme: str, symbol: str = "AAPL",
) -> None:
    payload: dict[str, Any] = copy.deepcopy(VALID_EVENT_PAYLOAD)
    payload["canonical_title"] = event.title
    payload["themes"] = [theme]
    payload["candidates"] = payload["candidates"][:1]
    payload["candidates"][0].update(
        name="Apple Inc." if symbol == "AAPL" else "Microsoft Corp.",
        symbol=symbol, themes=[theme],
    )

    def completion(_system: str, prompt: str) -> str:
        return json.dumps(
            payload if "canonical_title" in prompt else VALID_IMPACT_PAYLOAD, ensure_ascii=False,
        )

    EventAnalyzer(settings, completion=completion).analyze_event(session, event)
    assert event.status == "complete"


def _security_id(session: Session, symbol: str = "AAPL") -> int:
    identity = session.scalar(select(Security.id).where(Security.symbol == symbol))
    assert identity is not None
    return identity


@pytest.mark.parametrize("basis", ["theme", "event"])
def test_derived_claims_do_not_restart_analysis_over_six_cycles(
    session: Session, settings: Settings, basis: str,
) -> None:
    events = [_event(session, index) for index in range(2)]
    for index, event in enumerate(events):
        saved_post(
            session, post_id=f"feedback-{index}", url=f"https://x.com/example/status/{index}",
            published_at=datetime.now(UTC) - timedelta(hours=1),
            related_event_id=event.id if basis == "event" else None,
            screening={
                "classification": "fact", "factual_claims": [f"Claim {index}"],
                "entities": [], "themes": [f"独立主题{index}"], "horizon": "1w",
            },
        )
    sync_claims_and_reconcile(session)
    session.commit()

    for cycle in range(6):
        index = cycle % 2
        if events[index].status in {"pending", "stale"}:
            _analyze(session, settings, events[index], f"独立主题{index}")
        _, invalidated = sync_claims_and_reconcile(session)
        session.commit()
        assert invalidated == []
        assert events[index].evidence_version == 0
        assert session.scalar(select(func.count(EventSecurityImpact.id))) == min(cycle + 1, 2)
        assert build_analysis_context(session, _security_id(session))["x_review_records"] == []

    claims = list_claims(session, _security_id(session))
    assert len(claims) == 2  # Derived links are still available to the review UI.
    assert all(claim["securities"][0]["match_basis"] == basis for claim in claims)
    assert all(event.status == "complete" for event in events)


def test_entity_precedes_event_and_unchanged_summary_does_not_hide_source_change(
    session: Session, settings: Settings,
) -> None:
    event = _event(session, 0)
    post = saved_post(
        session, related_event_id=event.id,
        published_at=datetime.now(UTC) - timedelta(hours=1),
    )
    sync_claims_and_reconcile(session)
    session.commit()
    _analyze(session, settings, event, "企业软件")
    assert sync_claims_and_reconcile(session)[1] == []
    claim = session.scalar(select(XClaim))
    assert claim is not None
    assert claim.securities[0].match_basis == "entity"
    original_hash = build_analysis_context(session, _security_id(session))["material_hash"]

    # The saved screening summary may lag behind an edited source post.
    post.text += " Update: the company has cancelled this contract."
    session.commit()
    assert sync_claims_and_reconcile(session)[1] == [event.id]
    assert build_analysis_context(session, _security_id(session))["material_hash"] != original_hash
    _analyze(session, settings, event, "企业软件")
    assert sync_claims_and_reconcile(session)[1] == []


@pytest.mark.parametrize("legacy", [False, True])
def test_reviewed_scope_survives_invalidation_without_absorbing_new_inferred_links(
    session: Session, settings: Settings, legacy: bool,
) -> None:
    now = datetime.now(UTC)
    apple_event = _event(session, 0)
    post = saved_post(session, published_at=now - timedelta(hours=1), screening={
        "classification": "fact", "factual_claims": ["供应合同已签署"],
        "entities": [], "themes": ["共享主题"], "horizon": "1w",
    })
    sync_claims_and_reconcile(session)
    session.commit()
    _analyze(session, settings, apple_event, "共享主题")
    assert sync_claims_and_reconcile(session)[1] == []
    claim = session.scalar(select(XClaim))
    assert claim is not None
    apple_id = _security_id(session)
    result = update_claim(
        session, claim.id, status="refuted", note="官方公告确认合同取消",
        evidence=[support(stance="conflict", note="官方确认合同取消")],
        review_due_at=now + timedelta(days=1), now=now,
    )
    assert result["invalidated_event_ids"] == [apple_event.id]
    if legacy:
        for entry in claim.history:
            entry.snapshot = {key: value for key, value in entry.snapshot.items()
                              if key != "review_security_ids"}
        claim.securities[0].match_basis = "theme"
    session.commit()
    sync_claims_and_reconcile(session)
    session.commit()
    assert claim.securities[0].match_basis == "reviewed"
    assert build_analysis_context(session, apple_id)["x_review_records"][0]["status"] == "refuted"
    _analyze(session, settings, apple_event, "共享主题")
    assert sync_claims_and_reconcile(session)[1] == []

    microsoft_event = _event(session, 1)
    _analyze(session, settings, microsoft_event, "共享主题", "MSFT")
    for _ in range(3):
        assert sync_claims_and_reconcile(session)[1] == []
        session.commit()
    assert {link.security_id: link.match_basis for link in claim.securities} == {
        apple_id: "reviewed", _security_id(session, "MSFT"): "theme",
    }
    assert build_analysis_context(session, _security_id(session, "MSFT"))["x_review_records"] == []
    assert sum(entry.reason == "保留人工核验关联" for entry in claim.history) == int(legacy)

    post.text += " Correction: the contract was for a different company."
    session.commit()
    assert sync_claims_and_reconcile(session)[1] == [apple_event.id]
    assert claim.reviewed_at is None and claim.status == "pending"
    assert all(link.match_basis != "reviewed" for link in claim.securities)
    assert build_analysis_context(session, apple_id)["x_review_records"] == []
    assert microsoft_event.status == "complete"


@pytest.mark.parametrize("change", ["status", "evidence", "note"])
def test_changed_human_conclusions_still_invalidate_analysis(
    session: Session, settings: Settings, change: str,
) -> None:
    now = datetime.now(UTC)
    saved_post(session, published_at=now - timedelta(hours=1))
    sync_x_claims(session, now)
    claim = session.scalar(select(XClaim))
    assert claim is not None
    update_claim(
        session, claim.id, status="verified", note="已核对官方订单披露", evidence=[support()],
        review_due_at=now + timedelta(days=1), now=now,
    )
    session.commit()
    event = _event(session, 0)
    _analyze(session, settings, event, "企业软件")
    result = update_claim(
        session, claim.id, status="refuted" if change == "status" else "verified",
        note="重新核对后，原有结论有实质变化" if change == "note" else "已核对官方订单披露",
        evidence=[support(stance="conflict")] if change == "status" else (
            [support(note="官方披露金额更正为此前的一半")] if change == "evidence" else [support()]
        ),
        now=now,
    )
    invalidated = result["invalidated_event_ids"] + sync_claims_and_reconcile(session)[1]
    assert invalidated == [event.id]
    assert event.analysis_stale
    _analyze(session, settings, event, "企业软件")
    assert sync_claims_and_reconcile(session)[1] == []
