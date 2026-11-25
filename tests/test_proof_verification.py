from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.decision_models import EventProofRevision
from trade_news_analysis.models import Event
from trade_news_analysis.services import proof_verification
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.proof_verification import (
    ProofReviewConflict,
    batch_event_proofs,
    get_event_proof,
    get_event_proof_history,
    save_proof_review,
    sync_event_proof_conditions,
)

from .test_analysis import VALID_EVENT_PAYLOAD, add_pending_event, completion
from .test_fact_verification import QUOTE, URL, event_with_article

NOW = datetime(2026, 10, 22, 12, tzinfo=UTC)


def make_event(session: Session, key: str = "proof") -> Event:
    event = event_with_article(session, key)
    event.missing_proof = ["合同是否正式生效", "交付金额是否已确认"]
    session.commit()
    return event


def review(session: Session, event: Event, index: int = 0, **changes: Any) -> dict[str, Any]:
    state = get_event_proof(session, event.id)
    fields = {"status": "supported", "criticality": "critical", "source_url": URL,
              "source_quote": QUOTE, "note": "原文明确约定已生效及交付条款",
              "expected_evidence_version": state["evidence_version"],
              "expected_revision": state["revision"], "now": NOW}
    fields.update(changes)
    return save_proof_review(
        session, event.id, state["conditions"][index]["condition_id"], **fields,
    )


def test_read_is_pure_and_missing_proof_defaults_to_critical_pending(session: Session) -> None:
    event = make_event(session)
    state = get_event_proof(session, event.id)
    assert state["revision"] == 0 and state["critical_pending_count"] == 2
    assert all(item["criticality"] == "critical" for item in state["conditions"])
    assert session.scalar(select(func.count(EventProofRevision.id))) == 0
    assert batch_event_proofs(session, []) == {}
    with pytest.raises(LookupError):
        get_event_proof(session, -1)


def test_baseline_is_idempotent_and_removed_model_conditions_remain(session: Session) -> None:
    event = make_event(session)
    assert sync_event_proof_conditions(session, [event.id])["changed_event_ids"] == [event.id]
    assert sync_event_proof_conditions(session, [event.id])["count"] == 0
    event.missing_proof = []
    assert sync_event_proof_conditions(session, [event.id])["count"] == 1
    state = get_event_proof(session, event.id)
    assert state["critical_pending_count"] == 2
    assert all(item["carried_forward"] for item in state["conditions"])
    assert sync_event_proof_conditions(session, [event.id])["count"] == 0


def test_reviews_preserve_other_conditions_and_do_not_invalidate_fact_timing(
    session: Session,
) -> None:
    event = make_event(session)
    event.fact_time_verified = True
    version, analyzed_version = event.evidence_version, event.analyzed_evidence_version
    first = review(session, event)
    assert first["critical_pending_count"] == 1
    second = review(session, event, 1)
    assert second["status"] == "clear"
    assert all(item["status"] == "supported" for item in second["conditions"])
    assert event.fact_time_verified
    assert (event.evidence_version, event.analyzed_evidence_version) == (version, analyzed_version)
    assert not event.analysis_stale
    assert not review(session, event, 1)["changed"]
    assert session.scalar(select(func.count(EventProofRevision.id))) == 2


@pytest.mark.parametrize("change", ["fact", "source", "version"])
def test_changed_evidence_resets_support_and_noncritical_waiver_with_history(
    session: Session, change: str,
) -> None:
    event = make_event(session)
    review(session, event)
    review(session, event, 1, criticality="non_critical", status="pending",
           source_url="", source_quote="", note="该金额仅作规模补充，不用于当前方向")
    saved = list(session.scalars(select(EventProofRevision).order_by(EventProofRevision.id)))
    history = [deepcopy(row.payload) for row in saved]
    if change == "fact":
        event.observed_demand = "公司披露另一项合同"
    elif change == "source":
        event.article_links[0].article.summary = "Corrected: contract has not been signed."
    else:
        event.evidence_version += 1
    session.flush()
    state = get_event_proof(session, event.id)
    assert state["critical_pending_count"] == 2
    assert all(item["stale"] and item["status"] == "pending"
               and item["criticality"] == "critical" for item in state["conditions"])
    assert sync_event_proof_conditions(session, [event.id])["count"] == 1
    assert [row.payload for row in saved] == history
    assert sync_event_proof_conditions(session, [event.id])["count"] == 0
    revised = review(session, event)
    assert not revised["conditions"][0]["stale"]
    assert revised["conditions"][1]["stale"]


@pytest.mark.parametrize("changes", [
    {"note": ""}, {"source_url": ""}, {"source_quote": ""},
    {"source_url": "http://example.com"}, {"source_url": "https://user:pass@example.com"},
    {"criticality": "non_critical", "status": "pending", "note": ""},
    {"status": "done"},
])
def test_review_requires_explicit_reason_and_traceable_support(
    session: Session, changes: dict[str, Any],
) -> None:
    event = make_event(session)
    with pytest.raises(ValueError):
        review(session, event, **changes)
    assert session.scalar(select(func.count(EventProofRevision.id))) == 0


def test_refutation_and_explicit_noncritical_reason_are_distinct(session: Session) -> None:
    event = make_event(session)
    state = review(session, event, status="refuted", note="原文明确否认合同已经生效")
    assert state["status"] == "refuted" and state["critical_refuted_count"] == 1
    state = review(session, event, criticality="non_critical", status="pending",
                   source_url="", source_quote="", note="研究命题已限定为试用行为，不依赖合同生效")
    assert state["critical_refuted_count"] == 0 and state["critical_pending_count"] == 1


def test_revision_and_evidence_conflicts_leave_audit_unchanged(session: Session) -> None:
    event = make_event(session)
    state = review(session, event)
    with pytest.raises(ProofReviewConflict):
        review(session, event, 1, expected_revision=0)
    with pytest.raises(ProofReviewConflict):
        review(session, event, 1, expected_evidence_version=event.evidence_version + 1)
    assert get_event_proof(session, event.id)["revision"] == state["revision"]
    assert session.scalar(select(func.count(EventProofRevision.id))) == 1


def test_stale_session_cannot_overwrite_newer_review(session_factory: SessionFactory) -> None:
    with session_factory() as session:
        event = make_event(session)
        event_id = event.id
    with session_factory() as first, session_factory() as second:
        old = get_event_proof(first, event_id)
        first.commit()
        current_event = second.get(Event, event_id)
        assert current_event is not None
        review(second, current_event)
        second.commit()
        with pytest.raises(ProofReviewConflict):
            save_proof_review(first, event_id, old["conditions"][1]["condition_id"],
                              status="supported", criticality="critical", source_url=URL,
                              source_quote=QUOTE, note="旧页面的另一条核验",
                              expected_evidence_version=old["evidence_version"],
                              expected_revision=old["revision"])


def test_cached_relationships_refresh_after_external_source_change(
    session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        event = make_event(session)
        event_id = event.id
        review(session, event)
        session.commit()
    with session_factory() as reader, session_factory() as writer:
        before = get_event_proof(reader, event_id)
        assert before["conditions"][0]["status"] == "supported"
        reader.commit()
        current_event = writer.get(Event, event_id)
        assert current_event is not None
        current_event.article_links[0].article.summary = "The contract is no longer effective."
        writer.commit()
        after = get_event_proof(reader, event_id)
        assert after["input_fingerprint"] != before["input_fingerprint"]
        assert after["critical_pending_count"] == 2
        assert all(item["stale"] for item in after["conditions"])


def test_history_preserves_previous_source_and_reason_after_reset(session: Session) -> None:
    event = make_event(session)
    old = review(session, event, criticality="non_critical", note="不影响当前命题的补充金额")
    event.evidence_version += 1
    sync_event_proof_conditions(session, [event.id])
    history = get_event_proof_history(session, event.id)
    assert len(history) == 2
    previous = next(row for row in history if row["revision"] == old["revision"])
    assert previous["conditions"][0]["source_url"] == URL
    assert previous["conditions"][0]["source_quote"] == QUOTE
    assert previous["conditions"][0]["note"] == "不影响当前命题的补充金额"
    assert previous["conditions"][0]["criticality"] == "non_critical"
    assert len(get_event_proof_history(session, event.id, limit=1)) == 1
    with pytest.raises(ValueError):
        get_event_proof_history(session, event.id, limit=21)


def test_batch_reads_use_bounded_queries(session: Session) -> None:
    events = [make_event(session, f"batch-{index}") for index in range(5)]
    sync_event_proof_conditions(session, [item.id for item in events])
    session.commit()
    queries: list[str] = []

    def collect(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        if statement.lstrip().upper().startswith("SELECT"):
            queries.append(statement)

    bind = session.get_bind()
    sqlalchemy_event.listen(bind, "before_cursor_execute", collect)
    try:
        result = batch_event_proofs(session, [item.id for item in events])
    finally:
        sqlalchemy_event.remove(bind, "before_cursor_execute", collect)
    assert len(result) == 5
    assert len(queries) == 4


def test_background_baseline_keeps_review_committed_after_its_first_read(
    session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        event = make_event(session)
        event_id = event.id
    original = proof_verification._load
    concurrent_review = False

    def loading(active: Session, identifiers: Any) -> Any:
        nonlocal concurrent_review
        result = original(active, identifiers)
        if not concurrent_review:
            concurrent_review = True
            with session_factory() as writer:
                current_event = writer.get(Event, event_id)
                assert current_event is not None
                review(writer, current_event)
                writer.commit()
        return result

    with session_factory() as background, patch.object(
        proof_verification, "_load", side_effect=loading,
    ):
        assert sync_event_proof_conditions(background, [event_id])["count"] == 0
        current = get_event_proof(background, event_id)
        assert current["conditions"][0]["status"] == "supported"
        assert background.scalar(select(func.count(EventProofRevision.id))) == 1


def test_analyzer_cannot_drop_unreviewed_conditions_from_unchanged_fact(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    EventAnalyzer(settings, completion=completion).analyze_event(session, event)
    original = get_event_proof(session, event.id)
    assert original["critical_pending_count"] == 1

    def rewrite(system: str, prompt: str) -> str:
        if "canonical_title" in prompt:
            return json.dumps({**VALID_EVENT_PAYLOAD, "missing_proof": []}, ensure_ascii=False)
        return completion(system, prompt)

    EventAnalyzer(settings, completion=rewrite).analyze_event(session, event)
    assert event.missing_proof == []
    current = get_event_proof(session, event.id)
    assert current["critical_pending_count"] == 1
    assert current["conditions"][0]["text"] == original["conditions"][0]["text"]
    assert current["conditions"][0]["carried_forward"]
