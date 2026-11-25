from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.models import Event, EventSecurityImpact, Security, SecuritySignalSnapshot
from trade_news_analysis.services.evidence import EVIDENCE_RULE_VERSION
from trade_news_analysis.services.scoring import (
    FRESHNESS_RULE_VERSION,
    LEGACY_SCORING_VERSION,
    SCORE_WEIGHTS,
    SCORING_VERSION,
    aggregate_security,
    calculate_opportunity_score,
    calculate_research_score,
    evidence_quality,
    evidence_rule_version,
    freshness_decay,
    impact_scoring,
    rebuild_signal_snapshots,
    scoring_inputs,
    scoring_rule_version,
    summarize_components,
)


def scored_impact(**kwargs: Any) -> EventSecurityImpact:
    score = kwargs.get("opportunity_score", 80)
    dimensions = {name: 5.0 for name in SCORE_WEIGHTS}
    dimensions.update(market_neglect=0, novelty_unpriced=0, demand_certainty=(score - 60) / 4)
    return EventSecurityImpact(
        **kwargs, **dimensions, risk_penalty=0,
        research_inputs={"scoring": scoring_inputs(dimensions, 0)},
    )

def test_weighted_score_and_source_corroboration() -> None:
    values = {
        "demand_certainty": 5,
        "transmission_clarity": 5,
        "business_purity": 5,
        "scale_elasticity": 5,
        "market_neglect": 5,
        "novelty_unpriced": 5,
        "evidence_quality": 5,
        "verification_speed": 5,
    }
    assert calculate_opportunity_score(values, risk_penalty=10) == 70
    assert calculate_research_score(values, risk_penalty=10) == 90
    assert evidence_quality(1) == 2
    assert evidence_quality(3) == 5
    assert freshness_decay(5, 5) == 0.5


def test_summarize_components_supports_legacy_snapshot_schema() -> None:
    research_score, decision_score, confidence, conflict, direction = (
        summarize_components(
            [
                {
                    "event_id": 1,
                    "direction": "bullish",
                    "opportunity_score": 80.0,
                    "confidence": 0.5,
                    "decay": 0.5,
                    "contribution": 20.0,
                }
            ], scoring_version=LEGACY_SCORING_VERSION
        )
    )

    assert research_score == 80.0
    assert decision_score == 20.0
    assert confidence == 0.25
    assert conflict == 0.0
    assert direction == "bullish"


def test_opposing_events_create_high_conflict(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    now = datetime(2026, 8, 22, 12, tzinfo=UTC)
    bullish = Event(event_key="bull", title="需求上升", status="complete", occurred_at=now)
    bearish = Event(event_key="bear", title="订单取消", status="complete", occurred_at=now)
    session.add_all([bullish, bearish])
    session.flush()
    for event, direction in ((bullish, "bullish"), (bearish, "bearish")):
        session.add(
            scored_impact(
                event_id=event.id,
                security_id=security.id,
                evidence_rule_version=(EVIDENCE_RULE_VERSION if direction == "bullish"
                                       else "legacy-v1"),
                status="complete",
                opportunity_score=80,
                impacts={
                    str(horizon): {
                        "direction": direction,
                        "confidence": 0.8,
                        "reason": event.title,
                    }
                    for horizon in (1, 5, 20)
                },
            )
        )
    session.commit()
    session.refresh(security)
    snapshot = aggregate_security(security, 5, now)
    assert snapshot is not None
    assert snapshot.direction == "neutral"
    assert snapshot.score == 0
    assert snapshot.conflict == 1
    assert snapshot.components["evidence_rule_version"] == "mixed:legacy-v1+original-sources-v2"
    assert {item["evidence_rule_version"] for item in snapshot.components["events"]} == {
        "legacy-v1", EVIDENCE_RULE_VERSION,
    }


def test_missing_evidence_rule_is_legacy_and_scoped_events_override_aggregate() -> None:
    assert evidence_rule_version({}) == "legacy-v1"
    assert evidence_rule_version({"events": [{"event_id": 1}]}) == "legacy-v1"
    assert evidence_rule_version({
        "evidence_rule_version": "mixed:legacy-v1+original-sources-v2",
        "events": [{"evidence_rule_version": EVIDENCE_RULE_VERSION}],
    }) == EVIDENCE_RULE_VERSION


def test_single_event_score_decays_and_expires(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    occurred_at = datetime(2026, 8, 3, 12, tzinfo=UTC)
    event = Event(event_key="decay", title="新增订单", status="complete", occurred_at=occurred_at)
    session.add(event)
    session.flush()
    session.add(
        scored_impact(
            event_id=event.id,
            security_id=security.id,
            status="complete",
            opportunity_score=80,
            impacts={
                str(horizon): {
                    "direction": "bullish",
                    "confidence": 0.8,
                    "reason": event.title,
                }
                for horizon in (1, 5, 20)
            },
        )
    )
    session.commit()
    session.refresh(security)

    fresh = aggregate_security(security, 5, occurred_at)
    older = aggregate_security(security, 5, occurred_at + timedelta(days=7))
    expired = aggregate_security(security, 5, occurred_at + timedelta(days=28))

    assert fresh is not None and older is not None and expired is not None
    assert fresh.components["research_score"] == 80
    assert fresh.score == 64
    assert 0 < older.score < fresh.score
    assert expired.score == 0
    assert expired.direction == "neutral"


def test_rebuild_skips_unchanged_states_and_ranks_within_market(session: Session) -> None:
    securities = session.scalars(
        select(Security).where(Security.symbol.in_(["AAPL", "MSFT"]))
    ).all()
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    for index, security in enumerate(securities, 1):
        event = Event(
            event_key=f"rank-{index}",
            title="新增订单",
            status="complete",
            occurred_at=now,
        )
        session.add(event)
        session.flush()
        session.add(
            scored_impact(
                event_id=event.id,
                security_id=security.id,
                status="complete",
                opportunity_score=80 - index,
                impacts={
                    str(horizon): {
                        "direction": "bullish",
                        "confidence": 0.8,
                        "reason": event.title,
                    }
                    for horizon in (1, 5, 20)
                },
            )
        )
    session.commit()

    first = rebuild_signal_snapshots(session, now)
    second = rebuild_signal_snapshots(session, now + timedelta(minutes=30))

    assert len(first) == 6
    assert second == []
    ranks = [item.rank for item in first if item.horizon == 5]
    assert all(rank is not None for rank in ranks)
    assert sorted(int(rank) for rank in ranks if rank is not None) == [1, 2]


@pytest.mark.parametrize("invalidation", ["revoked", "narrative_only", "excluded", "future"])
def test_rebuild_clears_invalidated_evidence_once(
    session: Session, invalidation: str
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    event = Event(event_key="invalidated", title="新增订单", status="complete", occurred_at=now)
    session.add(event)
    session.flush()
    impact = scored_impact(
        event_id=event.id,
        security_id=security.id,
        status="complete",
        opportunity_score=80,
        impacts={
            str(horizon): {"direction": "bullish", "confidence": 0.8, "reason": event.title}
            for horizon in (1, 5, 20)
        },
    )
    session.add(impact)
    session.commit()
    initial = rebuild_signal_snapshots(session, now)
    assert len(initial) == 3
    assert all(snapshot.direction == "bullish" and snapshot.rank == 1 for snapshot in initial)

    if invalidation == "revoked":
        impact.is_current = False
    elif invalidation == "narrative_only":
        event.demand_status = "narrative_only"
    elif invalidation == "future":
        event.occurred_at = (now + timedelta(days=30)).replace(tzinfo=None)
    else:
        event.status = "excluded"
    session.commit()

    assert aggregate_security(security, 5, now + timedelta(minutes=10)) is None
    cleared = rebuild_signal_snapshots(session, now + timedelta(minutes=10))
    assert len(cleared) == 3
    for snapshot in cleared:
        assert snapshot.direction == "neutral"
        assert snapshot.score == snapshot.confidence == snapshot.conflict == 0
        assert snapshot.rank is None
        assert snapshot.evidence_event_ids == []
        assert snapshot.components == {
            "research_score": 0, "decision_score": 0, "events": [],
            "scoring_rule_version": SCORING_VERSION,
            "scoring_status": "ready", "scoring_blockers": [],
            "evidence_rule_version": EVIDENCE_RULE_VERSION,
            "freshness_rule_version": FRESHNESS_RULE_VERSION,
            "market": "US", "freshness_status": "ready", "freshness_blockers": [],
        }
    assert rebuild_signal_snapshots(session, now + timedelta(minutes=20)) == []
    assert len(list(session.scalars(select(SecuritySignalSnapshot)))) == 6


def test_rebuild_does_not_create_snapshots_without_prior_evidence(session: Session) -> None:
    assert rebuild_signal_snapshots(session, datetime(2026, 8, 3, 12, tzinfo=UTC)) == []


def test_rebuild_ignores_later_inserted_older_snapshots(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    session.add(
        SecuritySignalSnapshot(
            security_id=security.id,
            horizon=5,
            as_of=now,
            components={"research_score": 0, "decision_score": 0, "events": [],
            "scoring_rule_version": SCORING_VERSION,
            "scoring_status": "ready", "scoring_blockers": [],
                        "evidence_rule_version": EVIDENCE_RULE_VERSION,
                        "freshness_rule_version": FRESHNESS_RULE_VERSION,
                        "market": "US", "freshness_status": "ready", "freshness_blockers": []},
        )
    )
    session.flush()
    session.add(
        SecuritySignalSnapshot(
            security_id=security.id,
            horizon=5,
            as_of=now - timedelta(days=1),
            score=64,
            confidence=0.8,
            direction="bullish",
            evidence_event_ids=[123],
        )
    )
    session.commit()

    assert rebuild_signal_snapshots(session, now + timedelta(minutes=10)) == []


def component(event_id: int, score: float, confidence: float, side: str = "bullish") -> dict:
    return {"event_id": event_id, "direction": side, "opportunity_score": score,
            "confidence": confidence, "decay": 1,
            "contribution": score * confidence * (1 if side == "bullish" else -1)}


def test_weak_corroboration_and_duplicates_do_not_dilute_primary_evidence() -> None:
    primary = component(1, 80, 0.8)
    weak = [component(index, 20, 0.2) for index in range(2, 5)]
    baseline = summarize_components([primary])
    assert baseline[1:3] == (64, 0.8)
    assert summarize_components([primary, *weak]) == baseline
    assert summarize_components([primary, primary, *weak, *weak]) == baseline
    assert summarize_components([*reversed(weak), primary]) == baseline
    legacy = summarize_components([primary, *weak], scoring_version=LEGACY_SCORING_VERSION)
    assert legacy[1:3] == pytest.approx((19, 0.35))


def test_counterevidence_deducts_without_duplicate_amplification() -> None:
    primary = component(1, 80, 0.8)
    contrary = component(2, 40, 0.4, "bearish")
    result = summarize_components([primary, contrary])
    assert result[1:4] == pytest.approx((28.8, 0.48, 0.4))
    assert summarize_components([primary, contrary, contrary]) == result
    assert summarize_components([primary, component(3, 80, 0.8, "bearish")])[1] == 0


def test_speculative_dimensions_cannot_cross_execution_threshold() -> None:
    dimensions = {name: 1.0 for name in SCORE_WEIGHTS}
    dimensions.update(market_neglect=0, novelty_unpriced=0)
    baseline = calculate_opportunity_score(dimensions, 0)
    dimensions.update(market_neglect=5, novelty_unpriced=5)
    assert baseline == calculate_opportunity_score(dimensions, 0) == 16
    assert calculate_research_score(dimensions, 0) == 36


def test_unknown_legacy_impact_blocks_mixed_execution_without_rewriting_history(
    session: Session,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    old = SecuritySignalSnapshot(
        security=security, as_of=now - timedelta(days=1), horizon=5,
        score=90, direction="bullish", components={"decision_score": 90},
    )
    session.add(old)
    for index in range(2):
        event = Event(event_key=f"legacy-score-{index}", title="订单", status="complete",
                      occurred_at=now)
        session.add(event)
        session.flush()
        kwargs = {"event_id": event.id, "security_id": security.id, "status": "complete",
                  "opportunity_score": 100,
                  "impacts": {"5": {"direction": "bullish", "confidence": 0.8}}}
        impact = EventSecurityImpact(**kwargs) if index == 0 else scored_impact(
            **{**kwargs, "opportunity_score": 80}
        )
        session.add(impact)
    session.commit()
    session.refresh(security)
    snapshot = aggregate_security(security, 5, now)
    assert snapshot is not None and snapshot.score == 0 and snapshot.direction == "neutral"
    assert snapshot.components["scoring_status"] == "blocked"
    assert snapshot.components["scoring_rule_version"] == (
        "mixed:evidence-core-max-v3+legacy-impact-unknown"
    )
    assert snapshot.components["scoring_blockers"]
    assert old.score == 90 and old.components == {"decision_score": 90}
    assert scoring_rule_version(old.components) == LEGACY_SCORING_VERSION


def test_impact_scores_require_documented_dimensions_and_ignore_stored_composite() -> None:
    impact = scored_impact(opportunity_score=80)
    impact.opportunity_score = 100
    assert impact_scoring(impact)["execution_score"] == 80
    impact.research_inputs = {}
    assert impact_scoring(impact)["execution_score"] is None
    assert impact_scoring(impact)["scoring_status"] == "blocked"


def test_legacy_complete_raw_analysis_can_be_rescored_without_mutation() -> None:
    from .test_analysis import VALID_IMPACT_PAYLOAD

    dimensions = {name: 5.0 for name in SCORE_WEIGHTS}
    raw = {**VALID_IMPACT_PAYLOAD, **dimensions, "risk_penalty": 0}
    impact = EventSecurityImpact(
        **dimensions, risk_penalty=0, opportunity_score=100,
        raw_response=json.dumps(raw), research_inputs={},
    )
    assert impact_scoring(impact)["execution_score"] == 80
    assert impact_scoring(impact)["research_score"] == 100
    assert impact.opportunity_score == 100 and impact.research_inputs == {}
    del raw["demand_certainty"]
    impact.raw_response = json.dumps(raw)
    assert impact_scoring(impact)["execution_score"] is None


def test_scoring_rule_change_creates_new_snapshot_without_mutating_old(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    event = Event(event_key="new-rule", title="订单", status="complete", occurred_at=now)
    session.add(event)
    session.flush()
    session.add(scored_impact(
        event_id=event.id, security_id=security.id, status="complete", opportunity_score=80,
        impacts={"5": {"direction": "bullish", "confidence": 0.8}},
    ))
    old = SecuritySignalSnapshot(
        security_id=security.id, horizon=5, as_of=now, score=64,
        direction="bullish", confidence=0.8,
        components={"research_score": 80, "decision_score": 64},
    )
    session.add(old)
    session.commit()
    created = rebuild_signal_snapshots(session, now + timedelta(minutes=1))
    assert len(created) == 1
    assert scoring_rule_version(created[0].components) == SCORING_VERSION
    assert created[0].score == old.score == 64
    assert old.components == {"research_score": 80, "decision_score": 64}
    assert rebuild_signal_snapshots(session, now + timedelta(minutes=2)) == []
