from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.models import Event, EventSecurityImpact, Security
from trade_news_analysis.services.action_evaluation import (
    calibration_report,
    evaluate_action_snapshots,
    record_action_snapshot,
)
from trade_news_analysis.services.action_plan import build_action_plan
from trade_news_analysis.services.judgment import _signal_blockers
from trade_news_analysis.services.scoring import (
    FRESHNESS_RULE_VERSION,
    LEGACY_FRESHNESS_RULE_VERSION,
    SCORE_WEIGHTS,
    aggregate_security,
    rebuild_signal_snapshots,
    scoring_inputs,
)


def security_with_event(market: str, occurred_at: datetime) -> Security:
    dimensions = {name: 5.0 for name in SCORE_WEIGHTS}
    dimensions.update(market_neglect=0, novelty_unpriced=0)
    security = Security(id=1, market=market, symbol="TEST", name="TEST")
    event = Event(id=1, event_key="freshness", title="新增订单", status="complete",
                  occurred_at=occurred_at, observed_demand="新增订单", demand_status="confirmed")
    security.impacts = [EventSecurityImpact(
        event=event, event_id=1, security_id=1, status="complete", is_current=True,
        opportunity_score=80, created_at=occurred_at,
        **dimensions, risk_penalty=0,
        research_inputs={"scoring": scoring_inputs(dimensions, 0)},
        impacts={str(h): {"direction": "bullish", "confidence": .8} for h in (1, 5, 20)},
    )]
    return security


@pytest.mark.parametrize(("market", "occurred", "observed", "expected"), [
    ("A", "2026-09-30T08:00:00+00:00", "2026-10-06T08:00:00+00:00", 0),
    ("A", "2026-02-13T08:00:00+00:00", "2026-02-20T08:00:00+00:00", 0),
    ("US", "2026-07-02T20:00:00+00:00", "2026-07-06T19:59:59+00:00", 0),
    ("US", "2026-07-02T20:00:00+00:00", "2026-07-06T20:00:00+00:00", 1),
    ("US", "2026-11-25T21:00:00+00:00", "2026-11-27T17:59:59+00:00", 0),
    ("US", "2026-11-25T21:00:00+00:00", "2026-11-27T18:00:00+00:00", 1),
    ("HK", "2026-06-30T16:01:00+08:00", "2026-07-02T16:00:00+08:00", 1),
])
def test_signal_decay_counts_completed_exchange_sessions(
    market: str, occurred: str, observed: str, expected: int,
) -> None:
    security = security_with_event(market, datetime.fromisoformat(occurred))
    snapshot = aggregate_security(security, 1, datetime.fromisoformat(observed))
    assert snapshot is not None
    component = snapshot.components["events"][0]
    assert component["age_sessions"] == expected
    assert not component["expired"]
    assert snapshot.score == pytest.approx(64 * .5 ** expected)
    assert snapshot.components["freshness_rule_version"] == FRESHNESS_RULE_VERSION


@pytest.mark.parametrize("market", ["UNKNOWN", "US"])
def test_unknown_calendar_blocks_signal_without_weekday_fallback(market: str) -> None:
    occurred = datetime(1900, 1, 1, tzinfo=UTC)
    snapshot = aggregate_security(security_with_event(market, occurred), 5,
                                  occurred + timedelta(days=1))
    assert snapshot is not None
    assert snapshot.components["freshness_status"] == "blocked"
    assert snapshot.components["events"][0]["age_sessions"] is None
    assert snapshot.evidence_event_ids == []
    assert snapshot.direction == "neutral"
    blockers = _signal_blockers({
        "as_of": occurred + timedelta(days=1), "components": snapshot.components,
        "evidence_event_ids": [], "direction": "neutral", "score": 0,
        "confidence": 0, "conflict": 0,
    }, occurred + timedelta(days=1))
    assert "交易日历不可用，无法确认事件时效" in blockers


def test_naive_sqlite_event_time_and_suspension_do_not_change_session_count() -> None:
    security = security_with_event("US", datetime(2026, 7, 2, 20))
    snapshot = aggregate_security(security, 1, datetime(2026, 7, 6, 20, tzinfo=UTC))
    assert snapshot is not None
    assert snapshot.components["events"][0]["age_sessions"] == 1
    assert snapshot.components["freshness_status"] == "ready"


def test_rule_change_creates_new_snapshots_without_mutating_old_state(session: Session) -> None:
    now = datetime(2026, 8, 3, 12, tzinfo=UTC)
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    event = Event(event_key="rule-change", title="新增订单", status="complete", occurred_at=now)
    session.add(event)
    session.flush()
    session.add(EventSecurityImpact(
        event=event, security_id=security.id, status="complete", opportunity_score=80,
        impacts={str(h): {"direction": "bullish", "confidence": .8} for h in (1, 5, 20)},
    ))
    session.commit()
    session.refresh(security)
    old = aggregate_security(security, 5, now)
    assert old is not None
    old.components = {key: value for key, value in old.components.items()
                      if key != "freshness_rule_version"}
    session.add(old)
    session.commit()
    old_values = dict(old.components)
    created = rebuild_signal_snapshots(session, now + timedelta(minutes=1))
    assert len(created) == 3
    assert old.components == old_values
    assert "freshness_rule_version" not in old.components
    assert rebuild_signal_snapshots(session, now + timedelta(minutes=10)) == []


def test_action_tasks_keep_holiday_evidence_using_signal_exchange() -> None:
    occurred = datetime(2026, 9, 30, 8, tzinfo=UTC)
    now = datetime(2026, 10, 6, 8, tzinfo=UTC)
    signal = {"components": {"market": "A", "freshness_rule_version": FRESHNESS_RULE_VERSION}}
    plan = build_action_plan({}, signal, [{
        "event_id": 1, "title": "新增订单", "status": "complete", "occurred_at": occurred,
        "missing_proof": ["核对官方订单"],
    }], None, horizon=1, now=now)
    assert any(task.get("source_id") == 1 for task in plan["tasks"])


def test_action_inputs_and_calibration_separate_freshness_versions(
    session: Session, settings: Settings,
) -> None:
    from tests.test_action_evaluation import MATURE, RECORDED, provider

    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    identifiers = []
    for version in (None, FRESHNESS_RULE_VERSION):
        components: dict[str, Any] = {} if version is None else {"freshness_rule_version": version}
        saved = record_action_snapshot(
            session, security.id, 1, {"action": {"code": "buy_candidate"}},
            signal={"direction": "bullish", "confidence": .8, "evidence_event_ids": [1],
                    "components": components}, now=RECORDED,
        )
        identifiers.append(saved["id"])
    assert identifiers[0] != identifiers[1]
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    groups = calibration_report(session)["groups"]
    assert {group["freshness_rule_version"] for group in groups} == {
        LEGACY_FRESHNESS_RULE_VERSION, FRESHNESS_RULE_VERSION,
    }
    counts = {
        group["freshness_rule_version"]: group["independent_sample_count"] for group in groups
    }
    assert counts == {
        LEGACY_FRESHNESS_RULE_VERSION: 1, FRESHNESS_RULE_VERSION: 0,
    }
