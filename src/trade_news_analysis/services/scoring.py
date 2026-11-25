"""Deterministic opportunity scoring and event-to-security signal aggregation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from math import isfinite, pow
from typing import Any, TypedDict

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..models import Event, EventSecurityImpact, Security, SecuritySignalSnapshot
from ..schemas import ImpactPayload
from .evidence import EVIDENCE_RULE_VERSION, is_narrative_only
from .market_research import quote_session_age

HORIZONS = (1, 5, 20)
SIGNAL_TTL_MULTIPLIER = 3
MIN_SIGNAL_CONFIDENCE = 0.15
FRESHNESS_RULE_VERSION = "exchange-close-sessions-v1"
LEGACY_FRESHNESS_RULE_VERSION = "weekday-sessions-v1"
SCORING_VERSION = "evidence-core-max-v3"
LEGACY_SCORING_VERSION = "legacy-mean-v2"
UNKNOWN_IMPACT_SCORING_VERSION = "legacy-impact-unknown"
SCORE_WEIGHTS = {
    "demand_certainty": 20.0,
    "transmission_clarity": 20.0,
    "business_purity": 15.0,
    "scale_elasticity": 15.0,
    "market_neglect": 10.0,
    "novelty_unpriced": 10.0,
    "evidence_quality": 5.0,
    "verification_speed": 5.0,
}
DIRECTION_SIGN = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}
EXECUTION_WEIGHTS = {key: value for key, value in SCORE_WEIGHTS.items()
                     if key not in {"market_neglect", "novelty_unpriced"}}
LEGACY_SCORING_BLOCKER = "旧分析缺少可核对的完整评分维度，需重新分析后才能进入当前执行评分"


class ImpactScoring(TypedDict):
    execution_score: float | None
    research_score: float | None
    scoring_rule_version: str
    scoring_status: str
    scoring_blockers: list[str]


def impact_scoring(impact: EventSecurityImpact) -> ImpactScoring:
    execution, research, version = _impact_scores(impact)
    ready = version == SCORING_VERSION
    return {"execution_score": execution if ready else None,
            "research_score": research if ready else None,
            "scoring_rule_version": version,
            "scoring_status": "ready" if ready else "blocked",
            "scoring_blockers": [] if ready else [LEGACY_SCORING_BLOCKER]}


def scoring_rule_version(components: Mapping[str, Any] | None) -> str:
    components = components or {}
    explicit = components.get("scoring_rule_version")
    if isinstance(explicit, str) and explicit:
        return explicit
    return LEGACY_SCORING_VERSION if "decision_score" in components else "legacy-v1"


def freshness_rule_version(components: Mapping[str, Any] | None) -> str:
    return str((components or {}).get("freshness_rule_version") or LEGACY_FRESHNESS_RULE_VERSION)


def evidence_rule_version(components: Mapping[str, Any] | None) -> str:
    """Keep legacy and mixed evidence distinct, including scoped signal components."""
    components = components or {}
    events = components.get("events")
    versions = {
        str(item.get("evidence_rule_version") or "legacy-v1")
        for item in events or []
        if isinstance(item, Mapping) and not item.get("expired")
    } if isinstance(events, list) else set()
    if versions:
        return next(iter(versions)) if len(versions) == 1 else "mixed:" + "+".join(sorted(versions))
    return str(components.get("evidence_rule_version") or "legacy-v1")


def calculate_opportunity_score(values: Mapping[str, float], risk_penalty: float) -> float:
    """Keep original core weights; speculative pricing never buys execution points."""
    return _weighted_score(values, risk_penalty, EXECUTION_WEIGHTS)


def calculate_research_score(values: Mapping[str, float], risk_penalty: float) -> float:
    return _weighted_score(values, risk_penalty, SCORE_WEIGHTS)


def _weighted_score(
    values: Mapping[str, float], risk_penalty: float, weights: Mapping[str, float],
) -> float:
    gross = sum(
        max(0.0, min(5.0, float(values.get(name, 0)))) / 5.0 * weight
        for name, weight in weights.items()
    )
    return round(max(0.0, min(100.0, gross - max(0.0, min(20.0, risk_penalty)))), 2)


def scoring_inputs(values: Mapping[str, float], risk_penalty: float) -> dict[str, Any]:
    return {"scoring_rule_version": SCORING_VERSION, "dimensions": dict(values),
            "risk_penalty": risk_penalty,
            "research_score": calculate_research_score(values, risk_penalty),
            "execution_score": calculate_opportunity_score(values, risk_penalty)}


def _impact_scores(impact: EventSecurityImpact) -> tuple[float, float, str]:
    """Recompute without changing old analysis or trusting its composite score."""
    values = {key: getattr(impact, key, None) for key in SCORE_WEIGHTS}
    penalty = impact.risk_penalty
    valid = all(isinstance(value, int | float) and not isinstance(value, bool)
                and isfinite(value) and 0 <= value <= 5 for value in values.values())
    valid = (valid and isinstance(penalty, int | float) and not isinstance(penalty, bool)
             and isfinite(penalty) and 0 <= penalty <= 20)
    recorded = (impact.research_inputs or {}).get("scoring") or {}
    recorded = recorded if isinstance(recorded, Mapping) else {}
    documented = (recorded.get("scoring_rule_version") == SCORING_VERSION
                  and recorded.get("dimensions") == values
                  and recorded.get("risk_penalty") == penalty)
    if not documented and impact.raw_response:
        raw = impact.raw_response
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = ImpactPayload.model_validate_json(raw[start:end + 1])
                raw_values = parsed.model_dump()
                documented = all(isfinite(float(raw_values[key]))
                                 for key in EXECUTION_WEIGHTS if key != "evidence_quality")
            except ValueError:
                pass
    if not valid or not documented:
        return 0.0, 0.0, UNKNOWN_IMPACT_SCORING_VERSION
    checked_values = {key: float(value) for key, value in values.items()
                      if isinstance(value, int | float)}
    return (calculate_opportunity_score(checked_values, penalty),
            calculate_research_score(checked_values, penalty), SCORING_VERSION)


def evidence_quality(source_count: int) -> float:
    """Independent sources improve evidence quality without duplicating an event."""
    if source_count <= 0:
        return 0.0
    return min(5.0, 2.0 + max(0, source_count - 1) * 1.5)


def trading_sessions_since(occurred_at: datetime | None, as_of: datetime) -> int:
    """Legacy weekday approximation for callers without a known exchange."""
    if occurred_at is None:
        return 0
    start = _utc(occurred_at).date()
    end = _utc(as_of).date()
    if end <= start:
        return 0
    days = 0
    cursor = start
    while cursor < end:
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
        if cursor.weekday() < 5:
            days += 1
    return days


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def event_is_available(event: Event, as_of: datetime) -> bool:
    """Reject withdrawn and future-dated evidence without rewriting source records."""
    return (
        event.status != "excluded"
        and not event.analysis_stale
        and not is_narrative_only(event)
        and (
            (event.first_disclosed_at or event.occurred_at) is None
            or _utc(event.first_disclosed_at or event.occurred_at)  # type: ignore[arg-type]
            <= _utc(as_of) + timedelta(minutes=5)
        )
    )


def freshness_decay(age_sessions: int, horizon: int) -> float:
    return pow(0.5, max(0, age_sessions) / horizon)


def _base_contribution(component: Mapping[str, Any]) -> float:
    stored = component.get("base_contribution")
    if stored is not None:
        return float(stored)
    sign = DIRECTION_SIGN.get(str(component.get("direction")), 0.0)
    return (
        sign
        * float(component.get("opportunity_score") or 0.0)
        * float(component.get("confidence") or 0.0)
    )


def summarize_components(
    components: list[dict[str, Any]],
    *, scoring_version: str = SCORING_VERSION,
) -> tuple[float, float, float, float, str]:
    """Return research score, decision score, confidence, conflict, and direction."""
    directional = [
        item
        for item in components
        if item.get("direction") in {"bullish", "bearish"} and not item.get("expired")
    ]
    if not directional:
        return 0.0, 0.0, 0.0, 0.0, "neutral"

    if scoring_version == SCORING_VERSION:
        if any(item.get("scoring_status") == "blocked" for item in components
               if not item.get("expired")):
            return 0.0, 0.0, 0.0, 0.0, "neutral"
        strongest = {}
        for side in ("bullish", "bearish"):
            same_side = [item for item in directional if item["direction"] == side]
            strongest[side] = max(same_side, key=lambda item: (
                abs(float(item["contribution"])),
                float(item["confidence"]) * float(item["decay"]),
                _base_contribution(item),
            )) if same_side else None
        bull, bear = strongest["bullish"], strongest["bearish"]
        positive = abs(float(bull["contribution"])) if bull else 0.0
        negative = abs(float(bear["contribution"])) if bear else 0.0
        conflict = 2 * min(positive, negative) / (positive + negative) \
            if positive + negative else 0.0
        winner = bull if positive >= negative else bear
        if winner is None:
            return 0.0, 0.0, 0.0, 0.0, "neutral"
        score = (positive - negative) * (1 - conflict)
        confidence = max(0.0, min(1.0, float(winner["confidence"])
                                    * float(winner["decay"]) * (1 - conflict)))
        research = float(winner.get("research_opportunity_score", winner["opportunity_score"]))
        research *= 1 if positive >= negative else -1
        if confidence < MIN_SIGNAL_CONFIDENCE or abs(score) <= 5:
            return research, 0.0, confidence, conflict, "neutral"
        return research, score, confidence, conflict, "bullish" if score > 0 else "bearish"

    base_weight = sum(float(item["confidence"]) for item in directional)
    if base_weight <= 0:
        return 0.0, 0.0, 0.0, 0.0, "neutral"
    base_signed = sum(_base_contribution(item) for item in directional)
    decayed_signed = sum(float(item["contribution"]) for item in directional)
    decayed_absolute = sum(abs(float(item["contribution"])) for item in directional)
    conflict = (
        1.0 - abs(decayed_signed) / decayed_absolute if decayed_absolute else 0.0
    )
    conflict = max(0.0, min(1.0, conflict))
    research_score = base_signed / base_weight
    decision_score = decayed_signed / len(directional) * (1 - conflict)
    confidence = (
        sum(float(item["confidence"]) * float(item["decay"]) for item in directional)
        / len(directional)
        * (1 - conflict)
    )
    confidence = max(0.0, min(1.0, confidence))
    if confidence < MIN_SIGNAL_CONFIDENCE or abs(decision_score) <= 5:
        direction = "neutral"
        decision_score = 0.0
    else:
        direction = "bullish" if decision_score > 0 else "bearish"
    return research_score, decision_score, confidence, conflict, direction


def aggregate_security(
    security: Security, horizon: int, as_of: datetime
) -> SecuritySignalSnapshot | None:
    impacts = [
        item
        for item in security.impacts
        if item.status == "complete" and item.is_current and str(horizon) in item.impacts
        and event_is_available(item.event, as_of)
    ]
    if not impacts:
        return None
    contributions: list[dict[str, Any]] = []
    for item in impacts:
        execution_score, research_score, scoring_version = _impact_scores(item)
        horizon_impact = item.impacts[str(horizon)]
        confidence = float(horizon_impact["confidence"])
        direction = str(horizon_impact["direction"])
        age_sessions = quote_session_age(
            security.market,
            _utc(item.event.first_disclosed_at or item.event.occurred_at or item.created_at),
            _utc(as_of),
        )
        blocked = age_sessions is None
        expired = age_sessions is not None and age_sessions > horizon * SIGNAL_TTL_MULTIPLIER
        decay = (
            0.0 if age_sessions is None or expired else freshness_decay(age_sessions, horizon)
        )
        sign = DIRECTION_SIGN.get(direction, 0.0)
        base_contribution = sign * execution_score * confidence
        contribution = base_contribution * decay
        contributions.append(
            {
                "event_id": item.event_id,
                "evidence_rule_version": item.evidence_rule_version or "legacy-v1",
                "direction": direction,
                "opportunity_score": execution_score,
                "research_opportunity_score": research_score,
                "recorded_opportunity_score": item.opportunity_score,
                "scoring_rule_version": scoring_version,
                "scoring_status": "ready" if scoring_version == SCORING_VERSION else "blocked",
                "confidence": confidence,
                "age_sessions": age_sessions,
                "freshness_rule_version": FRESHNESS_RULE_VERSION,
                "freshness_status": "blocked" if blocked else "ready",
                "freshness_reason": "交易日历不可用，无法确认事件时效" if blocked else None,
                "decay": round(decay, 4),
                "expired": expired,
                "base_contribution": round(base_contribution, 4),
                "contribution": round(contribution, 4),
            }
        )
    research_score, score, confidence, conflict, direction = summarize_components(
        contributions
    )
    active_event_ids = sorted(
        {
            int(item["event_id"])
            for item in contributions
            if not item["expired"] and item["freshness_status"] == "ready"
            and item["direction"] in {"bullish", "bearish"}
        }
    )
    versions = {item["scoring_rule_version"] for item in contributions if not item["expired"]}
    scoring_version = (next(iter(versions)) if len(versions) == 1
                       else "mixed:" + "+".join(sorted(versions)) if versions else SCORING_VERSION)
    scoring_blockers = [LEGACY_SCORING_BLOCKER] \
        if UNKNOWN_IMPACT_SCORING_VERSION in versions else []
    return SecuritySignalSnapshot(
        security_id=security.id,
        as_of=as_of,
        horizon=horizon,
        score=round(score, 2),
        direction=direction,
        confidence=round(confidence, 4),
        conflict=round(conflict, 4),
        evidence_event_ids=active_event_ids,
        components={
            "scoring_rule_version": scoring_version,
            "scoring_status": "blocked" if scoring_blockers else "ready",
            "scoring_blockers": scoring_blockers,
            "evidence_rule_version": evidence_rule_version({"events": contributions}),
            "freshness_rule_version": FRESHNESS_RULE_VERSION,
            "market": security.market,
            "freshness_status": "blocked" if any(
                item["freshness_status"] == "blocked" for item in contributions
            ) else "ready",
            "freshness_blockers": ["交易日历不可用，无法确认事件时效"] if any(
                item["freshness_status"] == "blocked" for item in contributions
            ) else [],
            "research_score": round(research_score, 2),
            "decision_score": round(score, 2),
            "events": contributions,
        },
    )


def _snapshot_state(snapshot: SecuritySignalSnapshot) -> tuple[object, ...]:
    """Comparable state that deliberately excludes timestamp and rank."""
    return (
        snapshot.horizon,
        snapshot.score,
        snapshot.direction,
        snapshot.confidence,
        snapshot.conflict,
        tuple(snapshot.evidence_event_ids or []),
        snapshot.components,
    )


def signal_rank_key(snapshot: SecuritySignalSnapshot) -> tuple[float, float, int]:
    return (-abs(snapshot.score), -(snapshot.confidence or 0.0),
            snapshot.security_id or snapshot.security.id)


def rebuild_signal_snapshots(
    session: Session, as_of: datetime | None = None
) -> list[SecuritySignalSnapshot]:
    timestamp = as_of or datetime.now(UTC)
    securities = session.scalars(
        select(Security)
        .where(Security.active.is_(True) | Security.snapshots.any())
        .options(selectinload(Security.impacts).selectinload(EventSecurityImpact.event))
    ).all()
    ordered_snapshots = select(
        SecuritySignalSnapshot.id,
        func.row_number()
        .over(
            partition_by=(
                SecuritySignalSnapshot.security_id,
                SecuritySignalSnapshot.horizon,
            ),
            order_by=(SecuritySignalSnapshot.as_of.desc(), SecuritySignalSnapshot.id.desc()),
        )
        .label("recency"),
    ).subquery()
    latest_ids = select(ordered_snapshots.c.id).where(
        ordered_snapshots.c.recency == 1
    )
    latest = {
        (item.security_id, item.horizon): item
        for item in session.scalars(
            select(SecuritySignalSnapshot).where(SecuritySignalSnapshot.id.in_(latest_ids))
        )
    }
    created: list[SecuritySignalSnapshot] = []
    for security in securities:
        for horizon in HORIZONS:
            snapshot = aggregate_security(security, horizon, timestamp) if security.active else None
            previous = latest.get((security.id, horizon))
            if snapshot is None and previous is not None:
                snapshot = SecuritySignalSnapshot(
                    security_id=security.id,
                    as_of=timestamp,
                    horizon=horizon,
                    score=0.0,
                    direction="neutral",
                    confidence=0.0,
                    conflict=0.0,
                    rank=None,
                    evidence_event_ids=[],
                    components={"research_score": 0.0, "decision_score": 0.0, "events": [],
                                "scoring_rule_version": SCORING_VERSION,
                                "scoring_status": "ready", "scoring_blockers": [],
                                "evidence_rule_version": EVIDENCE_RULE_VERSION,
                                "freshness_rule_version": FRESHNESS_RULE_VERSION,
                                "market": security.market,
                                "freshness_status": "ready", "freshness_blockers": []},
                )
            if snapshot and (
                previous is None or _snapshot_state(previous) != _snapshot_state(snapshot)
            ):
                session.add(snapshot)
                created.append(snapshot)
    session.flush()
    if created:
        current = dict(latest)
        current.update({(item.security_id, item.horizon): item for item in created})
        security_markets = {item.id: item.market for item in securities}
        for market in {security_markets[item.security_id] for item in created}:
            for horizon in HORIZONS:
                for side in ("bullish", "bearish"):
                    ranked = sorted(
                        (
                            item
                            for item in current.values()
                            if item.horizon == horizon
                            and item.direction == side
                            and security_markets.get(item.security_id) == market
                        ),
                        key=signal_rank_key,
                    )
                    ranks = {
                        item.security_id: rank for rank, item in enumerate(ranked, 1)
                    }
                    for item in created:
                        if (
                            item.horizon == horizon
                            and item.direction == side
                            and security_markets[item.security_id] == market
                        ):
                            item.rank = ranks.get(item.security_id)
    session.commit()
    return created
