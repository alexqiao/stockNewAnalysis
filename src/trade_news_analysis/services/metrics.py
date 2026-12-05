"""Top-K and market-aware forward-validation metrics."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import sqrt
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..models import Security, SecuritySignalSnapshot, SignalOutcome
from ..risk_models import ActionDecisionSnapshot, ActionEvaluationResult
from . import action_counterfactual
from .evaluation import EVALUATION_VERSION
from .evidence import EVIDENCE_RULE_VERSION
from .normalization import ensure_aware
from .scoring import (
    FRESHNESS_RULE_VERSION,
    LEGACY_FRESHNESS_RULE_VERSION,
    SCORING_VERSION,
    evidence_rule_version,
    freshness_rule_version,
    scoring_rule_version,
    signal_rank_key,
)

MetricRow = tuple[SignalOutcome, SecuritySignalSnapshot, Security]
Candidate = tuple[SecuritySignalSnapshot, Security]


def _entry_key(row: MetricRow) -> tuple[int, int, datetime]:
    outcome, snapshot, security = row
    timezone = security.timezone or {
        "A": "Asia/Shanghai",
        "HK": "Asia/Hong_Kong",
        "US": "America/New_York",
    }.get(security.market, "UTC")
    baseline = ensure_aware(outcome.baseline_at or snapshot.as_of).astimezone(
        ZoneInfo(timezone)
    )
    return security.id, snapshot.horizon, baseline.replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def _period_key(row: MetricRow) -> tuple[str, int, datetime]:
    return row[2].market, row[1].horizon, _entry_key(row)[2]


def _entry_ranks(
    rows: list[MetricRow], candidates: list[Candidate],
) -> dict[SecuritySignalSnapshot, int | None]:
    """Replay known states at each entry open, including candidates without outcomes."""
    if not rows:
        return {}
    periods: dict[tuple[str, int], dict[datetime, list[MetricRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        market, horizon, day = _period_key(row)
        periods[market, horizon][day].append(row)
    histories: dict[tuple[str, int], list[Candidate]] = defaultdict(list)
    for snapshot, security in candidates:
        histories[security.market, snapshot.horizon].append((snapshot, security))

    ranks: dict[SecuritySignalSnapshot, int | None] = {}
    for key, days in periods.items():
        history = sorted(histories[key], key=lambda pair: ensure_aware(pair[0].as_of))
        latest: dict[int, SecuritySignalSnapshot] = {}
        index = 0
        for day in sorted(days):
            entries = days[day]
            cutoff = min(ensure_aware(out.baseline_at or snap.as_of) for out, snap, _ in entries)
            while index < len(history) and ensure_aware(history[index][0].as_of) < cutoff:
                snapshot, security = history[index]
                latest[security.id] = snapshot
                index += 1
            # Some legacy outcomes explicitly entered at the snapshot timestamp.
            for _, snapshot, security in entries:
                if ensure_aware(snapshot.as_of) == cutoff:
                    latest[security.id] = snapshot
            positions: dict[SecuritySignalSnapshot, int] = {}
            for side in ("bullish", "bearish"):
                ordered = sorted((snap for snap in latest.values()
                                  if snap.direction == side and snap.rank is not None),
                                 key=signal_rank_key)
                positions.update((snap, rank) for rank, snap in enumerate(ordered, 1))
            for _, snapshot, security in entries:
                if latest.get(security.id) is snapshot:
                    ranks[snapshot] = positions.get(snapshot)
    return ranks


def _correlation(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    left_mean = sum(left for left, _ in pairs) / len(pairs)
    right_mean = sum(right for _, right in pairs) / len(pairs)
    numerator = sum((left - left_mean) * (right - right_mean) for left, right in pairs)
    left_scale = sqrt(sum((left - left_mean) ** 2 for left, _ in pairs))
    right_scale = sqrt(sum((right - right_mean) ** 2 for _, right in pairs))
    return numerator / (left_scale * right_scale) if left_scale and right_scale else None


def _average_ranks(values: list[float]) -> list[float]:
    """Return one-based average ranks, including deterministic tie handling."""
    result = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=lambda index: (values[index], index))
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2
        for position in range(start, end):
            result[ordered[position]] = average_rank
        start = end
    return result


def _rank_ic_summary(rows: list[MetricRow]) -> dict[str, Any]:
    """Summarize Qlib-style cross-sectional Spearman Rank IC without annualization."""
    cross_sections: dict[tuple[str, int, datetime], list[MetricRow]] = defaultdict(list)
    for row in rows:
        outcome, snapshot, security = row
        cross_sections[(security.market, snapshot.horizon, _entry_key(row)[2])].append(row)

    period_values: list[float] = []
    for period_rows in cross_sections.values():
        if len(period_rows) < 3:
            continue
        scores = [float(snapshot.score) for _, snapshot, _ in period_rows]
        returns = [float(outcome.excess_return_pct) for outcome, _, _ in period_rows]
        correlation = _correlation(
            list(zip(_average_ranks(scores), _average_ranks(returns), strict=True))
        )
        if correlation is not None:
            period_values.append(correlation)

    periods = len(period_values)
    mean = sum(period_values) / periods if periods else None
    standard_deviation = (
        sqrt(sum((value - mean) ** 2 for value in period_values) / (periods - 1))
        if periods >= 2 and mean is not None
        else None
    )
    return {
        "rank_ic_mean": mean,
        "rank_ic_std": standard_deviation,
        "rank_icir": (
            mean / standard_deviation
            if mean is not None
            and standard_deviation is not None
            and standard_deviation != 0.0
            else None
        ),
        "rank_ic_positive_rate": (
            sum(value > 0 for value in period_values) / periods if periods else None
        ),
        "rank_ic_periods": periods,
    }


def _summarize(
    rows: list[MetricRow],
    rank_ic_rows: list[MetricRow],
    ranks: dict[SecuritySignalSnapshot, int | None],
) -> dict[str, Any]:
    n = len(rows)
    limit_rows = [
        outcome.limit_up_hit
        for outcome, _, security in rows
        if security.market == "A" and outcome.limit_up_hit is not None
    ]
    rank_groups: dict[tuple[Any, ...], list[tuple[float, float]]] = defaultdict(list)
    directional_returns = []
    for row in rows:
        outcome, snapshot, _ = row
        sign = {"bullish": 1, "bearish": -1}.get(snapshot.direction)
        if sign is not None:
            aligned = sign * outcome.excess_return_pct
            directional_returns.append(aligned)
            rank = ranks[snapshot]
            if rank is not None:
                rank_groups[(*_period_key(row), snapshot.direction)].append(
                    (float(rank), aligned)
                )
    correlations = [-value for pairs in rank_groups.values()
                    if (value := _correlation(pairs)) is not None]
    return {
        "sample_size": n,
        "decision_periods": len({_period_key(row) for row in rows}),
        "distinct_entry_date_count": len({_entry_key(row)[2].date() for row in rows}),
        "direction_hits": sum(outcome.correct for outcome, _, _ in rows),
        "hit_rate": sum(int(outcome.correct) for outcome, _, _ in rows) / n if n else None,
        "average_excess_return_pct": (
            sum(outcome.excess_return_pct for outcome, _, _ in rows) / n if n else None
        ),
        "average_directional_excess_return_pct": (
            sum(directional_returns) / len(directional_returns) if directional_returns else None
        ),
        "rank_correlation": sum(correlations) / len(correlations) if correlations else None,
        "rank_correlation_periods": len(correlations),
        "limit_up_hit_rate": (
            sum(int(value) for value in limit_rows) / len(limit_rows) if limit_rows else None
        ),
        **_rank_ic_summary(rank_ic_rows),
    }


def _version_metrics(
    raw_rows: list[MetricRow], top_k: int, candidates: list[Candidate] | None = None,
    security_id: int | None = None, since: datetime | None = None,
) -> dict[str, Any]:
    ranks = _entry_ranks(raw_rows, candidates if candidates is not None else [
        (snapshot, security) for _, snapshot, security in raw_rows
    ])
    all_rows = [
        row for row in raw_rows if row[1] in ranks
        and (security_id is None or row[2].id == security_id)
        and (since is None or ensure_aware(row[1].as_of) >= ensure_aware(since))
    ]
    rows = [row for row in all_rows if (rank := ranks[row[1]]) is not None and rank <= top_k]
    markets = {
        name: _summarize(
            [row for row in rows if row[2].market == name],
            [row for row in all_rows if row[2].market == name],
            ranks,
        )
        for name in ("A", "HK", "US")
    }
    return {
        **_summarize(rows, all_rows, ranks),
        "top_k": top_k,
        "top_k_scope": "per_market_horizon_direction",
        "scoring_version": SCORING_VERSION,
        "evidence": (
            "sufficient"
            if len(rows) >= 30 and len({_period_key(row) for row in rows}) >= 20
            else "insufficient"
        ),
        "by_market": markets,
        "by_direction": {
            side: _summarize([row for row in rows if row[1].direction == side],
                             [row for row in all_rows if row[1].direction == side], ranks)
            for side in ("bullish", "bearish")
        },
        "ranking_note": (
            "Top-K 按市场、周期、入场日和方向，以入场时各股最新可用快照排序。"
            "排序相关性在市场、周期、入场日和方向内计算后平均；看空按下跌幅度排序。"
            "方向折算超额变化为方向符号乘标的超额收益，不是做空、减仓或组合收益。"
        ),
    }


def _counterfactual_coverage(
    session: Session, security_id: int | None, market: str | None, horizon: int | None,
    since: datetime | None,
) -> dict[str, Any]:
    snapshot, outcome = ActionDecisionSnapshot, ActionEvaluationResult
    frozen, result = snapshot.inputs, outcome.payload
    # Report the first missing requirement per frozen scenario, in calibration order.
    reason = case(
        (func.coalesce(frozen[("action_counterfactual", "recording_version")].as_string(), "")
         != action_counterfactual.RECORDING_VERSION, "legacy_recording"),
        (frozen[("action_counterfactual", "status")].as_string() == "unavailable",
         func.coalesce(frozen[("action_counterfactual", "reasons", 0, "code")].as_string(),
                       "inputs_missing")),
        (outcome.id.is_(None), "pending"),
        (func.coalesce(result[("action_counterfactual", "evaluation_version")].as_string(), "")
         != action_counterfactual.EVALUATION_VERSION, "legacy_evaluation"),
        (result[("action_counterfactual", "status")].as_string() == "complete", "complete"),
        else_=func.coalesce(result[("action_counterfactual", "reasons", 0, "code")].as_string(),
                            "outcome_missing"),
    ).label("scenario_status")
    query = select(reason, func.count()).select_from(snapshot).outerjoin(
        outcome, outcome.snapshot_id == snapshot.id,
    ).group_by(reason)
    if security_id is not None:
        query = query.where(snapshot.security_id == security_id)
    if market:
        query = query.where(snapshot.market == market)
    if horizon:
        query = query.where(snapshot.horizon == horizon)
    if since:
        query = query.where(snapshot.as_of >= ensure_aware(since))
    counts = dict(session.execute(query).tuples().all())
    labels = {**action_counterfactual.REASONS, "inputs_missing": "冻结的情景输入不完整",
              "pending": "尚无到期验证结果", "outcome_missing": "验证缺少可比结果"}
    return {"total_snapshot_count": sum(counts.values()),
            "complete_count": counts.get("complete", 0),
            "gaps": [{"code": code, "reason": labels.get(code, code), "count": count}
                     for code, count in sorted(counts.items()) if code != "complete"]}


def build_metrics(
    session: Session,
    security_id: int | None = None,
    market: str | None = None,
    horizon: int | None = None,
    since: datetime | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    if not 1 <= top_k <= 100:
        raise ValueError("top_k 必须介于 1 和 100")
    query = (
        select(SecuritySignalSnapshot, Security, SignalOutcome)
        .join(SecuritySignalSnapshot.security)
        .outerjoin(SecuritySignalSnapshot.outcome)
    )
    if market:
        query = query.where(Security.market == market)
    if horizon:
        query = query.where(SecuritySignalSnapshot.horizon == horizon)
    versions: dict[str, list[MetricRow]] = {"legacy-v1": [], EVALUATION_VERSION: []}
    candidates: dict[tuple[str, str, str], list[Candidate]] = defaultdict(list)
    withdrawals: list[Candidate] = []
    for snapshot, security, outcome in session.execute(query):
        components = snapshot.components or {}
        if "decision_score" not in components:
            continue
        key = (evidence_rule_version(components), freshness_rule_version(components),
               scoring_rule_version(components))
        if (snapshot.direction == "neutral" and not snapshot.evidence_event_ids
                and components.get("events") == []):
            # A withdrawal clears the security even if the scorer has since been upgraded.
            withdrawals.append((snapshot, security))
        else:
            candidates[key].append((snapshot, security))
        if outcome is not None:
            versions.setdefault(outcome.evaluation_version, []).append(
                (outcome, snapshot, security)
            )
    grouped = {}
    for version, rows in versions.items():
        rule_rows: dict[str, list[MetricRow]] = {"legacy-v1": [], EVIDENCE_RULE_VERSION: []}
        for row in rows:
            rule_rows.setdefault(evidence_rule_version(row[1].components), []).append(row)
        by_rule = {}
        primary_freshness = (
            FRESHNESS_RULE_VERSION if version == EVALUATION_VERSION
            else LEGACY_FRESHNESS_RULE_VERSION
        )
        for rule, items in rule_rows.items():
            freshness_rows: dict[str, list[MetricRow]] = {
                LEGACY_FRESHNESS_RULE_VERSION: [], FRESHNESS_RULE_VERSION: [],
            }
            for row in items:
                freshness_rows.setdefault(freshness_rule_version(row[1].components), []).append(row)
            by_freshness = {}
            for freshness, records in freshness_rows.items():
                by_score_rows: dict[str, list[MetricRow]] = {SCORING_VERSION: []}
                for record in records:
                    by_score_rows.setdefault(scoring_rule_version(record[1].components), []).append(
                        record
                    )
                by_scoring = {
                    score_version: {
                        **_version_metrics(
                            score_rows, top_k, candidates[rule, freshness, score_version]
                            + withdrawals,
                            security_id, since,
                        ),
                        "scoring_version": score_version,
                        "evidence_rule_version": rule,
                        "evaluation_version": version,
                        "freshness_rule_version": freshness,
                    }
                    for score_version, score_rows in by_score_rows.items()
                }
                by_freshness[freshness] = {
                    **by_scoring[SCORING_VERSION], "by_scoring_version": by_scoring,
                }
            by_rule[rule] = {
                **by_freshness[primary_freshness], "by_freshness_rule_version": by_freshness,
            }
        primary_rule = EVIDENCE_RULE_VERSION if version == EVALUATION_VERSION else "legacy-v1"
        grouped[version] = {**by_rule[primary_rule], "by_evidence_rule_version": by_rule}
    return {
        **grouped[EVALUATION_VERSION],
        "by_evaluation_version": grouped,
        "action_counterfactual": _counterfactual_coverage(
            session, security_id, market, horizon, since,
        ),
    }
