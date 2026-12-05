"""Point-in-time financial periods and comparable, pre-release expectations."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, or_, select, tuple_
from sqlalchemy.orm import Session

from ..models import Security
from ..research_data_models import (
    ResearchCalendarRevision,
    ResearchExpectation,
    ResearchFinancialFact,
)

_ADDITIVE = {
    "revenue",
    "revenues",
    "revenuefromcontractwithcustomerexcludingassessedtax",
    "salesrevenuenet",
    "netincomeloss",
    "profitloss",
    "netincome",
    "operatingincomeloss",
    "netcashprovidedbyusedinoperatingactivities",
    "paymentstoacquirepropertyplantandequipment",
    "grossprofit",
    "costofrevenue",
    "costofgoodsandservicessold",
}
SUMMARY_METRIC_LIMIT = 24
SUMMARY_SURPRISE_LIMIT = 20
SUMMARY_EVENT_LIMIT = 20


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _kind(fact: ResearchFinancialFact) -> str:
    if fact.period_start is None:
        return "instant_or_unspecified"
    days = (fact.period_end - fact.period_start).days + 1
    if 80 <= days <= 100:
        return "quarter"
    if 330 <= days <= 380:
        return "annual"
    if 170 <= days <= 195:
        return "half_year"
    if 150 <= days <= 200 or 240 <= days <= 290:
        return "ytd"
    return "unknown"


def _fact(fact: ResearchFinancialFact) -> dict[str, Any]:
    return {
        "fact_id": fact.id,
        "value": fact.value,
        "unit": fact.unit,
        "period_start": fact.period_start.isoformat() if fact.period_start else None,
        "period_end": fact.period_end.isoformat(),
        "period_kind": _kind(fact),
        "accession": fact.accession,
        "source_url": fact.source_url,
        "available_at": _utc(fact.available_at).isoformat(),
        "observed_at": _utc(fact.observed_at).isoformat(),
    }


def _unknown(reason: str) -> dict[str, Any]:
    return {"status": "unknown", "value": None, "reason": reason}


def _ttm(facts: list[ResearchFinancialFact], concept: str) -> dict[str, Any]:
    leaf = concept.rsplit(":", 1)[-1].lower().replace("_", "")
    if leaf not in _ADDITIVE:
        return _unknown("该指标未确认可跨季度相加；存量、比例和每股指标不自动计算 TTM")
    quarters = sorted(
        (item for item in facts if _kind(item) == "quarter"),
        key=lambda item: item.period_end,
        reverse=True,
    )
    current_end = max(item.period_end for item in facts)
    for last in quarters:
        if last.period_end != current_end:
            continue
        chain = [last]
        while len(chain) < 4:
            start = chain[-1].period_start
            assert start is not None
            previous = next(
                (item for item in quarters if item.period_end == start - timedelta(days=1)), None
            )
            if previous is None:
                break
            chain.append(previous)
        if len(chain) == 4:
            first_start = chain[-1].period_start
            assert first_start is not None
            days = (last.period_end - first_start).days + 1
            if 330 <= days <= 380:
                return {
                    "status": "available",
                    "value": sum(item.value for item in chain),
                    "method": "four_contiguous_quarters",
                    "period_start": first_start.isoformat(),
                    "period_end": last.period_end.isoformat(),
                    "components": [_fact(item) for item in reversed(chain)],
                }
    annuals = [item for item in facts if _kind(item) == "annual"]
    ytds = sorted(
        (item for item in facts if _kind(item) in {"quarter", "half_year", "ytd"}),
        key=lambda item: item.period_end,
        reverse=True,
    )
    for current in ytds:
        if current.period_end != current_end:
            continue
        assert current.period_start is not None
        for annual in annuals:
            if annual.period_end != current.period_start - timedelta(days=1):
                continue
            for prior in ytds:
                if prior.period_start != annual.period_start or prior.period_start is None:
                    continue
                if prior.period_end >= annual.period_end:
                    continue
                current_days = (current.period_end - current.period_start).days
                prior_days = (prior.period_end - prior.period_start).days
                if abs(current_days - prior_days) > 7:
                    continue
                start = prior.period_end + timedelta(days=1)
                if not 330 <= (current.period_end - start).days + 1 <= 380:
                    continue
                return {
                    "status": "available",
                    "value": annual.value + current.value - prior.value,
                    "method": "annual_plus_current_ytd_minus_prior_ytd",
                    "period_start": start.isoformat(),
                    "period_end": current.period_end.isoformat(),
                    "components": [_fact(annual), _fact(current), _fact(prior)],
                }
    return _unknown("缺少四个连续且不重叠的季度，或可比全年及同期累计期间")


def _financial_metrics(facts: list[ResearchFinancialFact]) -> list[dict[str, Any]]:
    versions: dict[tuple[Any, ...], ResearchFinancialFact] = {}
    for fact in sorted(
        facts,
        key=lambda item: (_utc(item.available_at), _utc(item.observed_at), item.id),
        reverse=True,
    ):
        if not math.isfinite(fact.value) or (
            fact.period_start and fact.period_start > fact.period_end
        ):
            continue
        key = (fact.source, fact.concept, fact.unit, fact.period_start, fact.period_end)
        versions.setdefault(key, fact)
    groups: dict[tuple[str, str, str], list[ResearchFinancialFact]] = defaultdict(list)
    for fact in versions.values():
        groups[(fact.source, fact.concept, fact.unit)].append(fact)
    metrics = []
    for (source, concept, unit), group in sorted(groups.items()):
        group.sort(
            key=lambda item: (item.period_end, _utc(item.available_at), item.id), reverse=True
        )
        quarters = [item for item in group if _kind(item) == "quarter"]
        quarter = (
            {"status": "available", **_fact(quarters[0])}
            if quarters
            else _unknown("没有合法起止日期的单季度事实；未使用 FY/FP 标签推断")
        )
        metrics.append(
            {
                "source": source,
                "concept": concept,
                "unit": unit,
                "latest": _fact(group[0]),
                "quarter": quarter,
                "ttm": _ttm(group, concept),
                "periods_count": len(group),
            }
        )
    return metrics


def _period(details: dict[str, Any]) -> str:
    explicit = details.get("financial_period")
    if isinstance(explicit, str) and explicit:
        return explicit
    year, quarter = details.get("year"), details.get("quarter")
    if isinstance(year, int) and isinstance(quarter, int) and 1 <= quarter <= 4:
        return f"{year}Q{quarter}"
    return ""


def _boundary(event: ResearchCalendarRevision, metric: str | None = None) -> datetime:
    actual_published = event.details.get(f"{metric}_published_at") if metric else None
    actual_published = actual_published or event.details.get("actual_published_at")
    if isinstance(actual_published, str):
        try:
            parsed = datetime.fromisoformat(actual_published.replace("Z", "+00:00"))
            if parsed.tzinfo is not None and parsed.utcoffset() is not None:
                return parsed.astimezone(UTC)
        except ValueError:
            pass
    if event.scheduled_at is not None:
        return _utc(event.scheduled_at)
    return datetime.combine(event.scheduled_date, time.min, ZoneInfo(event.timezone)).astimezone(
        UTC
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _known_unit(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = " ".join(value.casefold().split())
    tokens = set(re.findall(r"[^\W_]+", normalized))
    placeholders = {
        "unknown", "unspecified", "unverified", "undefined", "missing", "none", "null",
        "na", "tbd", "未知", "不详", "未确认", "未核实", "未提供", "待确认",
    }
    return bool(tokens) and not tokens.intersection(placeholders) and not any(
        marker in normalized.replace("_", " ")
        for marker in ("n/a", "n.a.", "not available", "not reported", "not specified", "not known")
    )


def missing_expectation_basis(metric: str, unit: str | None) -> list[str]:
    text = str(unit or "").strip()
    currency, _, per_share = text.partition("/")
    missing = []
    if not _known_unit(currency):
        missing.append("报告币种")
    if metric.lower() == "eps" and not _known_unit(per_share):
        missing.append("每股口径")
    if not missing and not _known_unit(text):
        missing.append("金额单位")
    return missing


def _surprises(
    calendars: list[ResearchCalendarRevision],
    expectations: list[ResearchExpectation],
) -> list[dict[str, Any]]:
    by_id = {event.id: event for event in calendars}
    groups: dict[str, list[ResearchCalendarRevision]] = defaultdict(list)
    for event in calendars:
        groups[event.event_key].append(event)
    result = []
    for event_key, history in groups.items():
        event = max(history, key=lambda item: item.revision)
        if event.event_type != "earnings" or event.status == "cancelled":
            continue
        period = _period(event.details)
        for metric, actual_key, unit_key in (
            ("eps", "epsActual", "eps_unit"),
            ("revenue", "revenueActual", "revenue_unit"),
        ):
            actual = _number(event.details.get(actual_key))
            if actual is None:
                continue
            unit = event.details.get(unit_key)
            item: dict[str, Any] = {
                "event_key": event_key,
                "calendar_revision_id": event.id,
                "metric": metric,
                "financial_period": period or None,
                "unit": unit,
                "actual": actual,
                "expected": None,
                "difference": None,
                "surprise_pct": None,
                "status": "unknown",
                "reason": "没有可比且在发布前存档的预期",
                "source_url": event.details.get(f"{metric}_source_url") or event.source_url,
                "actual_published_at": event.details.get(f"{metric}_published_at")
                or event.details.get("actual_published_at"),
            }
            matching = [row for row in expectations if row.event_key == event_key
                        and row.metric.lower() == metric and (not period or not row.financial_period
                                                               or row.financial_period == period)]
            if matching:
                recorded = max(matching, key=lambda row: (
                    row.is_pre_release, _utc(row.observed_at), row.id,
                ))
                missing = missing_expectation_basis(metric, recorded.unit)
                item.update(expectation_status="missing_basis" if missing else "recorded",
                            recorded_expectation={"value": recorded.value, "unit": recorded.unit,
                                                  "financial_period": recorded.financial_period,
                                                  "is_pre_release": recorded.is_pre_release},
                            missing_fields=missing)
                if missing:
                    item["reason"] = "预期存在但缺单位口径 · " + "、".join(missing)
            missing_actual = missing_expectation_basis(metric, unit)
            if not period:
                missing_actual.append("财务期间")
            if missing_actual:
                item["reason"] = (item["reason"] + "。" if matching else "") + (
                    "实际值待核对报告单位或期间 · " + "、".join(missing_actual))
                result.append(item)
                continue
            actual_records = [
                record for record in history if _number(record.details.get(actual_key)) is not None
            ]
            first_actual_known = min(
                max(_utc(record.available_at), _utc(record.observed_at))
                for record in actual_records
            )
            first_actual_boundary = min(_boundary(record, metric) for record in actual_records)
            eligible = []
            for expected in expectations:
                origin = by_id.get(expected.calendar_revision_id)
                if (
                    expected.event_key != event_key
                    or expected.metric.lower() != metric
                    or expected.financial_period != period
                    or missing_expectation_basis(metric, expected.unit)
                    or expected.unit != unit
                    or not expected.is_pre_release
                    or origin is None
                    or not math.isfinite(expected.value)
                    or (_period(origin.details) and _period(origin.details) != period)
                ):
                    continue
                known_at = max(_utc(expected.observed_at), _utc(expected.available_at))
                if known_at < max(_utc(origin.observed_at), _utc(origin.available_at)):
                    continue
                boundary = min(
                    _boundary(event, metric), _boundary(origin, metric), first_actual_known,
                    first_actual_boundary,
                )
                if known_at >= boundary:
                    continue
                # A revised calendar must not make post-release data look pre-release.
                if any(
                    _number(origin.details.get(key)) is not None
                    for key in ("epsActual", "revenueActual")
                ):
                    continue
                eligible.append(expected)
            if eligible:
                expected = max(
                    eligible,
                    key=lambda row: (_utc(row.observed_at), _utc(row.available_at), row.id),
                )
                delta = actual - expected.value
                item.update(
                    {
                        "status": "available",
                        "expectation_status": "comparable", "missing_fields": [],
                        "recorded_expectation": {
                            "value": expected.value, "unit": expected.unit,
                            "financial_period": period, "is_pre_release": True,
                        },
                        "expected": expected.value,
                        "difference": delta,
                        "surprise_pct": delta / abs(expected.value) * 100
                        if expected.value != 0
                        else None,
                        "reason": "预期为零，仅比较绝对差值"
                        if expected.value == 0
                        else "同口径发布前预期",
                        "expectation_id": expected.id,
                        "estimate_kind": expected.estimate_kind,
                        "expectation_observed_at": _utc(expected.observed_at).isoformat(),
                        "expectation_source_url": expected.source_url,
                    }
                )
            result.append(item)
    return result


def _summary_fact_inputs(
    session: Session, security_id: int, current: datetime,
) -> tuple[list[ResearchFinancialFact], list[tuple[str, str, str]], int]:
    from .analysis_context import _metric_priority

    fact = ResearchFinancialFact
    versions = select(
        fact.id, fact.source, fact.concept, fact.unit, fact.period_end, fact.available_at,
        func.row_number().over(
            partition_by=(fact.source, fact.concept, fact.unit, fact.period_start, fact.period_end),
            order_by=(fact.available_at.desc(), fact.observed_at.desc(), fact.id.desc()),
        ).label("version_rank"),
    ).where(
        fact.security_id == security_id, fact.observed_at <= current, fact.available_at <= current,
        fact.period_end <= current.date(), fact.value > float("-inf"), fact.value < float("inf"),
        or_(fact.period_start.is_(None), fact.period_start <= fact.period_end),
    ).subquery()
    groups = select(
        versions.c.source, versions.c.concept, versions.c.unit,
        versions.c.period_end, versions.c.available_at,
        func.row_number().over(
            partition_by=(versions.c.source, versions.c.concept, versions.c.unit),
            order_by=(versions.c.period_end.desc(), versions.c.available_at.desc(),
                      versions.c.id.desc()),
        ).label("group_rank"),
    ).where(versions.c.version_rank == 1).subquery()
    # Only group metadata is loaded before selection; excluded groups' fact rows and
    # superseded revisions never enter the web request's identity map.
    candidates = list(session.execute(select(
        groups.c.source, groups.c.concept, groups.c.unit,
        groups.c.period_end, groups.c.available_at,
    ).where(groups.c.group_rank == 1)))
    candidates.sort(key=lambda row: (
        _metric_priority({"concept": row.concept}), -row.period_end.toordinal(),
        -_utc(row.available_at).timestamp(), row.concept, row.source, row.unit,
    ))
    selected = []
    covered = set()
    for row in candidates:
        category = _metric_priority({"concept": row.concept})
        if category < 6 and category not in covered:
            selected.append(row)
            covered.add(category)
    selected.extend(row for row in candidates if row not in selected)
    keys = [(row.source, row.concept, row.unit) for row in selected[:SUMMARY_METRIC_LIMIT]]
    if not keys:
        return [], keys, len(candidates)
    facts = list(session.scalars(select(fact).where(
        fact.id.in_(select(versions.c.id).where(versions.c.version_rank == 1)),
        tuple_(fact.source, fact.concept, fact.unit).in_(keys),
    )))
    return facts, keys, len(candidates)


def _summary_surprise_inputs(
    session: Session, security_id: int, current: datetime,
) -> tuple[list[ResearchCalendarRevision], list[ResearchExpectation], list[str], int, int]:
    calendar = ResearchCalendarRevision
    latest = select(
        calendar.event_key, calendar.event_type, calendar.status, calendar.scheduled_date,
        calendar.available_at, calendar.observed_at,
        calendar.details["epsActual"].label("eps_actual"),
        calendar.details["revenueActual"].label("revenue_actual"),
        func.json_type(calendar.details, "$.epsActual").label("eps_type"),
        func.json_type(calendar.details, "$.revenueActual").label("revenue_type"),
        func.row_number().over(
            partition_by=calendar.event_key, order_by=calendar.revision.desc(),
        ).label("revision_rank"),
    ).where(
        calendar.security_id == security_id, calendar.observed_at <= current,
        calendar.available_at <= current,
    ).subquery()
    candidates = list(session.execute(select(
        latest.c.event_key, latest.c.eps_actual, latest.c.revenue_actual,
        latest.c.eps_type, latest.c.revenue_type,
    ).where(
        latest.c.revision_rank == 1, latest.c.event_type == "earnings",
        latest.c.status != "cancelled",
    ).order_by(
        latest.c.scheduled_date.desc(), latest.c.available_at.desc(),
        latest.c.observed_at.desc(), latest.c.event_key,
    )))
    # SQLite projects JSON booleans as 0/1; retain their type so summary counts
    # follow the same numeric validation as the full JSON calculation.
    actual_counts = [(row, sum(
        kind not in {"true", "false"} and _number(value) is not None
        for value, kind in ((row.eps_actual, row.eps_type),
                            (row.revenue_actual, row.revenue_type))
    )) for row in candidates]
    reported = [(row, count) for row, count in actual_counts if count]
    keys = [row.event_key for row, _count in reported[:SUMMARY_EVENT_LIMIT]]
    total_surprises = sum(count for _row, count in reported)
    if not keys:
        return [], [], keys, len(reported), total_surprises
    calendars = list(session.scalars(select(calendar).where(
        calendar.security_id == security_id, calendar.event_key.in_(keys),
        calendar.observed_at <= current, calendar.available_at <= current,
    )))
    expectations = list(session.scalars(select(ResearchExpectation).where(
        ResearchExpectation.security_id == security_id, ResearchExpectation.event_key.in_(keys),
        ResearchExpectation.observed_at <= current, ResearchExpectation.available_at <= current,
    )))
    return calendars, expectations, keys, len(reported), total_surprises


def get_financial_research(
    session: Session,
    security_id: int,
    now: datetime | None = None,
    *,
    summary: bool = False,
) -> dict[str, Any]:
    security = session.get(Security, security_id)
    if security is None:
        raise ValueError("证券不存在")
    current = now or datetime.now(UTC)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("查询时间必须包含时区")
    current = current.astimezone(UTC)
    if summary:
        facts, metric_keys, metric_count = _summary_fact_inputs(session, security_id, current)
        calendars, expectations, event_keys, event_count, surprise_count = _summary_surprise_inputs(
            session, security_id, current,
        )
    else:
        facts = list(session.scalars(select(ResearchFinancialFact).where(
            ResearchFinancialFact.security_id == security_id,
            ResearchFinancialFact.observed_at <= current,
            ResearchFinancialFact.available_at <= current,
            ResearchFinancialFact.period_end <= current.date(),
        )))
        calendars = list(session.scalars(select(ResearchCalendarRevision).where(
            ResearchCalendarRevision.security_id == security_id,
            ResearchCalendarRevision.observed_at <= current,
            ResearchCalendarRevision.available_at <= current,
        )))
        expectations = list(session.scalars(select(ResearchExpectation).where(
            ResearchExpectation.security_id == security_id,
            ResearchExpectation.observed_at <= current,
            ResearchExpectation.available_at <= current,
        )))
    metrics = _financial_metrics(facts)
    surprises = _surprises(calendars, expectations)
    metadata: dict[str, Any] = {}
    if summary:
        metric_order = {key: index for index, key in enumerate(metric_keys)}
        metrics.sort(key=lambda row: metric_order[(row["source"], row["concept"], row["unit"])])
        event_order = {key: index for index, key in enumerate(event_keys)}
        surprises.sort(key=lambda row: (event_order[row["event_key"]], row["metric"]))
        surprises = surprises[:SUMMARY_SURPRISE_LIMIT]
        metadata = {
            "summary": True,
            "counts": {
                "metrics": metric_count, "metrics_shown": len(metrics),
                "surprise_events": event_count, "surprise_events_shown": len(event_keys),
                "surprises": surprise_count, "surprises_shown": len(surprises),
            },
            "truncated": {
                "metrics": metric_count > len(metrics),
                "surprises": surprise_count > len(surprises),
            },
            "limits": {"metrics": SUMMARY_METRIC_LIMIT, "surprises": SUMMARY_SURPRISE_LIMIT,
                       "surprise_events": SUMMARY_EVENT_LIMIT},
        }
    gaps = []
    if not metrics:
        gaps.append("暂无当时可见的财务事实")
    if not any(item["ttm"]["status"] == "available" for item in metrics):
        gaps.append(
            "当前摘要未包含满足期间连续性与指标可加性的 TTM 输入；可查看完整财务资料"
            if summary and metadata["truncated"]["metrics"]
            else "缺少满足期间连续性与指标可加性的 TTM 输入"
        )
    if not any(item["status"] == "available" for item in surprises):
        gaps.append(
            "当前摘要暂无可比预期；可查看完整预期差资料"
            if summary and metadata["truncated"]["surprises"]
            else "暂无同期间、同单位且发布前存档的可比预期"
        )
    return {
        "security_id": security_id,
        "as_of": current.isoformat(),
        "metrics": metrics,
        "surprises": surprises,
        "gaps": gaps,
        **metadata,
    }
