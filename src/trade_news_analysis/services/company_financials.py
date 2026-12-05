"""Comparable company periods; no extrapolation, news scoring, or model calls."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ..research_data_models import ResearchFinancialFact

METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "revenue": ("收入", (
        "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "Revenue",
        "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
    )),
    "net_income": ("净利润", (
        "NetIncomeLoss", "ProfitLoss", "ProfitLossAttributableToOwnersOfParent",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    )),
    "operating_cash_flow": ("经营现金流", (
        "NetCashProvidedByUsedInOperatingActivities", "CashFlowsFromUsedInOperatingActivities",
    )),
    "diluted_shares": ("稀释加权平均股数", (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "AdjustedWeightedAverageShares",
    )),
    "shares_outstanding": ("期末总股本", ("SharesOutstanding",)),
}
PERIOD_LABELS = {"quarter": "单季度", "half_year": "半年度", "nine_month": "九个月累计",
                 "annual": "年度", "instant": "期末"}
STATUS_LABELS = {
    "supporting": "经营指标改善", "weakening": "经营指标走弱", "mixed": "经营表现分化",
    "insufficient_data": "资料不足", "not_applicable": "不适用公司经营指标",
    "partial": "已获得部分经营证据",
}
MONEY_UNITS = {
    "USD", "EUR", "CNY", "HKD", "JPY", "GBP", "CAD", "AUD", "CHF", "SGD", "KRW", "TWD",
    "INR", "BRL", "MXN", "NZD", "SEK", "NOK", "DKK", "ZAR", "ILS", "SAR", "AED",
}


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def metric_key(concept: str) -> str | None:
    leaf = concept.rsplit(":", 1)[-1]
    return next((key for key, (_label, names) in METRICS.items() if leaf in names), None)


def duration_kind(days: int) -> str | None:
    if 80 <= days <= 100:
        return "quarter"
    if 170 <= days <= 195:
        return "half_year"
    if 255 <= days <= 290:
        return "nine_month"
    if 330 <= days <= 380:
        return "annual"
    return None


def period_kind(fact: ResearchFinancialFact) -> str | None:
    if fact.period_start is None:
        return "instant" if metric_key(fact.concept) == "shares_outstanding" else None
    return duration_kind((fact.period_end - fact.period_start).days + 1)


def fact_payload(fact: ResearchFinancialFact, revisions: int) -> dict[str, Any]:
    return {
        "fact_id": fact.id, "value": fact.value, "unit": fact.unit,
        "source": fact.source, "source_url": fact.source_url, "concept": fact.concept,
        "period_start": fact.period_start.isoformat() if fact.period_start else None,
        "period_end": fact.period_end.isoformat(), "period_kind": period_kind(fact),
        "fiscal_period": fact.fiscal_period,
        "available_at": utc(fact.available_at).isoformat(), "accession": fact.accession,
        "revisions_count": revisions,
    }


def _comparison(
    current: dict[str, Any], previous: dict[str, Any] | None, *, diluted: bool,
) -> dict[str, Any]:
    if previous is None:
        return {"status": "unknown", "change": None, "change_pct": None,
                "baseline": None, "signal": "insufficient_data", "note": "缺少同口径可比期间"}
    value, base = float(current["value"]), float(previous["value"])
    delta = value - base
    pct = delta / base * 100 if base > 0 else None
    if base <= 0:
        note = "基期非正，不计算增长百分比；按金额变化区分亏损收窄、扩大或扭亏"
    else:
        note = "同来源、同指标、同单位且期间长度可比"
    signal = "supporting" if (delta < 0 if diluted else delta > 0) else "weakening"
    if math.isclose(value, base, rel_tol=1e-9, abs_tol=1e-9):
        signal = "mixed"
    warning = "基期非正，仅比较金额变化" if base <= 0 else ""
    if pct is not None and abs(pct) >= 300:
        warning = "变动幅度达 300% 或以上，留意小基数放大效应"
    return {"status": "available", "change": delta, "change_pct": pct, "warning": warning,
            "baseline": previous, "signal": signal, "note": note}


def _period(
    facts: list[ResearchFinancialFact], key: str, kind: str,
) -> dict[str, Any]:
    relevant = [fact for fact in facts if period_kind(fact) == kind]
    empty = {"latest": None, "yoy": None, "previous": None, "history": [],
             "status": "insufficient_data", "gaps": ["没有合法起止日期的同口径期间事实"]}
    if not relevant:
        return empty
    versions: dict[tuple[Any, ...], list[ResearchFinancialFact]] = defaultdict(list)
    for fact in relevant:
        versions[(fact.source, fact.concept, fact.unit,
                  fact.period_start, fact.period_end)].append(fact)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for identity, values in versions.items():
        values.sort(key=lambda fact: (utc(fact.available_at), utc(fact.observed_at), fact.id),
                    reverse=True)
        groups[identity[:3]].append(fact_payload(values[0], len(values)))
    for series in groups.values():
        series.sort(key=lambda row: (row["period_end"], row["period_start"]), reverse=True)
    names = METRICS[key][1]
    ranked = sorted(groups.items(), key=lambda pair: (
        pair[1][0]["period_end"], pair[0][0] == "sec_companyfacts",
        -names.index(pair[0][1].rsplit(":", 1)[-1]),
        pair[0], pair[1][0]["period_start"],
    ), reverse=True)
    _identity, series = ranked[0]
    current = series[0]

    def conflicts_for(target: dict[str, Any] | None) -> list[dict[str, Any]]:
        if target is None:
            return []
        return [point for _group, points in ranked for point in points if (
            point["period_start"] == target["period_start"]
            and point["period_end"] == target["period_end"]
            and (point["unit"] != target["unit"] or not math.isclose(
                float(point["value"]), float(target["value"]), rel_tol=1e-6,
            ))
        )]

    conflicts = conflicts_for(current)
    if conflicts:
        note = "同期间存在不同单位或定义的数值，需确认口径"
        unknown = {"status": "unknown", "change": None, "change_pct": None,
                   "baseline": None, "signal": "insufficient_data", "note": note}
        return {**empty, "latest": current, "history": series[:8],
                "yoy": dict(unknown), "previous": dict(unknown),
                "alternatives": conflicts, "gaps": [note]}
    current_start = datetime.fromisoformat(current["period_start"] or current["period_end"]).date()
    current_end = datetime.fromisoformat(current["period_end"]).date()
    days = (current_end - current_start).days
    yoy, previous = None, None
    for candidate in series[1:]:
        start = datetime.fromisoformat(candidate["period_start"] or candidate["period_end"]).date()
        end = datetime.fromisoformat(candidate["period_end"]).date()
        comparable = abs((end - start).days - days) <= 7
        if comparable and 350 <= (current_start - start).days <= 380 and (
            350 <= (current_end - end).days <= 380
        ):
            yoy = yoy or candidate
        if comparable and (current_start - end).days == 1:
            previous = previous or candidate
    shares = key in {"diluted_shares", "shares_outstanding"}
    yoy_result = _comparison(current, yoy, diluted=shares)
    previous_result = _comparison(current, previous, diluted=shares)
    gaps = []
    for name, baseline, comparison in (
        ("同比", yoy, yoy_result), ("前期", previous, previous_result),
    ):
        alternatives = conflicts_for(baseline)
        if alternatives:
            note = f"{name}基期存在不同来源、定义或单位的冲突数值，暂不计算变化"
            comparison.update(status="unknown", change=None, change_pct=None,
                              signal="insufficient_data", note=note, alternatives=alternatives)
            gaps.append(note)
    if yoy is None:
        gaps.append("缺少上一年同期间、同来源、同指标和同单位事实")
    if previous is None:
        gaps.append("缺少紧邻的同长度前期；未用累计 YTD 或跨期数值代替")
    comparison_basis = "yoy"
    if yoy is None and previous_result["status"] == "available":
        comparison_basis = "previous"
    primary = yoy_result if comparison_basis == "yoy" else previous_result
    return {"latest": current, "yoy": yoy_result, "previous": previous_result,
            "comparison_basis": comparison_basis, "history": series[:8],
            "status": primary["signal"], "gaps": gaps}


def latest_period(metric: Mapping[str, Any]) -> dict[str, Any]:
    periods = [metric[kind] for kind in PERIOD_LABELS if kind in metric]
    return max(periods, key=lambda period: (period.get("latest") or {}).get("period_end", ""))


def build_fundamentals(
    facts: list[ResearchFinancialFact], *, fund: bool, market: str = "",
) -> dict[str, Any]:
    if fund:
        return {"status": "not_applicable", "label": STATUS_LABELS["not_applicable"],
                "summary": "该证券被识别为基金；公司营收、利润和 PE 不能代表基金持有逻辑。",
                "metrics": [], "gaps": ["需核对基金持仓、费用、跟踪目标及适用的净值/久期风险"],
                "review_questions": ["基金的跟踪目标与持有目的是否一致？",
                                     "费用、折溢价与底层资产风险是否变化？"]}
    valid = [fact for fact in facts if math.isfinite(fact.value) and fact.unit.strip()]
    metrics: list[dict[str, Any]] = []
    share_key = "shares_outstanding" if market == "A" else "diluted_shares"
    for key, (label, _names) in METRICS.items():
        if key in {"diluted_shares", "shares_outstanding"} and key != share_key:
            continue
        selected = [fact for fact in valid if metric_key(fact.concept) == key]
        # Instant shares outstanding is not a substitute for diluted weighted-average shares.
        if key == share_key:
            selected = [fact for fact in selected if fact.unit.lower() == "shares"
                        and fact.value > 0]
            unsupported_units = []
        else:
            unsupported_units = sorted({fact.unit for fact in selected
                                        if fact.unit not in MONEY_UNITS})
            selected = [fact for fact in selected if fact.unit in MONEY_UNITS]
        periods = {kind: _period(selected, key, kind) for kind in PERIOD_LABELS}
        if unsupported_units:
            warning = "已排除不支持的货币单位：" + "、".join(unsupported_units)
            for period in periods.values():
                period["gaps"].append(warning + "；不把每股、比例或缩放值当作货币总额")
        chosen = latest_period(periods)
        metrics.append({"key": key, "label": label,
                        "unit": chosen["latest"]["unit"] if chosen["latest"] else None,
                        **periods})
    selected_periods = [(row, latest_period(row)) for row in metrics]
    signals = [period["status"] for _row, period in selected_periods
               if period["status"] in {"supporting", "weakening"}]
    comparable_count = sum(period["status"] != "insufficient_data"
                           for _row, period in selected_periods)
    operating_signal = signals[0] if len(set(signals)) == 1 else "mixed"
    if not comparable_count:
        status = "insufficient_data"
    elif comparable_count < len(metrics):
        status = "partial"
    else:
        status = operating_signal
    observations, questions, gaps = [], [], []
    for metric, period in selected_periods:
        latest = period["latest"]
        if latest is None or period["status"] == "insufficient_data":
            gaps.append(f"{metric['label']}：{'；'.join(period['gaps'])}")
            if period.get("alternatives"):
                questions.append(f"核对{metric['label']}同一期间的不同定义或来源数值，明确应采用的归属口径。")
            else:
                questions.append(f"补齐{metric['label']}的同口径期间数据，是否改变经营判断？")
            continue
        comparison = period[period["comparison_basis"]]
        pct = comparison["change_pct"]
        basis = "同比" if period["comparison_basis"] == "yoy" else "较前期"
        change = (f"{basis} {pct:+.1f}%" if pct is not None
                  else f"{basis}变化 {comparison['change']:+,.2f} {latest['unit']}")
        kind = PERIOD_LABELS[latest["period_kind"]]
        base = comparison["baseline"]
        amounts = (f"本期 {latest['value']:,.2f} {latest['unit']}，"
                   f"基数 {base['value']:,.2f} {base['unit']}（{base['period_end']}）")
        warning = f"，{comparison['warning']}" if comparison.get("warning") else ""
        observations.append(f"截至 {latest['period_end']} 的{kind}{metric['label']}{change}"
                            f"（{amounts}{warning}）")
        if metric["key"] == share_key and comparison["change"] > 0:
            questions.append("股数增加是否削弱每股收益与长期持有回报？")
        elif period["status"] == "weakening":
            questions.append(f"{metric['label']}走弱是暂时因素还是原经营假设发生变化？")
    if not questions:
        questions = ["收入与利润改善能否持续到下一报告期？",
                     "经营现金流与利润变化是否一致？",
                     "当前估值是否仍匹配这些经营假设？"]
    summary = "；".join(observations) if observations else "尚无足够同口径财务事实形成经营比较"
    reports = {row["key"]: period["latest"] and {
        key: period["latest"][key] for key in ("period_start", "period_end", "period_kind")
    } for row, period in selected_periods}
    ends = {point["period_end"] for point in reports.values() if point}
    starts = {point["period_start"] for point in reports.values()
              if point and point["period_start"]}
    mixed = len(ends) > 1 or len(starts) > 1
    alignment = ("跨期" if mixed else "已有指标报告期对齐" if ends else "缺少报告期")
    if mixed:
        alignment += "：" + "、".join(
            f"{row['label']} {point['period_end']}（{PERIOD_LABELS[point['period_kind']]}）"
            for row, period in selected_periods if (point := period["latest"])
        )
    return {"status": status, "label": STATUS_LABELS[status],
            "operating_signal": operating_signal if comparable_count else "insufficient_data",
            "coverage": {"comparable": comparable_count, "total": len(metrics)},
            "period_alignment": {"label": alignment, "cross_period": mixed, "metrics": reports},
            "summary": f"可比指标覆盖 {comparable_count}/{len(metrics)}，{alignment}。{summary}。",
            "metrics": metrics, "gaps": gaps, "review_questions": questions[:3],
            "scope_note": "系统经营观察：比较可见财务事实，不等于用户持有理由或买卖结论；"
                          "前期比较可能受季节性影响；股数减少也可能源于回购，"
                          "不能单独证明价值增加。"}
