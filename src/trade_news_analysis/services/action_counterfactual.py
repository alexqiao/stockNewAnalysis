"""Frozen risk-capacity scenarios compared with leaving the original position unchanged."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from ..models import Security
from ..risk_models import ActionDecisionSnapshot, ActionEvaluationResult
from .action_samples import (
    DEFAULT_MIN_TRADE_DATES,
    SAMPLE_UNIT_VERSION,
    WindowSamples,
    first_window_samples,
)
from .market_research import number, parse_time, quote_session_age, utc

RECORDING_VERSION = "risk-capacity-scenarios-v1"
EVALUATION_VERSION = "fixed-window-position-difference-v1"
SCOPE_NOTE = (
    "这是冻结风险容量下的情景对照，不是交易指令、实际成交或动作胜率。"
    "与保持原持仓及现金比较，仅在下一实际交易日开盘调整一次，计入该次费用和滑点；"
    "持有至固定窗口收盘按市值计量，不模拟盘中止损、后续调仓、期末强制卖出、现金利息或汇率。"
    "买入数量是风险上限情景，减仓数量是风险约束情景；等待和持有只表示与基线相同。"
)
REASONS = {
    "legacy_recording": "历史快照未冻结动作情景输入，保留原记录，不追溯补造",
    "unsupported_action": "该动作没有明确的仓位调整情景",
    "position_unknown": "未保存明确的当前持股数量，或为空头持仓",
    "holdings_unusable": "持仓来源过期、时间异常或存在未解决缺口",
    "quote_unusable": "未保存有效、同币种、未复权且未过期的有来源报价",
    "quote_anchor_missing": "缺少与记录时报价对应的原始及复权价格，无法核实股数口径",
    "costs_unknown": "未保存有效的单边费用和滑点",
    "quantity_unknown": "未保存正数的可执行数量上限，不能假定减仓或买入数量",
    "operation_blocked": "记录时该数量操作的风险条件尚未齐备",
    "cash_unknown": "买入情景缺少同币种可用现金",
    "buy_limits_unknown": "买入情景缺少完整且有效的冻结风险容量",
    "lot_or_liquidity_unknown": "缺少有效每手数量、成交量参与限制或日内数量上限",
    "lot_mismatch": "情景调整数量不符合已保存的每手数量",
    "quantity_exceeds_position": "减仓数量超过已保存持股数量",
    "window_price_basis": "验证窗口不是核实后的同币种原始可交易价格",
    "corporate_action_ambiguous": "报价至观察窗口的复权因子发生变化，未模拟分红、拆股或股数调整",
    "entry_volume_unit_unknown": "实际入场日成交量未确认以股计量，无法核实调整数量的流动性",
    "entry_liquidity_exceeded": "实际入场日成交量无法支持冻结的调整数量",
    "entry_cash_exceeded": "实际开盘价及成本超过冻结现金，不缩量或增加融资假设",
    "entry_risk_exceeded": "实际开盘价下超过冻结仓位、行业或风险预算，或已触及失效价",
    "legacy_evaluation": "原评估结果没有此版本情景结果，不改写历史验证",
    "portfolio_return_unavailable": "净值或同币种组合基准不完整，仅展示同币种金额差",
}


def _reasons(codes: list[str]) -> list[dict[str, str]]:
    return [{"code": code, "reason": REASONS[code]} for code in dict.fromkeys(codes)]


def record_counterfactual(
    security: Security, action_code: str, execution_ready: bool,
    risk: dict[str, Any], market: dict[str, Any], now: datetime,
) -> dict[str, Any]:
    inputs = risk.get("inputs") or {}
    position, portfolio = inputs.get("security") or {}, inputs.get("portfolio") or {}
    holdings = inputs.get("holdings_source") or {}
    quote = market.get("quote") or risk.get("quote") or {}
    costs = risk.get("costs") or {}
    quantity = number(position.get("current_quantity"))
    fee, slippage = number(costs.get("fee_bps")), number(costs.get("slippage_bps"))
    cash, nav = number(portfolio.get("available_cash")), number(portfolio.get("total_value"))
    quote_time = parse_time(quote.get("as_of"))
    quote_price = number(quote.get("price"))
    age = quote_session_age(security.market, quote_time, utc(now)) if quote_time else None
    codes = []
    if quantity is None or quantity < 0:
        codes.append("position_unknown")
    captured = parse_time(holdings.get("captured_at"))
    if holdings.get("blockers") or holdings.get("stale") or (holdings.get("active") and (
        captured is None or captured > utc(now)
    )):
        codes.append("holdings_unusable")
    if not (quote.get("valid") and quote.get("price_basis") == "raw"
            and quote.get("currency") == security.currency
            and quote.get("source") not in {None, "", "unknown"}
            and quote_price is not None and quote_price > 0
            and quote_time is not None and quote_time <= utc(now)
            and age is not None and age <= 1):
        codes.append("quote_unusable")
    anchor = next((bar for bar in reversed(market.get("bars") or [])
                   if parse_time(bar.get("observed_at")) == quote_time), None)
    if not anchor or not (number(anchor.get("close")) == quote_price
                          and (number(anchor.get("adj_close")) or 0) > 0):
        codes.append("quote_anchor_missing")
    if fee is None or slippage is None or min(fee, slippage) < 0 or fee + slippage >= 10000:
        codes.append("costs_unknown")
    scenario_type, delta = "unavailable", None
    buy = action_code in {"buy_candidate", "add", "buy"}
    sell = action_code in {"reduce", "exit", "sell_candidate"}
    if buy:
        scenario_type, delta = "risk_capacity_buy", number(risk.get("max_buy_quantity"))
    elif sell:
        scenario_type = "risk_capacity_reduce"
        required, available = number(risk.get("required_reduce_quantity")), number(
            risk.get("max_reduce_quantity_now")
        )
        if required is not None and available is not None:
            delta = -min(required, available)
    elif action_code in {"wait", "hold", "avoid"}:
        scenario_type, delta = "unchanged_position", 0.0
    else:
        codes.append("unsupported_action")
    if buy or sell:
        operation = (risk.get("operation_readiness") or {}).get("buy" if buy else "reduce") or {}
        if not operation.get("ready") or (buy and not execution_ready):
            codes.append("operation_blocked")
        if delta is None or delta == 0 or (buy and delta < 0) or (sell and delta > 0):
            codes.append("quantity_unknown")
    lot, participation = number(position.get("lot_size")), number(
        position.get("max_participation_pct")
    )
    liquidity = number(risk.get("daily_liquidity_quantity_cap"))
    if buy or sell:
        if lot is None or lot <= 0 or participation is None or not 0 < participation <= 1 or (
            liquidity is None or liquidity <= 0
        ):
            codes.append("lot_or_liquidity_unknown")
        elif delta is not None and abs(delta / lot - round(delta / lot)) > 1e-8:
            codes.append("lot_mismatch")
        if sell and delta is not None and quantity is not None and -delta > quantity:
            codes.append("quantity_exceeds_position")
    limits = {key: number(position.get(key)) for key in (
        "max_weight", "risk_budget_pct", "stop_price", "sector_current_weight", "sector_limit_pct",
    )}
    limits["target_quantity_cap"] = number(risk.get("target_quantity_cap"))
    if buy:
        if cash is None or cash < 0 or portfolio.get("currency") != security.currency:
            codes.append("cash_unknown")
        if (nav is None or nav <= 0 or any(value is None for value in limits.values())
                or any(not 0 < (limits[key] or 0) <= 1 for key in (
                    "max_weight", "risk_budget_pct", "sector_limit_pct",
                )) or (limits["stop_price"] or 0) <= 0
                or not 0 <= (limits["sector_current_weight"] or 0) <= 1):
            codes.append("buy_limits_unknown")
    return {
        "recording_version": RECORDING_VERSION,
        "status": "unavailable" if codes else "ready",
        "reasons": _reasons(codes), "scenario_type": scenario_type, "action_code": action_code,
        "recorded_quantity": quantity, "proposed_delta_quantity": delta,
        "quantity_basis": {
            "risk_capacity_buy": "冻结的风险允许买入上限，不是明确交易指令",
            "risk_capacity_reduce": "冻结的所需减仓量与当前可减量的较小值，不是成交记录",
            "unchanged_position": "不调整持股数量，与维持原持仓和现金的基线相同",
        }.get(scenario_type, "没有可核实数量情景"),
        "currency": security.currency, "portfolio_currency": portfolio.get("currency"),
        "available_cash": cash, "portfolio_value": nav, "fee_bps": fee, "slippage_bps": slippage,
        "lot_size": lot, "max_participation_pct": participation,
        "daily_liquidity_quantity_cap": liquidity, "limits": limits,
        "quote": quote, "quote_anchor": anchor,
        "holdings_source": {key: holdings.get(key) for key in (
            "source", "snapshot_id", "captured_at", "stale", "active",
        )},
        "scope_note": SCOPE_NOTE,
    }


def evaluate_counterfactual(
    snapshot: ActionDecisionSnapshot, window: list[dict[str, Any]], metadata: dict[str, Any],
) -> dict[str, Any]:
    frozen = snapshot.inputs.get("action_counterfactual") or {}
    result: dict[str, Any] = {
        "evaluation_version": EVALUATION_VERSION,
        "recording_version": frozen.get("recording_version"),
        "scenario_type": frozen.get("scenario_type", "unavailable"),
        "status": "unavailable", "reasons": [], "scope_note": SCOPE_NOTE,
    }
    if frozen.get("recording_version") != RECORDING_VERSION:
        return {**result, "reasons": _reasons(["legacy_recording"])}
    if frozen.get("status") != "ready":
        return {**result, "reasons": frozen.get("reasons") or _reasons(["quantity_unknown"])}
    currency = frozen["currency"]
    if (not window or metadata.get("price_basis") != "raw"
            or metadata.get("currency") != currency
            or metadata.get("adjustment_status") != "verified"):
        return {**result, "reasons": _reasons(["window_price_basis"])}
    anchor = frozen["quote_anchor"]
    factors = [anchor["adj_close"] / anchor["close"]]
    for bar in window:
        factors.extend([bar["adj_open"] / bar["open"], bar["adj_close"] / bar["close"]])
    if max(factors) / min(factors) - 1 > 1e-6:
        return {**result, "reasons": _reasons(["corporate_action_ambiguous"])}
    quantity, delta = frozen["recorded_quantity"], frozen["proposed_delta_quantity"]
    if delta != 0 and metadata.get("volume_unit") != "shares":
        return {**result, "reasons": _reasons(["entry_volume_unit_unknown"])}
    entry = window[0]["open"]
    cost_rate = (frozen["fee_bps"] + frozen["slippage_bps"]) / 10000
    trade_cost = abs(delta) * entry * cost_rate
    if delta and abs(delta) > min(frozen["daily_liquidity_quantity_cap"],
                                 window[0]["volume"] * frozen["max_participation_pct"]) + 1e-8:
        return {**result, "reasons": _reasons(["entry_liquidity_exceeded"])}
    nav = frozen["portfolio_value"]
    if delta > 0:
        if delta * entry + trade_cost > frozen["available_cash"] + 1e-8:
            return {**result, "reasons": _reasons(["entry_cash_exceeded"])}
        limits, target = frozen["limits"], quantity + delta
        sector = limits["sector_current_weight"] + (
            target * entry - quantity * frozen["quote"]["price"]
        ) / nav
        risk = target * (entry - limits["stop_price"] + 2 * entry * cost_rate)
        if (entry <= limits["stop_price"] or target > limits["target_quantity_cap"] + 1e-8
                or target * entry > nav * limits["max_weight"] + 1e-8
                or sector > limits["sector_limit_pct"] + 1e-8
                or risk > nav * limits["risk_budget_pct"] + 1e-8):
            return {**result, "reasons": _reasons(["entry_risk_exceeded"])}
    changes = [entry * (bar["adj_close"] / window[0]["adj_open"] - 1) for bar in window]
    baseline_pnl = quantity * changes[-1]
    scenario_pnl = (quantity + delta) * changes[-1] - trade_cost
    incremental = scenario_pnl - baseline_pnl
    usable_nav = nav is not None and nav > 0 and frozen["portfolio_currency"] == currency
    return {
        **result, "status": "complete", "currency": currency,
        "recorded_quantity": quantity, "proposed_delta_quantity": delta,
        "ending_quantity": quantity + delta, "quantity_basis": frozen["quantity_basis"],
        "entry_raw_price": entry, "exit_raw_price": window[-1]["close"],
        "trade_cost_amount": trade_cost, "baseline_pnl_amount": baseline_pnl,
        "scenario_pnl_amount": scenario_pnl, "incremental_pnl_amount": incremental,
        "incremental_portfolio_return_pct": incremental / nav * 100 if usable_nav else None,
        "worst_incremental_close_pnl_amount": min([0, *(
            delta * change - trade_cost for change in changes
        )]),
        "comparison": "unchanged" if delta == 0 else "improved" if incremental > 0 else (
            "worse" if incremental < 0 else "equal"
        ),
        "notes": [] if usable_nav else _reasons(["portfolio_return_unavailable"]),
        "entry_date": window[0]["date"], "exit_date": window[-1]["date"],
        "source_version": metadata.get("source_version"),
    }


def counterfactual_report(
    records: Sequence[tuple[ActionDecisionSnapshot, ActionEvaluationResult | None]],
    min_samples: int,
    *, min_trade_dates: int = DEFAULT_MIN_TRADE_DATES, selection: WindowSamples | None = None,
) -> dict[str, Any]:
    selection = selection or first_window_samples(records)
    statuses: Counter[str] = Counter()
    unavailable: Counter[str] = Counter()
    grouped: dict[
        tuple[Any, ...], list[tuple[ActionDecisionSnapshot, dict[str, Any]]]
    ] = defaultdict(list)
    for snapshot, outcome in records:
        frozen = snapshot.inputs.get("action_counterfactual") or {}
        result = (outcome.payload.get("action_counterfactual") or {}) if outcome else {}
        if frozen.get("recording_version") != RECORDING_VERSION:
            statuses["legacy_unavailable"] += 1
            continue
        if frozen.get("status") == "unavailable":
            statuses["unavailable"] += 1
            unavailable.update(reason["code"] for reason in frozen["reasons"])
            continue
        if outcome is None:
            statuses["pending"] += 1
            continue
        if result.get("evaluation_version") != EVALUATION_VERSION:
            statuses["legacy_unavailable"] += 1
            continue
        if result.get("status") != "complete":
            statuses["unavailable"] += 1
            unavailable.update(reason["code"] for reason in result.get("reasons") or [])
            continue
        statuses["complete"] += 1
        key = (snapshot.market, snapshot.horizon, snapshot.policy_version, snapshot.action_code,
               result["scenario_type"], result["currency"],
               snapshot.inputs.get("scoring_rule_version", "legacy-v1"),
               snapshot.inputs.get("evidence_rule_version", "legacy-v1"),
               snapshot.inputs.get("freshness_rule_version", "legacy-v1"),
               snapshot.inputs.get("execution_ready") is True)
        grouped[key].append((snapshot, result))
    groups = []
    for key, rows in grouped.items():
        samples = [(snapshot, result) for snapshot, result in rows
                   if snapshot.id in selection.selected_ids]
        adjusted_rows = [(snapshot, result) for snapshot, result in samples
                         if result["proposed_delta_quantity"] != 0]
        adjusted = [result for _, result in adjusted_rows]
        n = len(adjusted)
        trade_dates = selection.trade_dates(snapshot.id for snapshot, _ in adjusted_rows)
        percentage_rows = [(snapshot, result) for snapshot, result in adjusted_rows
                           if result["incremental_portfolio_return_pct"] is not None]
        percentages = [result["incremental_portfolio_return_pct"] for _, result in percentage_rows]
        percentage_dates = selection.trade_dates(snapshot.id for snapshot, _ in percentage_rows)
        enough = n >= min_samples and trade_dates >= min_trade_dates
        groups.append({
            **dict(zip(("market", "horizon", "policy_version", "action_code", "scenario_type",
                        "currency", "scoring_rule_version", "evidence_rule_version",
                        "freshness_rule_version", "execution_ready"), key, strict=True)),
            "record_count": len(rows), "independent_sample_count": len(samples),
            "distinct_entry_date_count": selection.trade_dates(
                snapshot.id for snapshot, _ in samples),
            "duplicates_excluded": sum(snapshot.id in selection.duplicate_ids
                                       for snapshot, _ in rows),
            "missing_window_count": sum(snapshot.id in selection.missing_window_ids
                                        for snapshot, _ in rows),
            "adjustment_sample_count": n, "adjustment_trade_date_count": trade_dates,
            "unchanged_sample_count": len(samples) - n,
            "status": "descriptive_only" if enough else "insufficient_samples",
            "mean_incremental_pnl_amount": (
                sum(item["incremental_pnl_amount"] for item in adjusted) / n
                if enough else None
            ),
            "mean_incremental_portfolio_return_pct": sum(percentages) / len(percentages)
            if len(percentages) >= min_samples and percentage_dates >= min_trade_dates else None,
            "portfolio_return_sample_count": len(percentages),
            "portfolio_return_trade_date_count": percentage_dates,
            "samples": [{"snapshot_id": snapshot.id, **result}
                        for snapshot, result in samples[:10]],
        })
    return {
        "recording_version": RECORDING_VERSION, "evaluation_version": EVALUATION_VERSION,
        "sample_unit_version": SAMPLE_UNIT_VERSION,
        "scope_note": SCOPE_NOTE, "total_snapshot_count": len(records),
        "complete_count": statuses["complete"], "pending_count": statuses["pending"],
        "unavailable_count": statuses["unavailable"],
        "legacy_unavailable_count": statuses["legacy_unavailable"],
        "unavailable_by_reason": [{"code": code, "reason": REASONS.get(code, code), "count": count}
                                  for code, count in sorted(unavailable.items())],
        "minimum_samples": min_samples, "minimum_trade_dates": min_trade_dates, "groups": groups,
    }
