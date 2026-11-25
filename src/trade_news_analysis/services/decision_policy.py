"""Separate event research, annual valuation and execution readiness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from .decision_brief import build_decision_brief
from .event_selection import select_event_checks
from .judgment import _signal_blockers, _timestamp
from .market_research import number, quote_session_age
from .risk import FIELD_LABELS, PORTFOLIO_FIELDS
from .scoring import SCORING_VERSION, scoring_rule_version

POLICY_VERSION = "research-proof-execution-2026-11-05.v4"


def _scoring_state(signal: Mapping[str, Any] | None) -> dict[str, Any]:
    if signal is None:
        return {"status": "unavailable", "rule_version": None,
                "required_rule_version": SCORING_VERSION, "blockers": []}
    components = signal.get("components") or {}
    version = scoring_rule_version(components)
    blockers = [item.strip() for item in components.get("scoring_blockers") or []
                if isinstance(item, str) and item.strip()]
    if version != SCORING_VERSION:
        blockers.insert(0, "评分包含混合版本，需按当前口径重评后再判断执行条件"
                        if version.startswith("mixed:") else
                        "当前保留的是历史或未知口径评分，需按当前口径重评后再判断执行条件")
    if components.get("scoring_status") != "ready" and not blockers:
        blockers.append("当前评分状态未就绪或未记录，请补齐评分依据并重新评估")
    return {"status": "blocked" if blockers else "ready", "rule_version": version,
            "required_rule_version": SCORING_VERSION,
            "blockers": list(dict.fromkeys(blockers))}


def _risk_gap_category(gap: str, risk: Mapping[str, Any], price_gaps: Sequence[str]) -> str:
    inputs = risk.get("inputs") or {}
    account_labels = [FIELD_LABELS[field] for field in (
        *PORTFOLIO_FIELDS, "current_weight", "current_quantity", "average_cost",
        "sector_current_weight",
    )]
    account_gaps = {
        "填写当前是否持仓", "自选股持仓状态与实际股数或比例不一致，请统一确认",
        "账户净值必须大于零才能进行数量测算",
        "当前单股仓位超过行业仓位，请更新完整组合的行业仓位",
        "组合、证券与行情币种需一致；尚未接入可验证汇率换算",
        *((inputs.get("holdings_source") or {}).get("blockers") or []),
        *(f"请填写{label}" for label in account_labels),
        *(f"券商尚未提供完整的{label}，请同步持仓补充数据" for label in account_labels),
    }
    if gap in account_gaps:
        return "account"
    review = risk.get("position_review") or {}
    if review.get("status") == "unavailable" and gap in (review.get("blockers") or []):
        return "account"
    if gap in price_gaps or gap in {
        "需要有效且可核对来源的报价", "报价时间缺失、异常或过期",
        "可交易数量需使用未复权实际报价", "行情及公司行动口径未核实",
        "需具备单位明确且排除公司行动干扰的 20 日量能数据",
    }:
        return "market"
    # Legacy risk blockers are strings; unrecognized constraints remain risk gates.
    return "risk"


def _proof_state(checks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = []
    for check in checks:
        review = check.get("proof_verification") or {}
        items = review.get("conditions")
        if items is None:
            items = [{"text": text, "status": "pending", "criticality": "critical"}
                     for text in check.get("missing_proof") or [] if str(text).strip()]
        conditions.extend({**item, "event_id": check.get("event_id")} for item in items)
    critical = [item for item in conditions if item.get("criticality") != "non_critical"]
    pending = [item for item in critical if item.get("status") not in {"supported", "refuted"}]
    refuted = [item for item in critical if item.get("status") == "refuted"]
    return {
        "status": "refuted" if refuted else "pending" if pending else "clear",
        "conditions": conditions,
        "blockers": [f"关键条件待核实：{item['text']}" for item in pending]
        + [f"关键条件已被反驳：{item['text']}" for item in refuted],
        "critical_pending_count": len(pending), "critical_refuted_count": len(refuted),
    }


def build_decision_layers(
    signal: Mapping[str, Any] | None,
    pe: Mapping[str, Any],
    checks: Sequence[Mapping[str, Any]],
    market: Mapping[str, Any],
    risk: Mapping[str, Any],
    *,
    holding_status: str,
    horizon: int,
    now: datetime | None = None,
    market_name: str | None = None,
) -> dict[str, Any]:
    current = now or datetime.now(UTC)
    event_gaps = _signal_blockers(signal, current)
    scoring = _scoring_state(signal)
    scoring_gaps = scoring["blockers"]
    if market_name and signal and (stamp := _timestamp(signal.get("as_of"))):
        age = quote_session_age(market_name, stamp, current)
        event_gaps = [gap for gap in event_gaps if not gap.startswith("新闻信号已超过")]
        if age is None:
            event_gaps.append("交易日历不可用，无法确认新闻信号时效")
        elif age > 1:
            event_gaps.append("新闻信号已超过 1 个已收盘交易日，需更新")
    direction = str((signal or {}).get("direction", "neutral"))
    qualified = not event_gaps
    candidate = (
        "positive"
        if qualified and direction == "bullish"
        else ("negative" if qualified and direction == "bearish" else "observe")
    )
    labels = {"positive": "正向事件候选", "negative": "负向事件候选", "observe": "等待有效催化"}
    ids = set((signal or {}).get("evidence_event_ids") or [])
    relevant = [check for check in checks if check.get("event_id") in ids]
    timing_gaps = [
        f"确认《{check.get('title', '事件')}》的首次披露时间，排除旧消息重发"
        for check in relevant
        if not check.get("fact_time_verified") or not _timestamp(check.get("first_disclosed_at"))
    ]
    if ids and len(relevant) != len(ids):
        timing_gaps.append("补齐当前事件的原始资料与首次披露依据")
    verified_ids = {
        check["event_id"] for check in relevant
        if check.get("fact_time_verified") and _timestamp(check.get("first_disclosed_at"))
    }
    verification = {
        "scope": "first_disclosure",
        "status": "verified" if ids and not timing_gaps else "pending" if ids else "unavailable",
        "required_event_ids": sorted(ids),
        "verified_event_ids": sorted(verified_ids),
        "missing_event_ids": sorted(ids - {check["event_id"] for check in relevant}),
        "blockers": timing_gaps,
    }
    proof_verification = _proof_state(relevant)
    proof_gaps = proof_verification["blockers"]
    research_status = (
        "hypothesis_refuted" if candidate != "observe"
        and proof_verification["status"] == "refuted"
        else "scoring_pending" if scoring_gaps
        else "insufficient_signal" if candidate == "observe"
        else "verification_pending" if timing_gaps else "candidate"
    )
    if research_status == "candidate" and proof_gaps:
        research_status = "proof_pending"
    direction_label = "正向" if candidate == "positive" else "负向"
    research_label = {
        "candidate": f"{direction_label}研究候选",
        "verification_pending": f"{direction_label}线索待核实",
        "proof_pending": f"{direction_label}线索关键条件待核实",
        "hypothesis_refuted": f"{direction_label}研究假设存在反证",
        "insufficient_signal": "研究信号不足",
        "scoring_pending": "研究评分待重评",
    }[research_status]
    research = {
        "status": research_status, "direction": candidate, "label": research_label,
        "summary": {
            "candidate": (
                f"{direction_label}事件达到研究门槛，首次披露已核实；"
                "执行还需另查行情、账户与风险条件。"
            ),
            "verification_pending": (
                f"{direction_label}事件已达信号门槛，但首次披露依据待核实；"
                "暂不能确认有效催化。"
            ),
            "insufficient_signal": "当前事件证据或信号尚不足以形成明确研究候选。",
            "proof_pending": f"{direction_label}研究方向保留，但关键条件尚无完整核验结论。",
            "hypothesis_refuted": "关键条件已被原文反驳，当前研究假设不可用于新增仓位。",
            "scoring_pending": (scoring_gaps[0] if scoring_gaps else "评分依据待核对")
            + "；已有研究方向仅供对照，不能据此放行当前执行。",
        }[research_status],
        "blockers": list(dict.fromkeys([*scoring_gaps, *event_gaps, *timing_gaps, *proof_gaps])),
        "evidence_event_ids": sorted(ids),
    }
    price_gaps = list(market.get("blockers") or [])
    if market.get("status") != "ready" and not price_gaps:
        price_gaps.append("刷新量价与交易日数据")
    risk_gaps = list(risk.get("blockers") or [])
    if risk.get("status") not in {"ready", "stop_triggered"} and not risk_gaps:
        risk_gaps.append("填写仓位、风险预算与判断失效价")
    if risk.get("status") == "stop_triggered":
        risk_gaps.append("价格已触及失效条件，停止新增仓位并评估退出")
    reduction = number(risk.get("required_reduce_quantity"))
    buy_quantity = number(risk.get("max_buy_quantity"))
    if reduction is not None and reduction > 0:
        risk_gaps.append("当前仓位超过风险上限，先处理需减少的持仓")
    elif (
        candidate == "positive"
        and risk.get("status") == "ready"
        and (buy_quantity is None or buy_quantity <= 0)
    ):
        risk_gaps.append("新增股数上限为零或未确定，当前不能新增仓位")
    if holding_status == "unknown":
        risk_gaps.insert(0, "填写当前是否持仓")
    if holding_status == "short":
        risk_gaps.insert(0, "空头持仓不适用当前多头行动规则")
    risk_inputs = (risk.get("inputs") or {}).get("security") or {}
    quantity = number(risk_inputs.get("current_quantity"))
    weight = number(risk_inputs.get("current_weight"))
    if (
        holding_status == "flat"
        and ((quantity or 0) > 0 or (weight or 0) > 0)
        or holding_status == "long"
        and (quantity == 0 or weight == 0)
    ):
        risk_gaps.append("自选股持仓状态与实际股数或比例不一致，请统一确认")
    blockers = list(dict.fromkeys([*scoring_gaps, *event_gaps, *timing_gaps, *proof_gaps,
                                   *price_gaps, *risk_gaps]))
    review = risk.get("position_review") or {}
    alerts = list(review.get("alerts") or []) if holding_status == "long" else []
    if review.get("status") in {"unavailable", "unsupported"}:
        blockers = list(dict.fromkeys([*blockers, *(review.get("blockers") or [])]))
    if alerts:
        blockers.append("持仓已触及当前风险参数，先处理持仓风险再评估新增仓位")
    blocker_groups: dict[str, list[str]] = {
        "evidence": list(dict.fromkeys([*scoring_gaps, *event_gaps, *timing_gaps, *proof_gaps])),
        "market": list(dict.fromkeys(price_gaps)), "account": [], "risk": [],
    }
    for gap in risk_gaps:
        blocker_groups[_risk_gap_category(gap, risk, price_gaps)].append(gap)
    if review.get("status") in {"unavailable", "unsupported"}:
        category = "account" if review.get("status") == "unavailable" else "risk"
        blocker_groups[category].extend(review.get("blockers") or [])
    if alerts:
        blocker_groups["risk"].append(
            "持仓已触及当前风险参数，先处理持仓风险再评估新增仓位"
        )
    blocker_groups = {key: list(dict.fromkeys(gaps)) for key, gaps in blocker_groups.items()}
    ready = candidate != "observe" and not blockers
    action_code = "review"
    if holding_status == "short":
        next_action = "复核空头持仓，当前多头数量模型不适用"
    elif review.get("status") == "unavailable":
        next_action = "先核对真实持仓，暂缓仓位调整判断"
    elif holding_status == "unknown":
        next_action = "先确认持仓，再选择建仓或持仓方案"
    elif alerts:
        action_code = "reduce"
        next_action = (
            "已触及当前失效价，优先评估退出" if alerts[0]["code"] == "stop"
            else "暂停加仓，按当前风险上限评估减仓"
        )
    elif risk.get("status") == "stop_triggered" and holding_status == "long":
        next_action = "已触及失效价格，评估退出"
        action_code = "reduce"
    elif reduction is not None and reduction > 0:
        next_action = "仓位超出风险预算，先评估减仓"
        action_code = "reduce"
    elif proof_verification["status"] == "refuted":
        next_action = "关键假设存在反证，先复核研究方向"
    elif scoring_gaps:
        next_action = "先补齐当前评分依据并重评"
    elif candidate == "negative":
        next_action = "评估减仓 / 退出条件" if holding_status == "long" else "暂不建仓"
        action_code = "reduce" if holding_status == "long" else "avoid"
    elif candidate == "positive":
        next_action = "检查加仓条件" if holding_status == "long" else "检查建仓条件"
        action_code = "buy_candidate" if ready else "review"
    elif holding_status == "long":
        next_action = "暂缓加仓，优先管理现有持仓"
    else:
        next_action = "暂不建仓，先验证催化与入场条件"
    observations = list(review.get("observations") or [])
    if alerts:
        reason = " ".join(alert["detail"] for alert in alerts[:2])
    elif review.get("status") == "unavailable":
        reason = "；".join(review.get("blockers") or ["持仓数据尚未核对"])
    else:
        reason = " ".join(observations[:2])
        reason += {
            "positive": " 已有正向事件候选；是否新增仓位还需结合事件时效、价格和数量上限。",
            "negative": " 当前负向事件达到研究门槛，先核对持仓风险和退出条件。",
            "observe": " 当前新闻未达到明确方向门槛，尚不足以支持新增仓位。",
        }[candidate]
    if scoring_gaps:
        reason = f"{reason.strip()} {scoring_gaps[0]}。"
    current_checks = select_event_checks(signal, checks, horizon=horizon, now=current,
                                         market_name=market_name)
    lead = current_checks[0] if current_checks else None
    unresolved_proof = [item["text"] for item in proof_verification["conditions"]
                        if item.get("event_id") == (lead or {}).get("event_id")
                        and item.get("criticality") != "non_critical"
                        and item.get("status") != "supported"]
    proof = unresolved_proof or (lead or {}).get("catalysts") or []
    invalidation = (lead or {}).get("falsifiers") or []
    conditions = {
        "add": (
            "先满足当前仓位和损失预算上限；"
            + (f"核实“{proof[0]}”；" if proof else "取得与本股相关、时间明确的一手催化证据；")
            + ("保持正向研究依据有效，" if research_status == "candidate"
               and candidate == "positive" else "重新评估形成正向候选，")
            + "且行情、资金与数量上限均可用后，再考虑"
            + ("加仓。" if holding_status == "long" else "建仓。")
        ),
        "reduce": (
            "若沿用当前风险参数，先评估把风险降至上限以内；核对实时价格后决定数量。"
            if alerts else "触及当前失效价、仓位超限，或负面事实核实后，重新评估减仓或退出。"
        ),
        "recheck": {
            1: "下一交易日前复核仓位、失效价与有效报价；价格触及失效条件时立即复查。",
            5: "未来 5 个交易日跟踪首要催化及官方披露；事件发生、延期或窗口结束时重评。",
            20: "未来 20 个交易日复核经营假设与行业相对表现；假设被证伪时提前重评。",
        }[horizon],
    }
    if invalidation:
        conditions["review"] = f"{invalidation[0]}。出现时重新评估方向。"
    if holding_status == "flat":
        conditions["reduce"] = (
            "尚无多头持仓，无需减仓；出现负向事实或入场条件失效时继续暂缓建仓。"
        )
    elif holding_status == "short":
        reason = "真实持仓为空头，当前数量和退出规则仅支持多头，需单独评估空头风险。"
        conditions = {"add": "当前模型不提供空头加仓或转多方案。",
                      "reduce": "结合借券、保证金和空头风险单独评估回补条件。",
                      "recheck": "下一次调整仓位前核对真实持仓和空头风险。"}
    focus = {1: "先核对仓位风险与报价", 5: "跟踪催化，检查加减仓条件",
             20: "复核经营假设与行业表现"}[horizon]
    strategy: dict[str, Any] = {
        "policy_version": POLICY_VERSION,
        "horizon": horizon,
        "candidate": {"code": candidate, "label": labels[candidate], "blockers": event_gaps},
        "research": research,
        "verification": verification,
        "proof_verification": proof_verification,
        "scoring": scoring,
        "execution": {
            "ready": ready,
            "label": "条件齐备，可人工评估" if ready else f"执行前待解决 {len(blockers)} 项",
            "next_action": next_action,
            "action_code": action_code,
            "reason": reason.strip(),
            "conditions": conditions,
            "horizon_focus": focus,
            "quote_as_of": (risk.get("quote") or {}).get("as_of"),
            "event_reference": ({"id": lead.get("event_id"), "title": lead.get("title")}
                                if lead else None),
            "blockers": blockers,
            "blocker_groups": blocker_groups,
        },
        "valuation": {
            "label": pe.get("valuation_label", "年度估值待补充"),
            "status": pe.get("valuation_status", "unavailable"),
            "role": "年度盈利情景，仅作独立背景；不作为短期目标价或低估证明",
        },
        "pricing": {
            "market_neglect": None,
            "novelty_unpriced": None,
            "status": "unknown",
            "reason": "价格反应与发布前预期需逐项核对；涨跌本身不能证明尚未或已经充分定价",
        },
        "method_note": (
            "事件候选沿用既有方向门槛；模型置信度不是胜率。"
            "旧评分中的市场忽视与未定价维度保留作对照，尚未经历史样本校准。"
        ),
    }
    strategy["execution"]["brief"] = build_decision_brief(
        strategy["execution"], risk, holding_status=holding_status,
        candidate=candidate, lead=lead, horizon=horizon, research=research,
    )
    return strategy


def extend_action_plan(
    plan: dict[str, Any],
    strategy: Mapping[str, Any],
    checks: Sequence[Mapping[str, Any]],
    risk: Mapping[str, Any],
    *,
    now: datetime | None = None,
    market_name: str | None = None,
) -> dict[str, Any]:
    tasks = list(plan.get("tasks") or [])
    current = now or datetime.now(UTC)
    horizon = int(plan.get("horizon") or 5)
    eligible = select_event_checks(
        {"evidence_event_ids": (strategy.get("research") or {}).get("evidence_event_ids", [])},
        checks, horizon=horizon, now=current, market_name=market_name,
    )
    review = risk.get("position_review") or {}
    if review.get("alerts") and strategy["execution"].get("action_code") == "reduce":
        execution = strategy["execution"]
        tasks.append({
            "kind": "position_risk", "title": execution["next_action"],
            "detail": execution.get("reason", "核对当前持仓风险"),
            "when": "下一次调整仓位前；触及失效价时立即复核", "priority": -10,
            "on_pass": "若沿用当前参数，核对实时报价和可成交数量后评估降低风险。",
            "on_fail": "数据过期时先同步；参数不适用时修改参数并重新测算。",
            "source_kind": "research", "source_id": None, "source_label": "查看持仓与风险参数",
            "status": "pending", "status_label": "待处理",
        })
    for check in eligible[:2]:
        if not check.get("fact_time_verified"):
            tasks.append(
                {
                    "kind": "first_disclosure",
                    "title": "确认这条事实首次披露于何时",
                    "detail": "打开原始公告，核对事实首次披露时间及财务期间，排除旧消息重新传播。",
                    "reference": check.get("title"),
                    "when": "使用短期催化判断之前",
                    "on_pass": "按首次披露时间重新计算事件有效期",
                    "on_fail": "保留观察，暂停短期执行判断",
                    "source_kind": "event",
                    "source_id": check.get("event_id"),
                    "source_label": "核对事件原始时间",
                    "priority": 2,
                    "status": "pending",
                    "status_label": "待核实",
                }
            )
    operations = risk.get("operation_readiness") or {}
    if operations:
        for operation, label in (("buy", "新增仓位"), ("reduce", "减仓或退出")):
            state = operations.get(operation) or {}
            if state.get("ready") is True or not state.get("blockers"):
                continue
            tasks.append({
                "kind": "risk_budget", "operation": operation,
                "title": f"处理{label}数量测算的数据缺口",
                "detail": f"{label}：" + "；".join(state["blockers"]),
                "when": f"决定{label}数量之前",
                "on_pass": f"按{label}所需的风险参数和流动性测算股数约束",
                "on_fail": f"{label}数量保持未知，不影响其他已具备资料的操作测算",
                "source_kind": "research", "source_id": None,
                "source_label": "查看持仓与测算缺口", "priority": 3,
                "status": "pending", "status_label": "待填写",
            })
    elif risk.get("blockers"):
        tasks.append(
            {
                "kind": "risk_budget",
                "title": "处理数量测算的数据缺口",
                "detail": "；".join(risk["blockers"]),
                "when": "决定新增、减仓或退出数量之前",
                "on_pass": "按可用资金、损失上限和流动性测算股数约束",
                "on_fail": "不生成无依据的仓位百分比或交易数量",
                "source_kind": "research",
                "source_id": None,
                "source_label": "查看持仓与测算缺口",
                "priority": 3,
                "status": "pending",
                "status_label": "待填写",
            }
        )
    tasks.sort(key=lambda task: task.get("priority", 50))
    quantity_note = (
        "当前约束下的数量已计算；下单前仍需核对实时报价和实际可成交量。"
        if risk.get("status") in {"ready", "stop_triggered"} else
        "股数尚未计算：" + "；".join((risk.get("blockers") or ["持仓与行情条件不足"])[:2])
    )
    if operations:
        buy, reduce = operations.get("buy") or {}, operations.get("reduce") or {}
        max_buy = number(risk.get("max_buy_quantity"))
        reduction = number(risk.get("required_reduce_quantity"))
        reduction_now = number(risk.get("max_reduce_quantity_now"))
        if buy.get("ready") is True:
            buy_note = (f"新增仓位上限 {max_buy:g} 股" if max_buy is not None
                        else "新增仓位测算资料齐备，股数待确认")
        else:
            buy_note = "新增股数尚未计算：" + "；".join(
                (buy.get("blockers") or ["新增仓位测算条件不足"])[:2]
            )
        if reduce.get("ready") is True:
            if reduction is not None and reduction_now is not None:
                reduce_note = (f"按当前风险上限需减仓 {reduction:g} 股，"
                               f"本次最多 {reduction_now:g} 股" if reduction > 0 else
                               "按当前风险上限无需减仓")
            else:
                reduce_note = "减仓测算资料齐备，股数待确认"
        else:
            reduce_note = "减仓股数尚未计算：" + "；".join(
                (reduce.get("blockers") or ["减仓测算条件不足"])[:2]
            )
        quantity_note = f"{reduce_note}；{buy_note}。下单前仍需核对实时报价和实际可成交量。"
    return {**plan, "tasks": tasks, "quantity_note": quantity_note,
            "execution_readiness": strategy["execution"]}
