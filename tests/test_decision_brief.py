from datetime import UTC, datetime

from trade_news_analysis.services.decision_brief import build_decision_brief

NOW = datetime(2026, 9, 21, 8, tzinfo=UTC)


def execution(**changes: object) -> dict[str, object]:
    return {
        "next_action": "暂停加仓，按当前风险上限评估减仓",
        "reason": "很长的详细理由应该在简报中被压缩，而完整内容保留在展开详情中。",
        "ready": False,
        "blockers": ["现金资料尚未提供", "行业资料尚未完整"],
        "event_reference": None,
        **changes,
    }


def risk() -> dict[str, object]:
    return {
        "status": "blocked",
        "inputs": {
            "security": {
                "current_weight": 0.235,
                "max_weight": 0.2,
                "risk_budget_pct": 0.01,
                "stop_price": 15.2,
            },
            "field_sources": {
                "max_weight": {"kind": "default"},
                "risk_budget_pct": {"kind": "default"},
                "stop_price": {"kind": "default"},
            },
            "holdings_source": {"active": True},
        },
        "quote": {"price": 16.0},
        "position_review": {
            "status": "attention",
            "alerts": [{
                "code": "concentration",
                "detail": "当前仓位 23.50%，超过默认上限 20.00%。",
            }],
            "loss_to_stop_pct": None,
        },
    }


def test_brief_is_bounded_and_points_to_first_resolvable_action() -> None:
    result = build_decision_brief(
        execution(), risk(), holding_status="long", candidate="observe",
        lead=None, horizon=5,
    )
    assert len(result["action"]) <= 40
    assert len(result["reason"]) <= 90
    assert len(result["next_step"]) <= 90
    assert len(result["change_when"]) <= 80
    assert "23.50%" in result["reason"]
    assert "核对风险参数" in result["next_step"]
    assert "5 个交易日" in result["review_when"]


def test_brief_uses_event_link_when_an_actionable_evidence_item_exists() -> None:
    result = build_decision_brief(
        execution(event_reference={"id": 12, "title": "正式披露"}),
        {"status": "ready", "inputs": {}, "position_review": {},
         "quote": {}},
        holding_status="flat", candidate="positive",
        lead={"event_id": 12, "missing_proof": ["合同金额"], "fact_time_verified": True},
        horizon=1,
    )
    assert result["destination"] == "event"
    assert result["event_id"] == 12
    assert result["next_step"] == "核对：合同金额"
    assert result["quantity_note"] == "股数上限见测算；下单前核对报价"


def test_brief_does_not_turn_short_position_into_long_action() -> None:
    result = build_decision_brief(
        execution(next_action="复核空头持仓，当前多头数量模型不适用"),
        risk(), holding_status="short", candidate="positive", lead=None, horizon=20,
    )
    assert result["destination"] == "holdings"
    assert "空头" in result["reason"]
    assert "借券" in result["next_step"]
    assert "20 个交易日" in result["review_when"]


def test_research_and_execution_remain_visible_when_account_is_unknown() -> None:
    result = build_decision_brief(
        execution(blocker_groups={"account": ["填写当前是否持仓"]}), {},
        holding_status="unknown", candidate="positive", lead=None, horizon=5,
        research={"status": "candidate", "label": "正向研究候选",
                  "summary": "正向事件达到研究门槛，首次披露已核实。"},
    )
    assert result["research_label"] == "正向研究候选"
    assert "正向研究候选" in result["reason"]
    assert "持仓状态未确认" in result["reason"]
    assert "账户" in result["execution_summary"]
    assert "等待有效催化" not in str(result)
    assert result["destination"] == "holdings"


def test_research_summary_does_not_replace_specific_hard_risk_details() -> None:
    result = build_decision_brief(
        execution(blocker_groups={"account": ["请填写可用现金"], "risk": ["仓位超限"]}),
        risk(), holding_status="long", candidate="positive", lead=None, horizon=5,
        research={"status": "candidate", "label": "正向研究候选",
                  "summary": "事件方向达到研究门槛；账户执行条件独立检查。"},
    )
    assert result["research_label"] == "正向研究候选"
    assert "23.50%" in result["reason"]
    assert "默认" in result["reason"]
    assert "核对风险参数" in result["next_step"]
    assert "账户" in result["execution_summary"] and "风险" in result["execution_summary"]
    assert len(result["reason"]) <= 90


def test_brief_shows_reduction_quantity_when_only_buy_sizing_is_blocked() -> None:
    risk_data = {
        **risk(), "required_reduce_quantity": 100, "max_reduce_quantity_now": 60,
        "operation_readiness": {
            "buy": {"ready": False, "status": "blocked", "blockers": ["请填写可用现金"]},
            "reduce": {"ready": True, "status": "ready", "blockers": []},
        },
    }
    result = build_decision_brief(
        execution(), risk_data, holding_status="long", candidate="observe", lead=None, horizon=5,
    )
    assert "减仓 100 股" in result["quantity_note"]
    assert "本次最多 60 股" in result["quantity_note"]
    assert "减仓测算资料齐备" in result["execution_summary"]
    assert "新增仓位测算仍有缺口" in result["execution_summary"]
    assert "核对风险参数" in result["next_step"]


def test_brief_does_not_claim_reduction_is_ready_when_sector_is_missing() -> None:
    risk_data = {
        **risk(), "required_reduce_quantity": None, "max_reduce_quantity_now": None,
        "operation_readiness": {
            "buy": {"ready": False, "status": "blocked", "blockers": ["请填写行业仓位"]},
            "reduce": {"ready": False, "status": "blocked", "blockers": ["请填写行业仓位"]},
        },
    }
    result = build_decision_brief(
        execution(), risk_data, holding_status="long", candidate="observe", lead=None, horizon=5,
    )
    assert result["quantity_note"] == "股数待测算"
    assert "减仓测算资料齐备" not in result["execution_summary"]
