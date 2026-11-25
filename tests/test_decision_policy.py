from datetime import UTC, datetime, timedelta

import pytest

from trade_news_analysis.services.decision_policy import build_decision_layers, extend_action_plan
from trade_news_analysis.services.scoring import SCORING_VERSION

NOW = datetime(2026, 9, 16, 16, tzinfo=UTC)


def signal(direction: str = "bullish") -> dict:
    return {
        "as_of": NOW,
        "direction": direction,
        "confidence": 0.8,
        "conflict": 0.1,
        "decision_score": 40 if direction == "bullish" else -40,
        "evidence_event_ids": [1],
        "components": {"scoring_rule_version": SCORING_VERSION,
                       "scoring_status": "ready", "scoring_blockers": []},
    }


def test_event_candidate_does_not_depend_on_annual_pe() -> None:
    checks = [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}]
    result = build_decision_layers(
        signal(),
        {"status": "not_applicable"},
        checks,
        {"status": "ready"},
        {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat",
        horizon=5,
        now=NOW,
    )
    assert result["candidate"]["code"] == "positive"
    assert result["execution"]["ready"] is True
    assert result["pricing"]["market_neglect"] is None


@pytest.mark.parametrize("components", [
    {},
    {"scoring_rule_version": "legacy-mean-v2", "scoring_status": "ready"},
    {"scoring_rule_version": "mixed:evidence-core-max-v3+legacy-impact-unknown",
     "scoring_status": "ready"},
    {"scoring_rule_version": SCORING_VERSION, "scoring_status": "blocked",
     "scoring_blockers": ["完整评分维度缺失，需重新分析"]},
    {"scoring_rule_version": SCORING_VERSION},
    {"scoring_rule_version": SCORING_VERSION, "scoring_status": "ready",
     "scoring_blockers": ["评分依据尚不可用"]},
])
def test_unverified_scoring_blocks_execution_with_reason_but_preserves_direction(
    components: dict,
) -> None:
    result = build_decision_layers(
        {**signal(), "components": components}, {},
        [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert result["candidate"]["code"] == "positive"
    assert result["research"]["status"] == "scoring_pending"
    assert result["scoring"]["status"] == "blocked"
    assert result["scoring"]["required_rule_version"] == SCORING_VERSION
    scoring_reason = result["scoring"]["blockers"][0]
    assert scoring_reason in result["execution"]["reason"]
    assert scoring_reason in result["execution"]["blocker_groups"]["evidence"]
    assert scoring_reason in result["execution"]["brief"]["research_summary"]
    assert result["execution"]["next_action"] == "先补齐当前评分依据并重评"
    assert result["execution"]["action_code"] == "review"
    assert result["execution"]["ready"] is False


def test_zeroed_unusable_score_explains_missing_dimensions_instead_of_only_low_score() -> None:
    result = build_decision_layers({
        **signal("neutral"), "decision_score": 0,
        "components": {"scoring_rule_version": SCORING_VERSION, "scoring_status": "blocked",
                       "scoring_blockers": ["旧分析缺少可核对的完整评分维度"]},
    }, {}, [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW)
    assert result["candidate"]["code"] == "observe"
    assert result["research"]["status"] == "scoring_pending"
    assert "完整评分维度" in result["execution"]["brief"]["research_summary"]
    assert "完整评分维度" in result["execution"]["reason"]
    assert result["execution"]["ready"] is False


def test_new_report_with_unknown_fact_time_cannot_be_execution_ready() -> None:
    result = build_decision_layers(
        signal(),
        {},
        [{"event_id": 1, "title": "旧订单重发"}],
        {"status": "ready"},
        {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat",
        horizon=5,
        now=NOW,
    )
    assert result["candidate"]["code"] == "positive"
    assert not result["execution"]["ready"]
    assert "首次披露" in result["execution"]["blockers"][0]


def test_missing_event_records_and_risk_inputs_block_readiness() -> None:
    result = build_decision_layers(
        signal(),
        {},
        [],
        {},
        {},
        holding_status="unknown",
        horizon=5,
        now=NOW,
    )
    assert not result["execution"]["ready"]
    assert len(result["execution"]["blockers"]) >= 4


def test_stop_trigger_overrides_positive_entry_and_remains_specific() -> None:
    result = build_decision_layers(
        signal(),
        {},
        [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"},
        {"status": "stop_triggered"},
        holding_status="long",
        horizon=5,
        now=NOW,
    )
    assert not result["execution"]["ready"]
    assert "退出" in result["execution"]["next_action"]


def test_bearish_risk_is_clear_for_existing_and_flat_positions() -> None:
    for holding, action in [("long", "评估减仓 / 退出条件"), ("flat", "暂不建仓")]:
        result = build_decision_layers(
            signal("bearish"),
            {},
            [],
            {},
            {},
            holding_status=holding,
            horizon=20,
            now=NOW,
        )
        assert result["execution"]["next_action"] == action


def test_risk_reduction_prevents_positive_addition() -> None:
    result = build_decision_layers(
        signal(),
        {},
        [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"},
        {"status": "ready", "max_buy_quantity": 0, "required_reduce_quantity": 500},
        holding_status="long",
        horizon=5,
        now=NOW,
    )
    assert not result["execution"]["ready"]
    assert "减仓" in result["execution"]["next_action"]


def test_expired_research_is_not_reintroduced_as_first_disclosure_task() -> None:
    result = extend_action_plan(
        {"horizon": 5, "tasks": []},
        {"execution": {}},
        [{"event_id": 1, "occurred_at": NOW - timedelta(days=180), "status": "complete"}],
        {},
        now=NOW,
    )
    assert result["tasks"] == []


def test_position_risk_is_actionable_without_manufacturing_event_or_quantity() -> None:
    risk = {"status": "blocked", "blockers": ["现金未知"], "position_review": {
        "status": "attention", "alerts": [{"code": "concentration",
            "detail": "当前仓位 25%，超过默认上限 20%；若沿用该上限，评估降低集中度。"}],
    }}
    result = build_decision_layers(None, {}, [], {}, risk,
                                   holding_status="long", horizon=5, now=NOW)
    assert result["candidate"]["code"] == "observe"
    assert not result["execution"]["ready"]
    assert result["execution"]["action_code"] == "reduce"
    assert "默认上限" in result["execution"]["reason"]
    assert "暂停加仓" in result["execution"]["next_action"]
    plan = extend_action_plan({"tasks": [{"kind": "evidence", "priority": 25}]},
                              result, [], risk, now=NOW)
    assert [task["kind"] for task in plan["tasks"]] == [
        "position_risk", "risk_budget", "evidence",
    ]
    assert "现金未知" in plan["quantity_note"]


def test_plan_cash_gap_only_blocks_buy_while_reduction_quantity_remains_visible() -> None:
    risk = {"status": "blocked", "blockers": ["现金未知"],
            "required_reduce_quantity": 100, "max_reduce_quantity_now": 60,
            "operation_readiness": {
                "buy": {"ready": False, "status": "blocked", "blockers": ["现金未知"]},
                "reduce": {"ready": True, "status": "ready", "blockers": []},
            }}
    strategy = {"execution": {"ready": False, "action_code": "reduce"}}
    result = extend_action_plan({"tasks": []}, strategy, [], risk, now=NOW)
    assert len(result["tasks"]) == 1
    assert result["tasks"][0]["operation"] == "buy"
    assert result["tasks"][0]["when"] == "决定新增仓位数量之前"
    assert "减仓 100 股，本次最多 60 股" in result["quantity_note"]
    assert "新增股数尚未计算：现金未知" in result["quantity_note"]
    assert "减仓股数尚未计算" not in result["quantity_note"]
    assert result["execution_readiness"]["ready"] is False


def test_plan_reduction_gaps_do_not_borrow_buy_readiness_or_invent_quantities() -> None:
    risk = {"status": "blocked", "blockers": ["持仓不完整"],
            "operation_readiness": {
                "buy": {"ready": False, "blockers": ["持仓不完整"]},
                "reduce": {"ready": False, "blockers": ["持仓不完整"]},
            }}
    result = extend_action_plan({"tasks": []}, {"execution": {}}, [], risk, now=NOW)
    assert [task["operation"] for task in result["tasks"]] == ["buy", "reduce"]
    assert len({task["detail"] for task in result["tasks"]}) == 2
    assert "减仓股数尚未计算：持仓不完整" in result["quantity_note"]
    assert "新增股数尚未计算：持仓不完整" in result["quantity_note"]


def test_neutral_direction_distinguishes_positions_and_recheck_horizons() -> None:
    focuses = set()
    for horizon in (1, 5, 20):
        for holding in ("flat", "long", "unknown", "short"):
            result = build_decision_layers(None, {}, [], {}, {},
                holding_status=holding, horizon=horizon, now=NOW)
            execution = result["execution"]
            assert not execution["ready"]
            assert "保留观察，等待可验证事件" not in execution["next_action"]
            expected = {"flat": "暂不建仓", "long": "暂缓加仓",
                        "unknown": "先确认持仓", "short": "空头"}[holding]
            assert expected in execution["next_action"]
            if holding == "short":
                assert "不提供空头加仓" in execution["conditions"]["add"]
            if holding == "flat":
                assert "无需减仓" in execution["conditions"]["reduce"]
            focuses.add(execution["horizon_focus"])
    assert len(focuses) == 3


def test_conditional_actions_reference_current_evidence_and_ignore_expired_checks() -> None:
    checks = [
        {"event_id": 1, "occurred_at": NOW - timedelta(days=180), "status": "complete",
         "missing_proof": ["旧事件数据"], "falsifiers": ["旧风险"]},
        {"event_id": 2, "occurred_at": NOW, "status": "complete", "title": "新增合同",
         "missing_proof": ["合同正式披露金额"], "falsifiers": ["客户取消合同"]},
    ]
    result = build_decision_layers({**signal(), "evidence_event_ids": [2]}, {}, checks, {}, {},
                                   holding_status="long", horizon=5, now=NOW)
    execution = result["execution"]
    assert "合同正式披露金额" in execution["conditions"]["add"]
    assert "客户取消合同" in execution["conditions"]["review"]
    assert "旧事件" not in str(execution)
    assert execution["event_reference"]["id"] == 2
    assert not execution["ready"]


def test_bullish_revision_of_neutral_thesis_is_not_a_sell_trigger() -> None:
    result = build_decision_layers({**signal("neutral"), "evidence_event_ids": [2]}, {}, [{
        "event_id": 2, "occurred_at": NOW, "status": "complete",
        "falsifiers": ["若净息差显著扩大，则中性判断上修"],
    }], {}, {}, holding_status="long", horizon=5, now=NOW)
    conditions = result["execution"]["conditions"]
    assert "中性判断上修" in conditions["review"]
    assert "净息差" not in conditions["reduce"]


def test_unavailable_holdings_override_entry_direction() -> None:
    result = build_decision_layers(signal(), {}, [], {"status": "ready"}, {
        "status": "blocked", "position_review": {
            "status": "unavailable", "blockers": ["持仓快照时间异常"], "alerts": [],
        }}, holding_status="long", horizon=5, now=NOW)
    assert not result["execution"]["ready"]
    assert result["execution"]["action_code"] == "review"
    assert "先核对真实持仓" in result["execution"]["next_action"]
    assert "持仓快照时间异常" in result["execution"]["reason"]


def test_partial_event_can_supply_successful_security_conditions() -> None:
    result = build_decision_layers(
        signal(), {},
        [{"event_id": 1, "status": "partial", "title": "已验证本股",
          "fact_time_verified": True, "first_disclosed_at": NOW,
          "missing_proof": ["核实收入金额"]}],
        {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert result["execution"]["event_reference"] == {"id": 1, "title": "已验证本股"}
    assert "核实收入金额" in result["execution"]["conditions"]["add"]


@pytest.mark.parametrize("direction", ["bullish", "bearish"])
@pytest.mark.parametrize("account_gap", ["请填写可用现金", "请填写完整组合的当前行业仓位"])
def test_account_inputs_do_not_change_research_candidate(
    direction: str, account_gap: str,
) -> None:
    checks = [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}]
    results = [build_decision_layers(
        signal(direction), {}, checks, {"status": "ready"}, risk,
        holding_status="flat", horizon=5, now=NOW,
    ) for risk in (
        {"status": "ready", "max_buy_quantity": 100},
        {"status": "blocked", "blockers": [account_gap]},
    )]
    complete, missing = results
    assert complete["candidate"] == missing["candidate"]
    assert complete["research"] == missing["research"]
    assert complete["verification"] == missing["verification"]
    assert missing["research"]["status"] == "candidate"
    assert complete["execution"]["ready"] is True
    assert missing["execution"]["ready"] is False
    assert missing["execution"]["blocker_groups"] == {
        "evidence": [], "market": [], "account": [account_gap], "risk": [],
    }
    brief = missing["execution"]["brief"]
    assert brief["research_label"] == missing["research"]["label"]
    assert "账户" in brief["execution_summary"]
    assert account_gap in brief["next_step"]


def test_research_verification_does_not_relabel_unverified_signal_as_candidate() -> None:
    result = build_decision_layers(
        signal(), {}, [{"event_id": 1, "title": "订单线索"}], {"status": "ready"},
        {"status": "blocked", "blockers": ["请填写可用现金"]},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert result["candidate"]["code"] == "positive"
    assert result["research"]["status"] == "verification_pending"
    assert result["research"]["label"] == "正向线索待核实"
    assert result["verification"] == {
        "scope": "first_disclosure", "status": "pending",
        "required_event_ids": [1], "verified_event_ids": [], "missing_event_ids": [],
        "blockers": ["确认《订单线索》的首次披露时间，排除旧消息重发"],
    }
    execution = result["execution"]
    assert not execution["ready"]
    assert "首次披露" in execution["brief"]["next_step"]
    assert "现金" not in execution["brief"]["next_step"]
    assert execution["blocker_groups"]["account"] == ["请填写可用现金"]


def test_known_disclosure_does_not_override_insufficient_signal() -> None:
    result = build_decision_layers(
        {**signal(), "confidence": 0.49}, {},
        [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert result["candidate"]["code"] == "observe"
    assert result["research"]["status"] == "insufficient_signal"
    assert result["verification"]["status"] == "verified"
    assert not result["execution"]["ready"]
    assert any("50%" in gap for gap in result["execution"]["blocker_groups"]["evidence"])


def test_blocker_categories_preserve_all_gates_and_hard_risk_priority() -> None:
    result = build_decision_layers(
        signal(), {}, [], {"status": "blocked", "blockers": ["报价时间缺失、异常或过期"]},
        {"status": "stop_triggered", "blockers": ["请填写可用现金"]},
        holding_status="long", horizon=5, now=NOW,
    )
    execution = result["execution"]
    groups = execution["blocker_groups"]
    assert set(execution["blockers"]) == {gap for gaps in groups.values() for gap in gaps}
    assert groups["evidence"] and groups["market"] and groups["account"] and groups["risk"]
    assert not execution["ready"]
    assert execution["action_code"] == "reduce"
    assert "退出" in execution["next_action"]


def test_unavailable_holdings_preserve_known_research_in_brief() -> None:
    result = build_decision_layers(
        signal(), {}, [{"event_id": 1, "fact_time_verified": True, "first_disclosed_at": NOW}],
        {"status": "ready"}, {"status": "blocked", "blockers": ["持仓快照时间异常"],
        "position_review": {"status": "unavailable", "blockers": ["持仓快照时间异常"]}},
        holding_status="long", horizon=5, now=NOW,
    )
    assert result["research"]["status"] == "candidate"
    execution = result["execution"]
    assert not execution["ready"]
    assert execution["action_code"] == "review"
    assert execution["blocker_groups"]["account"] == ["持仓快照时间异常"]
    assert not execution["blocker_groups"]["risk"]
    assert "正向研究候选" in execution["brief"]["reason"]
    assert "持仓快照时间异常" in execution["brief"]["reason"]


@pytest.mark.parametrize("state,criticality,ready,research_status", [
    ("pending", "critical", False, "proof_pending"),
    ("refuted", "critical", False, "hypothesis_refuted"),
    ("supported", "critical", True, "candidate"),
    ("pending", "non_critical", True, "candidate"),
])
def test_material_conditions_gate_execution_without_hiding_direction(
    state: str, criticality: str, ready: bool, research_status: str,
) -> None:
    result = build_decision_layers(
        signal(), {}, [{"event_id": 1, "status": "complete", "title": "合同公告",
        "fact_time_verified": True, "first_disclosed_at": NOW,
        "missing_proof": ["合同是否生效"], "proof_verification": {"conditions": [
            {"text": "合同是否生效", "status": state, "criticality": criticality},
        ]}}], {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert result["candidate"]["code"] == "positive"
    assert result["research"]["status"] == research_status
    assert result["execution"]["ready"] is ready
    assert bool(result["execution"]["blocker_groups"]["evidence"]) is not ready
    if state == "refuted":
        assert "存在反证" in result["execution"]["next_action"]


def test_missing_structured_review_defaults_material_proof_to_pending() -> None:
    result = build_decision_layers(
        signal(), {}, [{"event_id": 1, "status": "complete", "fact_time_verified": True,
        "first_disclosed_at": NOW, "missing_proof": ["合同是否生效"]}],
        {"status": "ready"}, {"status": "ready", "max_buy_quantity": 100},
        holding_status="flat", horizon=5, now=NOW,
    )
    assert not result["execution"]["ready"]
    assert result["research"]["status"] == "proof_pending"
    assert result["proof_verification"]["critical_pending_count"] == 1


def test_new_supplemental_event_cannot_replace_signal_lead() -> None:
    from trade_news_analysis.services.action_plan import build_action_plan

    evidence = {**signal(), "components": {**signal()["components"], "events": [
        {"event_id": 1, "contribution": 40}, {"event_id": 2, "contribution": 100},
    ]}}
    checks = [{"event_id": identifier, "status": "complete", "title": f"事件{identifier}",
               "first_disclosed_at": NOW - timedelta(hours=2 - identifier),
               "fact_time_verified": True, "missing_proof": [f"条件{identifier}"],
               "falsifiers": [f"反证{identifier}"]} for identifier in (1, 2)]
    result = build_decision_layers(evidence, {}, checks, {}, {},
                                   holding_status="long", horizon=5, now=NOW)
    assert result["execution"]["event_reference"]["id"] == 1
    assert "条件1" in result["execution"]["conditions"]["add"]
    assert "反证1" in result["execution"]["conditions"]["review"]
    plan = build_action_plan({"holding_status": "long"}, evidence, checks, {}, horizon=5, now=NOW)
    tasks = [item for item in plan["tasks"] if item["source_kind"] == "event"]
    assert tasks[0]["source_id"] == 1
    assert any(item["reference"].startswith("补充研究：") for item in tasks
               if item["source_id"] == 2)


def test_no_signal_evidence_has_no_trading_reference() -> None:
    result = build_decision_layers(None, {}, [{
        "event_id": 1, "status": "complete", "occurred_at": NOW,
        "missing_proof": ["仅作补充研究"], "falsifiers": ["补充假设反证"],
    }], {}, {}, holding_status="flat", horizon=5, now=NOW)
    assert result["execution"]["event_reference"] is None
    assert "仅作补充研究" not in str(result["execution"]["conditions"])
