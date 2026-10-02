from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from trade_news_analysis.services.judgment import build_watchlist_judgment
from trade_news_analysis.services.scoring import FRESHNESS_RULE_VERSION


def signal(
    direction: str = "bullish", *, conflict: float = 0.1
) -> dict[str, Any]:
    return {
        "horizon": 5,
        "score": 24.0,
        "decision_score": 24.0,
        "direction": direction,
        "confidence": 0.7,
        "conflict": conflict,
        "evidence_event_ids": [7],
        "components": {
            "events": [
                {
                    "event_id": 7,
                    "direction": direction,
                    "contribution": 24.0,
                }
            ]
        },
    }


def pe_summary(valuation_status: str = "below_range") -> dict[str, Any]:
    labels = {
        "below_range": "当前价偏低",
        "within_range": "当前价位于合理区间",
        "above_range": "当前价偏高",
    }
    return {
        "status": "ready",
        "valuation_status": valuation_status,
        "valuation_label": labels[valuation_status],
        "valuation_year": 2027,
        "current_implied_pe": 18.0,
        "pe_low": 20.0,
        "pe_high": 30.0,
    }


@pytest.mark.parametrize(
    ("direction", "valuation_status", "expected_label"),
    [
        ("bullish", "below_range", "催化与估值共振"),
        ("bullish", "above_range", "催化偏多，估值承压"),
        ("bearish", "above_range", "新闻与估值双重承压"),
        ("neutral", "below_range", "估值有空间，催化不足"),
    ],
)
def test_combined_judgment_matrix(
    direction: str, valuation_status: str, expected_label: str
) -> None:
    result = build_watchlist_judgment(
        signal(direction), pe_summary(valuation_status), {7: "公司获得新增订单"}
    )

    assert result["label"] == expected_label
    assert "18.0x" in result["summary"]
    assert result["key_events"] == ["公司获得新增订单"]


def test_combined_judgment_exposes_missing_pe_inputs() -> None:
    result = build_watchlist_judgment(
        signal(),
        {"status": "needs_input", "valuation_status": "unavailable"},
    )

    assert result["status"] == "incomplete"
    assert result["label"] == "新闻偏多，PE 估值待补"
    assert "是否已经计价还需市场预期和事件前后行情" in result["summary"]


def test_high_conflict_downgrades_directional_signal() -> None:
    result = build_watchlist_judgment(
        signal("bullish", conflict=0.6), pe_summary("below_range")
    )

    assert result["status"] == "caution"
    assert result["label"] == "新闻证据冲突"
    assert result["stance"] == "等待验证"


def test_macro_context_is_kept_separate_from_directional_judgment() -> None:
    macro = {
        "event_id": 12,
        "title": "美国非农就业增加 16.2 万",
        "direction_note": "缺少市场一致预期，暂不计入个股方向",
    }

    result = build_watchlist_judgment(
        None, {"status": "needs_data"}, macro_context=macro
    )

    assert result["macro"] == macro
    assert result["label"] == "新闻与估值数据不足"


NOW = datetime(2026, 9, 15, 12, tzinfo=UTC)


def fresh_signal(direction: str = "bullish", **changes: Any) -> dict[str, Any]:
    value = signal(direction)
    value.update(
        as_of=NOW,
        score=24.0 if direction == "bullish" else -24.0,
        decision_score=24.0 if direction == "bullish" else -24.0,
    )
    value.update(changes)
    return value


def fresh_pe(valuation_status: str = "below_range", **changes: Any) -> dict[str, Any]:
    value = pe_summary(valuation_status)
    value.update(
        current_price=100.0,
        price_as_of=NOW,
        price_provenance="auto",
        source_status="ready",
    )
    value.update(changes)
    return value


@pytest.mark.parametrize("exchange_rule", [False, True])
@pytest.mark.parametrize("valuation_ready", [False, True])
def test_holiday_signal_age_and_pending_explanation_use_the_recorded_rule(
    exchange_rule: bool, valuation_ready: bool,
) -> None:
    now = datetime(2026, 10, 6, 8, tzinfo=UTC)
    current = fresh_signal(as_of=datetime(2026, 9, 30, 8, tzinfo=UTC))
    if exchange_rule:
        current["components"].update(freshness_rule_version=FRESHNESS_RULE_VERSION, market="A")
    pe = fresh_pe(price_as_of=now)
    if not valuation_ready:
        pe.update(status="needs_input", valuation_status="unavailable")
    action = build_watchlist_judgment(
        current, pe, holding_status="flat", now=now,
    )["action"]
    if exchange_rule:
        assert not any("新闻信号已超过" in blocker for blocker in action["blockers"])
        assert action["code"] == ("buy_candidate" if valuation_ready else "wait")
        if not valuation_ready:
            assert action["label"] == "补合适估值依据"
        assert "信号最多 1 个已收盘交易日" in action["policy_note"]
    else:
        assert "新闻信号已超过 1 个工作日，需刷新" in action["blockers"]
        assert action["code"] == "wait"
        assert action["label"] == "补当前事件依据"


@pytest.mark.parametrize("market", [None, "UNKNOWN", "US"])
def test_exchange_signal_with_unknown_calendar_blocks_action_and_explanation(
    market: str | None,
) -> None:
    now = datetime(1900, 1, 2, tzinfo=UTC) if market == "US" else NOW
    current = fresh_signal(as_of=now, components={
        "freshness_rule_version": FRESHNESS_RULE_VERSION, "market": market,
    })
    action = build_watchlist_judgment(
        current, fresh_pe(price_as_of=now), holding_status="flat", now=now,
    )["action"]
    assert action["code"] == "wait"
    assert "交易日历不可用，无法确认新闻信号时效" in action["blockers"]
    assert "交易日历不可用" in action["reason"]


def test_exchange_signal_expires_after_actual_completed_sessions() -> None:
    now = datetime(2026, 10, 9, 8, tzinfo=UTC)
    current = fresh_signal(as_of=datetime(2026, 9, 30, 8, tzinfo=UTC))
    current["components"].update(freshness_rule_version=FRESHNESS_RULE_VERSION, market="A")
    action = build_watchlist_judgment(
        current, fresh_pe(price_as_of=now), holding_status="flat", now=now,
    )["action"]
    assert action["code"] == "wait"
    assert "新闻信号已超过 1 个已收盘交易日，需更新" in action["blockers"]


def test_legacy_signal_with_null_components_preserves_its_action_and_policy() -> None:
    action = build_watchlist_judgment(
        fresh_signal(components=None), fresh_pe(), holding_status="flat", now=NOW,
    )["action"]
    assert action["code"] == "buy_candidate"
    assert "信号最多 1 个工作日" in action["policy_note"]


@pytest.mark.parametrize(
    ("holding_status", "direction", "valuation_status", "expected"),
    [
        ("flat", "bullish", "below_range", "buy_candidate"),
        ("flat", "bullish", "within_range", "buy_candidate"),
        ("flat", "bullish", "above_range", "wait"),
        ("long", "bullish", "below_range", "hold"),
        ("long", "bullish", "within_range", "hold"),
        ("long", "bullish", "above_range", "review"),
        ("flat", "bearish", "below_range", "avoid"),
        ("long", "bearish", "below_range", "reduce"),
        ("long", "bearish", "within_range", "reduce"),
        ("long", "bearish", "above_range", "sell_candidate"),
    ],
)
def test_position_changes_action(
    holding_status: str, direction: str, valuation_status: str, expected: str
) -> None:
    result = build_watchlist_judgment(
        fresh_signal(direction),
        fresh_pe(valuation_status),
        holding_status=holding_status,
        now=NOW,
    )

    assert result["action"]["code"] == expected
    assert result["action"]["holding_status"] == holding_status
    assert result["action"]["entry_conditions"]
    assert result["action"]["exit_conditions"]
    assert result["action"]["as_of"] == NOW


def test_unknown_holding_shows_both_scenarios_without_assuming_position() -> None:
    action = build_watchlist_judgment(fresh_signal(), fresh_pe(), now=NOW)["action"]

    assert action["code"] == "review"
    assert action["holding_status"] == "unknown"
    assert action["flat_action"]["code"] == "buy_candidate"
    assert action["long_action"]["code"] == "hold"
    assert "持仓状态未填写" in action["blockers"]
    assert "尚未回测" in action["policy_note"]
    assert "不是胜率" in action["policy_note"]
    assert "不是短期目标价或止损价" in action["policy_note"]


@pytest.mark.parametrize(
    "changes",
    [
        {"as_of": None},
        {"as_of": "invalid"},
        {"as_of": NOW - timedelta(days=4)},
        {"as_of": NOW + timedelta(minutes=6)},
        {"evidence_event_ids": []},
        {"confidence": 0.49},
        {"confidence": float("nan")},
        {"decision_score": 19.99},
        {"decision_score": float("inf")},
        {"decision_score": -24.0},
        {"conflict": 0.35},
        {"conflict": None},
        {"conflict": float("nan")},
    ],
)
def test_signal_gaps_prevent_buying(changes: dict[str, Any]) -> None:
    action = build_watchlist_judgment(
        fresh_signal(**changes), fresh_pe(), holding_status="flat", now=NOW
    )["action"]

    assert action["code"] == "wait"
    assert action["blockers"]
    assert action["next_steps"]


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "needs_input"},
        {"status": "not_applicable"},
        {"current_price": None},
        {"price_as_of": None, "updated_at": NOW},
        {"price_as_of": NOW - timedelta(days=6)},
        {"price_as_of": NOW + timedelta(minutes=6)},
        {"source_status": "error", "updated_at": NOW},
        {"valuation_year": 2025},
    ],
)
def test_valuation_gaps_prevent_buying(changes: dict[str, Any]) -> None:
    action = build_watchlist_judgment(
        fresh_signal(), fresh_pe(**changes), holding_status="flat", now=NOW
    )["action"]

    assert action["code"] == "wait"
    assert action["blockers"]


def test_neutral_high_conflict_is_reported_before_neutral_direction() -> None:
    result = build_watchlist_judgment(
        fresh_signal("neutral", decision_score=0, conflict=1.0),
        fresh_pe(),
        holding_status="long",
        now=NOW,
    )

    assert result["news"]["state"] == "mixed"
    assert result["label"] == "新闻证据冲突"
    assert result["action"]["code"] == "review"


@pytest.mark.parametrize("valuation", [{"status": "needs_input"}, fresh_pe(price_as_of=None)])
def test_missing_valuation_does_not_suppress_strong_bearish_risk(
    valuation: dict[str, Any],
) -> None:
    action = build_watchlist_judgment(
        fresh_signal("bearish"), valuation, holding_status="long", now=NOW
    )["action"]

    assert action["code"] == "reduce"
    assert action["blockers"] == []
    assert action["next_steps"]


def test_stale_high_valuation_cannot_escalate_reduction_to_sell() -> None:
    action = build_watchlist_judgment(
        fresh_signal("bearish"),
        fresh_pe("above_range", price_as_of=NOW - timedelta(days=7)),
        holding_status="long",
        now=NOW,
    )["action"]

    assert action["code"] == "reduce"


@pytest.mark.parametrize("other_is_fresh", [True, False])
def test_only_current_strong_opposite_horizon_blocks_entry(other_is_fresh: bool) -> None:
    other = fresh_signal("bearish", horizon=20)
    if not other_is_fresh:
        other["as_of"] = NOW - timedelta(days=7)
    action = build_watchlist_judgment(
        fresh_signal(),
        fresh_pe(),
        holding_status="flat",
        signals_by_horizon={"20": other},
        now=NOW,
    )["action"]

    assert action["code"] == ("wait" if other_is_fresh else "buy_candidate")


def test_opposite_horizon_does_not_suppress_existing_holding_risk() -> None:
    action = build_watchlist_judgment(
        fresh_signal("bearish"),
        fresh_pe("above_range"),
        holding_status="long",
        signals_by_horizon={"20": fresh_signal("bullish", horizon=20)},
        now=NOW,
    )["action"]

    assert action["code"] == "sell_candidate"


def test_social_opinion_adds_verification_without_overriding_event_direction() -> None:
    social = {
        "post_count": 1,
        "conflicts": ["相关博主观点偏空"],
        "verification_needs": ["核实博主引用的订单数据"],
    }
    result = build_watchlist_judgment(
        fresh_signal(),
        fresh_pe(),
        holding_status="flat",
        social_context=social,
        now=NOW,
    )

    assert result["social"] == social
    assert result["action"]["code"] == "buy_candidate"
    assert "核实博主引用的订单数据" in result["action"]["next_steps"]
    assert any("社交观点不直接增加" in step for step in result["action"]["next_steps"])


def test_social_opinion_alone_cannot_create_a_buy_signal() -> None:
    action = build_watchlist_judgment(
        None,
        fresh_pe(),
        holding_status="flat",
        social_context={"post_count": 8, "stance_counts": {"bullish": 8}},
        now=NOW,
    )["action"]

    assert action["code"] == "wait"


def test_freshness_thresholds_and_naive_sqlite_timestamps() -> None:
    action = build_watchlist_judgment(
        fresh_signal(
            as_of=(NOW - timedelta(days=1)).replace(tzinfo=None),
            confidence=0.5,
            decision_score=20,
            conflict=0.349,
        ),
        fresh_pe(price_as_of=(NOW - timedelta(days=5)).isoformat()),
        holding_status="flat",
        now=NOW.replace(tzinfo=None),
    )["action"]

    assert action["code"] == "buy_candidate"


def test_manually_confirmed_quote_is_independent_of_automatic_refresh_failure() -> None:
    action = build_watchlist_judgment(
        fresh_signal(),
        fresh_pe(price_provenance="manual", source_status="error"),
        holding_status="flat",
        now=NOW,
    )["action"]

    assert action["code"] == "buy_candidate"


def test_withdrawn_evidence_does_not_reappear_as_key_event() -> None:
    result = build_watchlist_judgment(
        fresh_signal(evidence_event_ids=[]), fresh_pe(), {7: "已经撤回的利好"}, now=NOW
    )

    assert result["key_events"] == []
    assert result["action"]["flat_action"]["code"] == "wait"


@pytest.mark.parametrize(
    ("holding_status", "news", "valuation", "label", "reason_fragment"),
    [
        (
            "long",
            fresh_signal(as_of=NOW - timedelta(days=7)),
            fresh_pe(price_as_of=NOW - timedelta(days=7), status="needs_input"),
            "先更新报价",
            "报价已超过 3 个工作日",
        ),
        (
            "flat",
            fresh_signal(),
            fresh_pe(price_as_of=None),
            "先更新报价",
            "报价时间缺失",
        ),
        (
            "long",
            fresh_signal(),
            fresh_pe(source_status="error"),
            "先更新报价",
            "自动报价来源最近刷新失败",
        ),
        (
            "long",
            fresh_signal(as_of=NOW - timedelta(days=7)),
            fresh_pe(status="needs_input"),
            "补当前事件依据",
            "新闻信号已超过 1 个工作日",
        ),
        (
            "flat",
            fresh_signal(as_of=None),
            fresh_pe(),
            "补当前事件依据",
            "新闻信号时间缺失",
        ),
        (
            "long",
            fresh_signal(evidence_event_ids=[]),
            fresh_pe(),
            "等待可验证催化",
            "缺少仍有效的事件依据",
        ),
        (
            "flat",
            None,
            fresh_pe(status="needs_input"),
            "等待可验证催化",
            "没有可用的个股新闻信号",
        ),
        (
            "long",
            fresh_signal("neutral", conflict=0.8, decision_score=0),
            fresh_pe(status="needs_input"),
            "先核对分歧",
            "暂缓加仓",
        ),
        (
            "flat",
            fresh_signal(conflict=0.35),
            fresh_pe(),
            "先核对分歧",
            "暂缓建仓",
        ),
        (
            "long",
            fresh_signal(confidence=0.3),
            fresh_pe(status="needs_input"),
            "补合适估值依据",
            "PE 盈利和估值假设不完整",
        ),
        (
            "flat",
            fresh_signal(),
            fresh_pe(status="not_applicable"),
            "补合适估值依据",
            "PE 方法不适用",
        ),
        (
            "long",
            fresh_signal(),
            fresh_pe(valuation_year=2025),
            "补合适估值依据",
            "第一预测年度已过去",
        ),
        (
            "long",
            fresh_signal(confidence=0.3),
            fresh_pe("above_range"),
            "核对估值是否透支",
            "高于 PE 假设区间上沿",
        ),
        (
            "long",
            fresh_signal(confidence=0.3),
            fresh_pe(),
            "暂缓加仓，等待明确催化",
            "新闻置信度未达到 50%",
        ),
        (
            "flat",
            fresh_signal("neutral", decision_score=0),
            fresh_pe(),
            "暂缓建仓，等待明确催化",
            "新闻尚未形成明确方向",
        ),
    ],
)
def test_pending_action_names_the_first_gap_to_resolve(
    holding_status: str,
    news: dict[str, Any] | None,
    valuation: dict[str, Any],
    label: str,
    reason_fragment: str,
) -> None:
    action = build_watchlist_judgment(
        news, valuation, holding_status=holding_status, now=NOW
    )["action"]

    assert action["code"] == ("review" if holding_status == "long" else "wait")
    assert action["label"] == label
    assert reason_fragment in action["reason"]
    assert action["blockers"]


def test_pending_action_keeps_all_gaps_when_price_has_priority() -> None:
    action = build_watchlist_judgment(
        fresh_signal(as_of=None, confidence=0.3),
        fresh_pe(price_as_of=None, status="needs_input"),
        holding_status="long",
        now=NOW,
    )["action"]

    assert action["label"] == "先更新报价"
    assert "报价缺口本身不构成卖出理由" in action["reason"]
    assert any("新闻信号时间缺失" in item for item in action["blockers"])
    assert any("新闻置信度" in item for item in action["blockers"])
    assert any("报价时间缺失" in item for item in action["blockers"])
    assert any("PE 盈利和估值假设不完整" in item for item in action["blockers"])


def test_bearish_risk_label_takes_priority_over_missing_quote() -> None:
    action = build_watchlist_judgment(
        fresh_signal("bearish"),
        fresh_pe(price_as_of=None, status="needs_input"),
        holding_status="long",
        now=NOW,
    )["action"]

    assert action["code"] == "reduce"
    assert action["label"] == "减仓候选"
    assert any("报价时间缺失" in item for item in action["next_steps"])


def test_cross_horizon_conflict_names_the_actual_entry_blocker() -> None:
    action = build_watchlist_judgment(
        fresh_signal(),
        fresh_pe(),
        holding_status="flat",
        signals_by_horizon={"20": fresh_signal("bearish", horizon=20)},
        now=NOW,
    )["action"]

    assert action["code"] == "wait"
    assert action["label"] == "等待周期方向一致"
    assert "其他周期的有效负面信号冲突" in action["reason"]
