from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.services.market_research import get_market_research
from trade_news_analysis.services.risk import (
    build_risk_plan,
    get_risk_inputs,
    save_portfolio_risk,
    save_security_risk,
)

from .test_market_research import NOW
from .test_risk import configure_risk


def over_limit_position(session: Session, settings: Settings) -> int:
    return configure_risk(
        session, settings, current_quantity=300, current_weight=0.3, average_cost=80,
        sector_current_weight=0.35, risk_budget_pct=0.05,
    )


def test_only_missing_cash_blocks_buy_without_erasing_reduction(
    session: Session, settings: Settings,
) -> None:
    security_id = over_limit_position(session, settings)
    save_portfolio_risk(session, {"available_cash": 0})
    no_cash = build_risk_plan(session, security_id, now=NOW)
    save_portfolio_risk(session, {"available_cash": None})
    unknown_cash = build_risk_plan(session, security_id, now=NOW)

    assert no_cash["status"] == "ready"
    assert no_cash["max_buy_quantity"] == 0
    assert no_cash["operation_readiness"]["buy"]["ready"] is True
    assert unknown_cash["status"] == "blocked"
    assert unknown_cash["inputs"]["portfolio"]["available_cash"] is None
    assert unknown_cash["max_buy_quantity"] is None
    assert unknown_cash["blockers"] == ["请填写可用现金"]
    assert unknown_cash["operation_readiness"]["buy"] == {
        "ready": False, "status": "blocked", "blockers": ["请填写可用现金"],
    }
    assert unknown_cash["operation_readiness"]["reduce"] == {
        "ready": True, "status": "ready", "blockers": [],
    }
    assert unknown_cash["required_reduce_quantity"] == 100
    assert unknown_cash["max_reduce_quantity_now"] == 100
    for field in (
        "required_reduce_quantity", "max_reduce_quantity_now", "target_quantity_cap",
        "daily_liquidity_quantity_cap", "loss_per_share", "loss_budget_amount",
        "current_position_value", "unrealized_pnl", "stop_triggered",
    ):
        assert unknown_cash[field] == no_cash[field]


@pytest.mark.parametrize("gap", ["sector", "price", "volume", "currency", "holding", "total"])
def test_non_cash_dependencies_still_block_reduction(
    session: Session, settings: Settings, gap: str,
) -> None:
    security_id = over_limit_position(session, settings)
    save_portfolio_risk(session, {"available_cash": None})
    inputs = get_risk_inputs(session, security_id, now=NOW)
    market = get_market_research(session, security_id, now=NOW)
    if gap == "sector":
        inputs["security"]["sector_current_weight"] = None
    elif gap == "price":
        market["quote"]["price"] = None
    elif gap == "volume":
        market["liquidity"]["sizing_volume_ready"] = False
    elif gap == "currency":
        inputs["portfolio"]["currency"] = "CNY"
    elif gap == "holding":
        inputs["security"]["current_quantity"] = 30
    else:
        inputs["portfolio"]["total_value"] = None

    result = build_risk_plan(
        session, security_id, now=NOW, market_data=market, risk_inputs=inputs,
    )

    assert result["status"] == "blocked"
    assert result["max_buy_quantity"] is None
    assert result["required_reduce_quantity"] is None
    assert result["max_reduce_quantity_now"] is None
    assert result["operation_readiness"]["reduce"]["ready"] is False
    assert result["operation_readiness"]["reduce"]["blockers"]
    assert "请填写可用现金" not in result["operation_readiness"]["reduce"]["blockers"]


def test_estimated_sector_and_incomplete_holdings_are_not_ready_to_reduce(
    session: Session, settings: Settings,
) -> None:
    security_id = over_limit_position(session, settings)
    inputs = get_risk_inputs(session, security_id, now=NOW)
    for field, message in (
        ("defaults_blockers", "自动行业仓位覆盖不完整，请核对并保存完整行业仓位"),
        ("holdings_source", "持仓资料不完整"),
    ):
        changed = {**inputs, "holdings_source": {**inputs["holdings_source"]}}
        if field == "holdings_source":
            changed[field]["blockers"] = [message]
        else:
            changed[field] = [message]
        result = build_risk_plan(session, security_id, now=NOW, risk_inputs=changed)
        assert result["required_reduce_quantity"] is None
        assert message in result["operation_readiness"]["reduce"]["blockers"]


@pytest.mark.parametrize("quantity,weight,reduction", [(100, 0.1, 0), (300, 0.3, 100)])
def test_insufficient_cash_is_zero_buy_capacity_without_losing_reduction(
    session: Session, settings: Settings, quantity: int, weight: float, reduction: int,
) -> None:
    security_id = over_limit_position(session, settings)
    save_security_risk(session, security_id, {
        "current_quantity": quantity, "current_weight": weight,
    })
    save_portfolio_risk(session, {"available_cash": 1})
    result = build_risk_plan(session, security_id, now=NOW)
    assert result["max_buy_quantity"] == 0
    assert result["required_reduce_quantity"] == reduction
    assert result["operation_readiness"]["buy"]["ready"] is True
    assert result["operation_readiness"]["reduce"]["ready"] is True


def test_missing_broker_cash_does_not_use_balance_or_margin_funds(
    session: Session, settings: Settings,
) -> None:
    security_id = over_limit_position(session, settings)
    inputs: dict[str, Any] = get_risk_inputs(session, security_id, now=NOW)
    inputs["holdings_source"]["active"] = True
    inputs["portfolio"].update(available_cash=None, cash_balance=50_000, available_funds=100_000)
    result = build_risk_plan(session, security_id, now=NOW, risk_inputs=inputs)
    assert result["max_buy_quantity"] is None
    assert result["required_reduce_quantity"] == 100
    assert result["operation_readiness"]["buy"]["blockers"] == [
        "券商尚未提供完整的可用现金，请同步持仓补充数据",
    ]


def test_stop_reduction_remains_available_when_cash_is_unknown(
    session: Session, settings: Settings,
) -> None:
    security_id = over_limit_position(session, settings)
    save_portfolio_risk(session, {"available_cash": None})
    save_security_risk(session, security_id, {"stop_price": 101})
    result = build_risk_plan(session, security_id, now=NOW)
    assert result["status"] == "blocked"
    assert result["max_buy_quantity"] is None
    assert result["required_reduce_quantity"] == 300
    assert result["operation_readiness"]["reduce"]["status"] == "stop_triggered"
