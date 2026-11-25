from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from bs4 import BeautifulSoup, Tag
from fastapi import Request
from fastapi.testclient import TestClient

from trade_news_analysis import research_api
from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.services.risk import build_risk_plan, get_risk_inputs, save_portfolio_risk

from . import test_decisions_api as fixtures
from .test_market_research import NOW
from .test_reduction_readiness import over_limit_position

decisions_client = fixtures.decisions_client


def element(page: Tag, selector: str) -> Tag:
    result = page.select_one(selector)
    assert result is not None, selector
    return result


@pytest.fixture
def risk_page(
    decisions_client: TestClient, session_factory: SessionFactory, settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., BeautifulSoup]:
    original_detail = research_api.research_detail
    with session_factory() as session:
        security_id = over_limit_position(session, settings)
        save_portfolio_risk(session, {"available_cash": None})
        session.commit()

    def render(*, cash: float | None = None, sector: bool = True,
               broker: bool = False) -> BeautifulSoup:
        with session_factory() as session:
            inputs = get_risk_inputs(session, security_id, now=NOW)
            inputs["portfolio"]["available_cash"] = cash
            if not sector:
                inputs["security"]["sector_current_weight"] = None
            if broker:
                inputs["holdings_source"].update(
                    active=True, account_label="测试账户", note="测试成功快照",
                )
            plan = build_risk_plan(session, security_id, now=NOW, risk_inputs=inputs)

        def detail(sid: int, request: Request, *, summary: bool = False) -> dict[str, Any]:
            result = original_detail(sid, request, summary=summary)
            result.update(risk=plan, risk_inputs=inputs)
            return result

        monkeypatch.setattr(research_api, "research_detail", detail)
        response = decisions_client.get("/research", params={"security_id": security_id})
        assert response.status_code == 200
        return BeautifulSoup(response.text, "html.parser")

    return render


def test_cash_gap_is_separate_from_visible_reduction_quantity(
    risk_page: Callable[..., BeautifulSoup],
) -> None:
    page = risk_page()
    buy = page.select_one('[data-risk-operation="buy"]')
    reduce = page.select_one('[data-risk-operation="reduce"]')
    assert buy is not None and reduce is not None
    assert "请填写可用现金" in buy.get_text()
    assert buy.select_one('[data-risk-quantity="buy"]') is None
    assert "可用现金" not in reduce.get_text()
    assert element(reduce, '[data-risk-quantity="reduce"]').get_text() == "100"
    assert element(reduce, '[data-risk-quantity="reduce-now"]').get_text() == "100"
    assert "减仓测算资料齐备" in reduce.get_text()
    assert page.select_one('[data-risk-recovery] a[href="#risk-portfolio"]') is not None
    assert element(page, '#risk-portfolio input[name="available_cash"]')["value"] == ""


def test_cash_and_sector_gaps_do_not_render_executable_quantities(
    risk_page: Callable[..., BeautifulSoup],
) -> None:
    page = risk_page(sector=False)
    buy = page.select_one('[data-risk-operation="buy"]')
    reduce = page.select_one('[data-risk-operation="reduce"]')
    assert buy is not None and reduce is not None
    assert "可用现金" in buy.get_text()
    assert "完整组合的当前行业仓位" in buy.get_text()
    assert "完整组合的当前行业仓位" in reduce.get_text()
    assert "可用现金" not in reduce.get_text()
    assert page.select('[data-risk-quantity]') == []
    assert page.select_one('[data-risk-recovery] a[href="#risk-security"]') is not None
    assert page.select_one('[data-risk-recovery] a[href="#market"]') is not None


def test_zero_cash_is_visible_zero_buy_capacity_and_keeps_reduction(
    risk_page: Callable[..., BeautifulSoup],
) -> None:
    page = risk_page(cash=0)
    assert element(page, '[data-risk-quantity="buy"]').get_text() == "0"
    assert element(page, '[data-risk-quantity="reduce"]').get_text() == "100"
    assert "没有新增股数空间" in element(page, '[data-risk-operation="buy"]').get_text()


def test_broker_fields_remain_readonly_and_recovery_uses_existing_holdings_route(
    risk_page: Callable[..., BeautifulSoup],
) -> None:
    page = risk_page(broker=True)
    for name in ("total_value", "available_cash", "currency", "current_quantity",
                 "current_weight", "average_cost"):
        field = page.select_one(f'#risk input[name="{name}"]')
        assert field is not None and field.has_attr("disabled")
    assert not element(page, '#risk input[name="sector_current_weight"]').has_attr("disabled")
    assert element(page, '#risk input[name="available_cash"]')["value"] == ""
    source = page.select_one("[data-cash-source]")
    assert source is not None
    assert "已结算现金与可用资金的较小值" in source.get_text()
    assert "任一字段缺失时保持未知" in source.get_text()
    assert source.select_one('a[href="/watchlist#holdings-panel"]') is not None
    assert page.select_one('[data-risk-recovery] a[href="/watchlist#holdings-panel"]') is not None
    assert element(page, '[data-risk-quantity="reduce"]').get_text() == "100"
