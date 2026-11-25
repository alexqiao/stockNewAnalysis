from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Security

from . import test_research_browser as browser_fixtures
from .test_company_research import add_comparable_facts

decisions_client = browser_fixtures.decisions_client
decision_security = browser_fixtures.decision_security
research_browser = browser_fixtures.research_browser


@pytest.fixture
def company_browser(
    research_browser: tuple[Any, dict[str, Any]], session_factory: SessionFactory,
    decisions_client: TestClient,
) -> tuple[Any, dict[str, Any]]:
    page, state = research_browser
    with session_factory() as session:
        security = session.get(Security, state["security_id"])
        assert security is not None
        add_comparable_facts(session, security)
        session.commit()
    state["mode"] = "success"

    def static_request(route: Any) -> None:
        url = urlsplit(route.request.url)
        response = decisions_client.get(url.path + ("?" + url.query if url.query else ""))
        route.fulfill(status=response.status_code, headers=dict(response.headers),
                      body=response.content)

    # Jinja's absolute stylesheet URL uses TestClient's host rather than research.test.
    page.route("http://testserver/static/**", static_request)
    return page, state


def open_company(page: Any, state: dict[str, Any]) -> Any:
    page.goto(f'http://research.test/securities/{state["security_id"]}')
    assert page.locator('link[rel="stylesheet"]').evaluate("element => element.sheet !== null")
    panel = page.locator("[data-company-panel]")
    panel.locator("[data-company-editor] summary").click()
    return panel


def fill_profile(panel: Any, reason: str = "收入与现金流增长支持跨财报周期持有") -> Any:
    form = panel.locator("[data-company-form]")
    form.locator('[name="holding_reason"]').fill(reason)
    form.locator('[name="investment_horizon"]').fill("未来三个财报周期")
    form.locator('[name="key_assumptions"]').fill("收入继续增长\n现金流跟随收入改善")
    form.locator('[name="falsifiers"]').fill("收入持续下滑时复核持仓理由")
    panel.locator("[data-company-add-check]").click()
    check = form.locator("[data-company-checkpoint]").last
    for key, value in {
        "metric": "revenue", "period": "quarter", "measure": "value", "operator": "gte",
    }.items():
        check.locator(f'[data-check-field="{key}"]').select_option(value)
    check.locator('[data-check-field="threshold"]').fill("110")
    check.locator('[data-check-field="unit"]').fill("USD")
    check.locator('[data-check-field="rationale"]').fill("季度收入支持持仓理由")
    return form


def test_company_save_displays_actual_financial_period_after_save_and_reload(
    company_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = company_browser
    panel = open_company(page, state)
    form = fill_profile(panel)
    form.locator('[type="submit"]').click()
    expect(panel.locator("[data-company-status]")).to_contain_text("研究档案已保存")
    checks = panel.locator("[data-company-checks]")
    for text in ("符合已设条件", "实际值 120", "USD", "2026-09-30"):
        expect(checks).to_contain_text(text)
    saved = decisions_client.get(
        f'/api/v1/research/securities/{state["security_id"]}/company',
    ).json()
    assert saved["profile"]["payload"]["holding_reason"] == "收入与现金流增长支持跨财报周期持有"
    assert saved["profile"]["payload"]["key_assumptions"] == [
        "收入继续增长", "现金流跟随收入改善",
    ]
    assert saved["thesis"]["checkpoints"][0]["actual"] == 120
    expect(form.locator('[name="expected_revision"]')).to_have_value(
        str(saved["profile"]["revision"]),
    )
    page.reload()
    for text in ("符合已设条件", "实际值 120", "USD", "2026-09-30"):
        expect(checks).to_contain_text(text)
    panel.locator("[data-company-editor] summary").click()
    expect(form.locator('[name="holding_reason"]')).to_have_value(
        saved["profile"]["payload"]["holding_reason"],
    )
    expect(form.locator('[data-check-field="threshold"]')).to_have_value("110")


def test_company_conflict_requires_check_and_explicit_acceptance_without_losing_draft(
    company_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = company_browser
    endpoint = f'/api/v1/research/securities/{state["security_id"]}/company'
    panel = open_company(page, state)
    form = fill_profile(panel, "当前页面的持仓草稿")
    original_revision = form.locator('[name="expected_revision"]').input_value()
    remote = decisions_client.put(endpoint, json={
        "expected_revision": int(original_revision),
        "profile": {"holding_reason": "另一页面确认的最新持仓理由"},
    })
    assert remote.status_code == 200
    with page.expect_response(
        lambda response: response.request.method == "PUT" and response.url.endswith(endpoint),
    ) as response:
        form.locator('[type="submit"]').click()
    assert response.value.status == 409
    status = panel.locator("[data-company-status]")
    expect(status).to_contain_text("当前草稿已保留")
    expect(form.locator('[name="holding_reason"]')).to_have_value("当前页面的持仓草稿")
    expect(form.locator('[data-check-field="threshold"]')).to_have_value("110")
    expect(form.locator('[name="expected_revision"]')).to_have_value(original_revision)
    expect(form).not_to_have_attribute("inert", "")
    form.locator('[type="submit"]').click()
    expect(status).to_contain_text("请先核对服务器版本")
    assert state["saves"] == 1
    panel.locator("[data-company-check-latest]").click()
    expect(panel.locator("[data-company-remote-profile]")).to_contain_text(
        "另一页面确认的最新持仓理由",
    )
    expect(form.locator('[name="expected_revision"]')).to_have_value(original_revision)
    form.locator('[type="submit"]').click()
    expect(status).to_contain_text("请先核对服务器版本")
    assert state["saves"] == 1
    panel.locator("[data-company-accept-revision]").click()
    expect(form.locator('[name="expected_revision"]')).to_have_value(
        str(remote.json()["profile"]["revision"]),
    )
    expect(form.locator('[name="holding_reason"]')).to_have_value("当前页面的持仓草稿")
    form.locator('[type="submit"]').click()
    expect(status).to_contain_text("研究档案已保存")
    saved = decisions_client.get(endpoint).json()
    assert saved["profile"]["payload"]["holding_reason"] == "当前页面的持仓草稿"
    assert saved["profile"]["payload"]["checkpoints"][0]["threshold"] == 110
    assert any(item["payload"]["holding_reason"] == "另一页面确认的最新持仓理由"
               for item in saved["profile"]["history"])


@pytest.mark.parametrize("failure", ["network", "server"])
def test_company_uncertain_save_keeps_draft_until_version_is_checked(
    company_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient, failure: str,
) -> None:
    from playwright.sync_api import expect

    page, state = company_browser
    endpoint = f'/api/v1/research/securities/{state["security_id"]}/company'
    panel = open_company(page, state)
    form = fill_profile(panel)
    state["mode"] = "pending"
    form.locator('[type="submit"]').click()
    expect(form).to_have_attribute("inert", "")
    pending = state["pending"].pop()
    if failure == "network":
        # A lost response may hide a successful commit; checking must read the new revision.
        saved = decisions_client.put(endpoint, json=json.loads(pending.request.post_data))
        assert saved.status_code == 200
        pending.abort()
    else:
        pending.fulfill(status=500, content_type="text/html", body="Unavailable")
    status = panel.locator("[data-company-status]")
    expect(status).to_contain_text("当前草稿已保留")
    if failure == "server":
        expect(status).to_contain_text("HTTP 500")
    expect(form).not_to_have_attribute("inert", "")
    expect(form.locator('[data-check-field="threshold"]')).to_have_value("110")
    form.locator('[name="holding_reason"]').fill("失败后继续编辑的持仓理由")
    state["mode"] = "success"
    form.locator('[type="submit"]').click()
    expect(status).to_contain_text("请先核对服务器版本")
    assert state["saves"] == 1
    panel.locator("[data-company-check-latest]").click()
    expect(panel.locator("[data-company-accept-revision]")).to_be_visible()
    expect(form.locator('[name="holding_reason"]')).to_have_value("失败后继续编辑的持仓理由")
    latest = decisions_client.get(endpoint).json()
    panel.locator("[data-company-accept-revision]").click()
    expect(form.locator('[name="expected_revision"]')).to_have_value(
        str(latest["profile"]["revision"]),
    )
    form.locator('[type="submit"]').click()
    expect(status).to_contain_text("研究档案已保存")
    final = decisions_client.get(endpoint).json()
    assert final["profile"]["payload"]["holding_reason"] == "失败后继续编辑的持仓理由"
    assert state["saves"] == 2


def test_company_capture_does_not_submit_or_reset_open_draft(
    company_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = company_browser
    endpoint = f'/api/v1/research/securities/{state["security_id"]}/company'
    panel = open_company(page, state)
    form = fill_profile(panel, "尚未提交的持仓理由")
    original_revision = form.locator('[name="expected_revision"]').input_value()
    panel.locator("[data-company-capture]").click()
    expect(panel.locator("[data-company-status]")).to_contain_text("当前经营观察已保存")
    expect(form.locator('[name="holding_reason"]')).to_have_value("尚未提交的持仓理由")
    expect(form.locator('[data-check-field="threshold"]')).to_have_value("110")
    expect(form.locator('[name="expected_revision"]')).to_have_value(original_revision)
    expect(form).not_to_have_attribute("inert", "")
    saved = decisions_client.get(endpoint).json()
    assert saved["profile"]["payload"]["holding_reason"] == ""
    assert saved["profile"]["payload"]["checkpoints"] == []
    assert saved["history"]
    assert state["saves"] == 0


def test_company_editor_and_financial_tables_fit_narrow_viewport(
    company_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = company_browser
    page.set_viewport_size({"width": 390, "height": 844})
    panel = open_company(page, state)
    form = fill_profile(panel, "持仓理由与原始披露" * 20)
    form.locator('[type="submit"]').click()
    expect(panel.locator("[data-company-status]")).to_contain_text("研究档案已保存")
    panel.locator("[data-company-check-latest]").click()
    expect(panel.locator("[data-company-remote-profile]")).to_be_visible()
    panel.locator("summary", has_text="研究观察与档案修订记录").click()
    dimensions = page.evaluate("""() => ({
        viewport: document.documentElement.clientWidth,
        document: document.documentElement.scrollWidth,
        body: document.body.scrollWidth,
        widest: [...document.body.querySelectorAll('*')]
            .map(element => ({
                tag: element.tagName, id: element.id, className: element.className,
                right: Math.round(element.getBoundingClientRect().right),
                clientWidth: element.clientWidth, scrollWidth: element.scrollWidth,
                overflowX: getComputedStyle(element).overflowX,
                whiteSpace: getComputedStyle(element).whiteSpace,
                overflowWrap: getComputedStyle(element).overflowWrap
            }))
            .sort((left, right) => right.scrollWidth - left.scrollWidth).slice(0, 12)
    })""")
    if dimensions["document"] > dimensions["viewport"] + 1:
        page.screenshot(path="/tmp/trade-news-company-mobile-before.png", full_page=True)
    assert dimensions["document"] <= dimensions["viewport"] + 1, json.dumps(dimensions)
    assert dimensions["body"] <= dimensions["viewport"] + 1, json.dumps(dimensions)
    assert state["errors"] == []
