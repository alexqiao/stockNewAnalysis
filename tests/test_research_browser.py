from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.services.research_workflow import list_claims, sync_x_claims

from . import test_research_api as api_fixtures
from .test_research_workflow import saved_post

decisions_client = api_fixtures.decisions_client
decision_security = api_fixtures.decision_security


@pytest.fixture
def research_browser(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    playwright_api = pytest.importorskip("playwright.sync_api")
    now = datetime.now(UTC)
    with session_factory() as session:
        saved_post(session, published_at=now - timedelta(hours=1))
        sync_x_claims(session, now)
        claim = list_claims(session, now=now)[0]
        session.commit()
    state: dict[str, Any] = {
        "mode": "pending", "pending": [], "saves": 0, "errors": [], "claim": claim,
        "security_id": decision_security[0], "refresh_mode": "success", "refreshes": [],
        "run_pending": [], "run_polls": 0, "run_mode": "pending", "history_reads": 0,
        "records_mode": "success", "records_reads": [], "records_pending": [],
    }

    def route_request(route: Any) -> None:
        request = route.request
        url = urlsplit(request.url)
        if url.hostname != "research.test":
            route.abort()
            return
        if url.path.endswith("/records"):
            params = {key: values[0] for key, values in parse_qs(url.query).items()}
            state["records_reads"].append(params)
            older = "before_id" in params
            record = {
                "id": 1 if older else 2, "security_id": decision_security[0],
                "title": "Older record" if older else '<img src=x onerror="window.injected=true">',
                "concept": "Revenue", "value": 100, "unit": "USD", "period_end": "2026-09-30",
                "source": "fixture", "source_url": "https://example.test/report" if older else
                    "javascript:window.injected=true",
                "event_key": "record-1" if older else "record-2", "revision": 1,
                "scheduled_date": "2026-10-03", "timezone": "America/New_York",
                "time_precision": "date", "status": "confirmed", "metric": "revenue",
                "financial_period": "2026Q3", "is_pre_release": True,
            }
            result = {"items": [record], "next_cursor": None if older else 2,
                      "total": 2, "as_of": params["as_of"]}
            if state["records_mode"] == "pending":
                state["records_pending"].append((route, result))
            elif state["records_mode"] == "network":
                route.abort()
            elif state["records_mode"] == "server":
                route.fulfill(status=503, content_type="text/html", body="Unavailable")
            else:
                route.fulfill(json=result)
            return
        if url.path.endswith("/daily-bars"):
            route.fulfill(json={"bars": [], "available_adjustments": [], "sync_status": "failed",
                                "next_retry_at": (now + timedelta(days=1)).isoformat()})
            return
        if url.path == "/api/v1/runs/777":
            state["run_polls"] += 1
            if state["run_mode"] == "pending":
                state["run_pending"].append(route)
            else:
                route.fulfill(json={"id": 777, "status": "completed", "is_terminal": True})
            return
        if url.path.endswith("/pe-analysis/refresh"):
            if state["refresh_mode"] == "pending":
                state["refreshes"].append(route)
            else:
                route.fulfill(json={})
            return
        if request.method in {"PUT", "PATCH"}:
            state["saves"] += 1
            if state["mode"] == "pending":
                state["pending"].append(route)
                return
            if state["mode"] == "network":
                route.abort()
                return
        if url.path == f"/api/v1/research/claims/{claim['id']}" and request.method == "GET":
            state["history_reads"] += 1
        headers = {"Content-Type": request.headers["content-type"]} \
            if "content-type" in request.headers else {}
        response = decisions_client.request(
            request.method, url.path + ("?" + url.query if url.query else ""),
            content=request.post_data, headers=headers,
        )
        route.fulfill(status=response.status_code, headers=dict(response.headers),
                      body=response.content)

    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        except playwright_api.Error as exc:
            missing = "executable" in str(exc).lower() or "not found" in str(exc).lower()
            if missing and not os.getenv("CI"):
                pytest.skip("Local Chrome is required for research interaction tests")
            raise
        try:
            page = browser.new_page()
            page.route("**/*", route_request)
            page.on("pageerror", lambda error: state["errors"].append(str(error)))
            yield page, state
            assert state["errors"] == []
        finally:
            browser.close()


def test_research_form_freezes_recovers_and_keeps_other_drafts(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    requests = []
    page.on("request", lambda request: requests.append(urlsplit(request.url).path))
    page.goto("http://research.test/research")
    form = page.locator('.research-form[data-endpoint="/api/v1/research/portfolio"]')
    form.locator('[name="total_value"]').fill("123456")
    other = page.locator('[name="risk_budget_pct"]')
    other.fill("0.031")
    form.locator("button").click()
    expect(form).to_have_attribute("inert", "")
    page.evaluate("""document.querySelector('[data-endpoint="/api/v1/research/portfolio"]')
      .dispatchEvent(new Event('submit', {bubbles: true, cancelable: true}))""")
    assert state["saves"] == 1
    state["pending"].pop().fulfill(status=500, content_type="text/html", body="Unavailable")
    expect(form.locator('[role="status"]')).to_contain_text("HTTP 500")
    expect(form).not_to_have_attribute("inert", "")
    expect(form.locator('[name="total_value"]')).to_have_value("123456")
    state["mode"] = "network"
    form.locator("button").click()
    expect(form.locator('[role="status"]')).to_contain_text("Failed to fetch")
    state["mode"] = "success"
    form.locator('[name="currency"]').fill("USD")
    form.locator("button").click()
    expect(form.locator('[role="status"]')).to_contain_text("已保存并更新")
    expect(other).to_have_value("0.031")
    assert state["saves"] == 3
    assert requests.count("/research") == 1
    assert any(path.endswith("/sections/risk") for path in requests)
    assert "/api/v1/research/calibration" not in requests


def test_older_section_response_cannot_replace_a_later_save(
    research_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    state["mode"] = "success"
    page.goto(f'http://research.test/research?security_id={state["security_id"]}')
    delayed = []

    def delay_section(route: Any) -> None:
        body = decisions_client.get(urlsplit(route.request.url).path).text
        sequence = len(delayed) + 1
        delayed.append((route, body.replace('id="risk"', f'id="risk" data-reply="{sequence}"')))

    page.route("**/sections/risk", delay_section)
    portfolio, stock = page.locator("#risk-portfolio"), page.locator("#risk-security")
    portfolio.locator('[name="currency"]').fill("USD")
    with page.expect_request("**/sections/risk"):
        portfolio.locator("button").click()
    stock.locator('[name="stop_price"]').fill("81")
    with page.expect_request("**/sections/risk"):
        stock.locator("button").click()
    for route, body in reversed(delayed):
        route.fulfill(content_type="text/html", body=body)
    expect(stock.locator('[role="status"]')).to_contain_text("已保存并更新")
    expect(portfolio.locator('[role="status"]')).to_contain_text("已保存并更新")
    expect(page.locator("#risk")).to_have_attribute("data-reply", "2")
    expect(stock.locator('[name="stop_price"]')).to_have_value("81")
    expect(stock.locator("#risk-note-stop_price")).to_have_attribute("data-source", "manual")


def test_claim_conflict_keeps_draft_and_requires_explicit_revision_acknowledgement(
    research_browser: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto("http://research.test/research")
    item = page.locator(f'#claim-{state["claim"]["id"]}')
    item.locator('[data-claim-editor] summary').click()
    form = item.locator('form[data-workflow-form="claim"]')
    form.locator('[name="note"]').fill("本页面的未提交核验草稿")
    external = decisions_client.patch(f'/api/v1/research/claims/{state["claim"]["id"]}', json={
        "expected_revision": state["claim"]["revision"], "status": "pending",
        "note": "另一页面的最新核验",
    })
    assert external.status_code == 200
    state["mode"] = "success"
    form.locator('button[type="submit"]').click()
    expect(form.locator('[data-conflict]')).to_contain_text("另一页面的最新核验")
    expect(form.locator('[name="note"]')).to_have_value("本页面的未提交核验草稿")
    expect(form).not_to_have_attribute("inert", "")
    form.locator('[data-conflict] button').click()
    form.locator('button[type="submit"]').click()
    expect(form.locator('[data-workflow-message]')).to_contain_text("已保存核验记录")
    latest = decisions_client.get(f'/api/v1/research/claims/{state["claim"]["id"]}').json()
    assert latest["note"] == "本页面的未提交核验草稿"
    assert state["history_reads"] == 0
    item.locator('.workflow-history summary').click()
    expect(item.locator('.workflow-history')).to_have_attribute('data-loaded', 'true')
    assert state["history_reads"] == 1


def test_pe_automatic_refresh_keeps_draft_and_save_recovers_after_errors(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    state["refresh_mode"] = "pending"
    page.goto(f'http://research.test/securities/{state["security_id"]}')
    root = page.locator('#pe-analysis')
    # The initial provider refresh intentionally remains pending while the user edits.
    root.locator('details summary').click()
    root.locator('[data-override="price"]').fill("123.45")
    root.locator('[data-basis-field="reporting_currency"]').fill("cny")
    root.locator('[data-basis-field="quote_share_unit"]').select_option("adr")
    root.locator('[data-basis-field="adr_ratio"]').fill("2")
    assert len(state["refreshes"]) == 1
    state["refreshes"].pop().fulfill(json={})
    expect(root.locator('#pe-message')).to_contain_text("草稿已保留")
    expect(root.locator('[data-override="price"]')).to_have_value("123.45")
    expect(root.locator('[data-basis-field="adr_ratio"]')).to_have_value("2")
    root.locator('#save-pe').click()
    expect(root).to_have_attribute('inert', '')
    page.evaluate("document.getElementById('save-pe').click()")
    assert state["saves"] == 1
    request = state["pending"].pop()
    sent = request.request.post_data_json
    assert sent["basis_scope"] == "all_inputs" and sent["override_basis"]["adr_ratio"] == 2
    assert sent["override_basis"]["reporting_currency"] == "CNY"
    assert sent["override_basis"]["quote_share_unit"] == "adr"
    request.fulfill(status=500, content_type="text/html", body="Unavailable")
    expect(root.locator('#pe-message')).to_contain_text('HTTP 500')
    expect(root.locator('[data-override="price"]')).to_have_value('123.45')
    state["mode"] = 'network'
    root.locator('#save-pe').click()
    expect(root.locator('#pe-message')).to_contain_text('操作失败')
    state["mode"] = 'success'
    root.locator('#save-pe').click()
    expect(root.locator('#pe-message')).to_contain_text('已保存并重算')
    assert state["saves"] == 3


def test_run_poller_is_serial_and_restores_after_reload(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto('http://research.test/research')
    page.evaluate("RunPoller.start({runId:777, storageKey:'research-active-run', intervalMs:10})")
    page.wait_for_function("sessionStorage.getItem('research-active-run') === '777'")
    page.wait_for_timeout(80)
    assert state['run_polls'] == 1
    state['run_mode'] = 'complete'
    page.reload()
    expect(page.locator('#research-message')).to_contain_text('刷新完成')
    assert state['run_polls'] == 2
    assert page.evaluate("sessionStorage.getItem('research-active-run')") is None
    expect(page.locator('#refresh-research')).to_be_enabled()


def test_claim_pending_save_blocks_duplicate_and_recovers_with_draft(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto("http://research.test/research")
    item = page.locator(f'#claim-{state["claim"]["id"]}')
    item.locator('[data-claim-editor] summary').click()
    form = item.locator('form[data-workflow-form="claim"]')
    form.locator('[name="note"]').fill("延迟期间保留草稿")
    form.locator('button[type="submit"]').click()
    expect(form).to_have_attribute('inert', '')
    form.evaluate(
        "form => form.dispatchEvent(new Event('submit', {bubbles:true, cancelable:true}))",
    )
    assert state['saves'] == 1
    state['pending'].pop().fulfill(status=500, content_type='text/html', body='Unavailable')
    expect(form.locator('[data-workflow-message]')).to_contain_text('HTTP 500')
    expect(form.locator('[name="note"]')).to_have_value('延迟期间保留草稿')
    expect(form).not_to_have_attribute('inert', '')
    state['mode'] = 'network'
    form.locator('button[type="submit"]').click()
    expect(form.locator('[data-workflow-message]')).to_contain_text('Failed to fetch')
    state['mode'] = 'success'
    form.locator('button[type="submit"]').click()
    expect(form.locator('[data-workflow-message]')).to_contain_text('已保存核验记录')


def test_request_timeout_is_visible_and_does_not_erase_recovery_id(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    page, _state = research_browser
    page.goto('http://research.test/research')
    result = page.evaluate("""async () => {
      sessionStorage.setItem('pending-run', '777');
      try { await RunPoller.request('/api/v1/runs/777', {}, 30); }
      catch (error) { return error.message; }
    }""")
    assert '请求超时' in result
    assert page.evaluate("RunPoller.restore('pending-run')") == 777


@pytest.mark.parametrize("kind", [
    "financial_facts", "disclosures", "calendar_revisions", "expectations", "calendar",
])
def test_research_records_are_lazy_paged_and_keep_fixed_as_of(
    research_browser: tuple[Any, dict[str, Any]], kind: str,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto("http://research.test/research")
    assert state["records_reads"] == []
    details = page.locator(f'[data-research-records="{kind}"]')
    as_of = details.get_attribute("data-records-as-of")
    details.locator("summary").click()
    expect(details.locator("[data-records-count]")).to_have_text("已读取 1 / 2 条")
    assert state["records_reads"] == [{"kind": kind, "limit": "20", "as_of": as_of}]
    assert details.locator("img, script").count() == 0
    assert details.locator("[data-records-list] a").count() == 0
    details.locator("[data-records-more]").click()
    expect(details.locator("[data-records-count]")).to_have_text("已读取 2 / 2 条")
    assert state["records_reads"][1] == {
        "kind": kind, "limit": "20", "as_of": as_of, "before_id": "2",
    }
    expect(details.locator("[data-records-more]")).to_be_hidden()
    assert details.locator("[data-records-list] article").count() == 2
    assert details.locator("[data-records-list] a").get_attribute("href") == (
        "https://example.test/report"
    )
    details.locator("summary").click()
    details.locator("summary").click()
    assert len(state["records_reads"]) == 2


@pytest.mark.parametrize("failure", ["network", "server"])
def test_research_records_failure_preserves_page_and_retry_cursor(
    research_browser: tuple[Any, dict[str, Any]], failure: str,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto("http://research.test/research")
    draft = page.locator('[name="risk_budget_pct"]')
    draft.fill("0.031")
    details = page.locator('[data-research-records="disclosures"]')
    details.locator("summary").click()
    expect(details.locator("[data-records-count]")).to_have_text("已读取 1 / 2 条")
    initial_text = details.locator("[data-records-list]").inner_text()
    state["records_mode"] = failure
    details.locator("[data-records-more]").click()
    expect(details.locator("[data-records-status]")).to_contain_text("已读取的记录保留")
    expect(details.locator("[data-records-more]")).to_have_text("重试读取")
    assert details.locator("[data-records-list]").inner_text() == initial_text
    expect(draft).to_have_value("0.031")
    state["records_mode"] = "success"
    details.locator("[data-records-more]").click()
    expect(details.locator("[data-records-count]")).to_have_text("已读取 2 / 2 条")
    assert state["records_reads"][1] == state["records_reads"][2]
    expect(draft).to_have_value("0.031")


def test_research_records_pending_load_blocks_duplicate_and_keeps_calendar_draft(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto("http://research.test/research")
    form = page.locator('#expectations .research-form')
    page.locator('#expectations details:has(.research-form) summary').click()
    form.evaluate("""form => {
      const select = form.elements.namedItem('event_key');
      select.add(new Option('Draft event', 'draft-event')); select.value = 'draft-event';
    }""")
    form.locator('[name="metric"]').fill("User draft")
    state["records_mode"] = "pending"
    details = page.locator('[data-research-records="calendar"]')
    details.locator("summary").click()
    expect(details.locator("[data-records-status]")).to_have_text("正在读取资料…")
    details.evaluate("""details => {
      details.querySelector('[data-records-more]').click();
      details.dispatchEvent(new Event('toggle'));
    }""")
    assert len(state["records_reads"]) == 1
    route, result = state["records_pending"].pop()
    route.fulfill(json=result)
    expect(details.locator("[data-records-count]")).to_have_text("已读取 1 / 2 条")
    expect(form.locator('[name="event_key"]')).to_have_value("draft-event")
    expect(form.locator('[name="metric"]')).to_have_value("User draft")
    assert form.locator('[name="event_key"] option[value="record-2"]').count() == 1
    assert page.locator('#company-calendar-keys option[value="record-2"]').count() == 1


def test_calibration_shows_friendly_freshness_and_evaluation_versions(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    page.set_content('''<button id="load-calibration"></button><p id="calibration-status"></p>
      <div id="calibration-content"></div>
      <script type="application/json" id="calibration-data">{"groups":[
        {"freshness_rule_version":"exchange-close-sessions-v1",
         "evaluation_version":"dated-history-v2"},
        {"freshness_rule_version":"weekday-sessions-v1"}
      ]}</script>''')
    script = Path(__file__).parents[1] / "src/trade_news_analysis/static/research.js"
    page.evaluate("""window.RunPoller = {request: async () =>
      JSON.parse(document.getElementById("calibration-data").textContent)}""")
    page.add_script_tag(content=script.read_text())
    page.locator("#load-calibration").click()
    expect(page.locator("#calibration-content")).to_contain_text("新鲜度规则：交易所收盘时效 v1")
    expect(page.locator("#calibration-content")).to_contain_text("新鲜度规则：历史工作日时效 v1")
    expect(page.locator("#calibration-content")).to_contain_text("评估口径：实际历史窗口 v2")


def test_calibration_displays_counterfactual_scope_and_auditable_samples(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    page.set_content('''<button id="load-calibration"></button><p id="calibration-status"></p>
      <div id="calibration-content"></div>
      <script type="application/json" id="calibration-data">{
        "action_counterfactual": {
          "recording_version": "risk-capacity-scenarios-v1",
          "evaluation_version": "fixed-window-position-difference-v1",
          "scope_note": "风险数量情景，非成交记录；固定窗口，不模拟盘中止损。",
          "groups": [{
            "scenario_type": "risk_capacity_buy", "currency": "USD",
            "adjustment_sample_count": 1, "unchanged_sample_count": 0,
            "samples": [{
              "recorded_quantity": 100, "proposed_delta_quantity": 50,
              "quantity_basis": "冻结风险上限，不代表明确交易指令",
              "trade_cost_amount": 50, "baseline_pnl_amount": 1000,
              "scenario_pnl_amount": 1450, "incremental_pnl_amount": 450,
              "incremental_portfolio_return_pct": null, "comparison": "improved"
            }]
          }, {
            "scenario_type": "unchanged_position", "unchanged_sample_count": 1,
            "samples": [{"proposed_delta_quantity": 0,
              "incremental_pnl_amount": 0, "comparison": "unchanged"}]
          }]
        }
      }</script>''')
    script = Path(__file__).parents[1] / "src/trade_news_analysis/static/research.js"
    page.evaluate("""window.RunPoller = {request: async () =>
      JSON.parse(document.getElementById("calibration-data").textContent)}""")
    page.add_script_tag(content=script.read_text())
    page.locator("#load-calibration").click()
    panel = page.locator("#calibration-content details").first
    expect(panel.locator("summary")).to_have_text("动作与维持持仓的情景对照")
    panel.locator("summary").click()
    for text in (
        "适用范围：风险数量情景，非成交记录；固定窗口，不模拟盘中止损。",
        "行动记录口径：风险容量情景 v1",
        "评估口径：固定窗口持仓差分 v1",
        "情景类型：风险上限买入情景",
        "独立样本明细",
        "冻结持仓股数：100",
        "情景调整股数（非成交）：50",
        "数量依据：冻结风险上限，不代表明确交易指令",
        "初次调整费用及滑点：50",
        "维持持仓的盈亏：1000",
        "情景持仓的盈亏：1450",
        "相对维持持仓的增量盈亏：450",
        "相对组合净值的增量贡献 %：未知",
        "相对基线：无调整，与基线相同",
    ):
        expect(panel.get_by_text(text, exact=True).first).to_be_visible()
    expect(panel).not_to_contain_text("胜率")
