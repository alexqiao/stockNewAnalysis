from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from . import test_decisions_api as api_fixtures

decisions_client = api_fixtures.decisions_client


@pytest.fixture
def watchlist_page(decisions_client: TestClient) -> Iterator[tuple[Any, dict[str, Any]]]:
    playwright_api = pytest.importorskip("playwright.sync_api")
    state: dict[str, Any] = {
        "mode": "pending", "pending": [], "saves": 0,
        "accounts_mode": "success", "sync_mode": "success", "ibkr_requests": [],
    }

    def route_request(route: Any) -> None:
        request = route.request
        url = urlsplit(request.url)
        if url.hostname != "watchlist.test":
            route.abort()
            return
        if url.path.startswith("/api/v1/holdings/ibkr/"):
            endpoint = url.path.rsplit("/", 1)[-1]
            state["ibkr_requests"].append(endpoint)
            if state[f"{endpoint}_mode"] == "pending":
                state["pending"].append(route)
            else:
                route.fulfill(json={
                    "accounts": [{"account_key": "test-key", "label": "Test account"}],
                } if endpoint == "accounts" else {})
            return
        if request.method == "PUT" and url.path == "/api/v1/watchlist":
            state["saves"] += 1
            if state["mode"] in {"pending", "committed_pending"}:
                if state["mode"] == "committed_pending":
                    response = decisions_client.put(
                        url.path, content=request.post_data,
                        headers={"Content-Type": "application/json"},
                    )
                    assert response.status_code == 200
                state["pending"].append(route)
                return
            if state["mode"] == "network":
                route.abort()
                return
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
            if "executable" in str(exc).lower() or "not found" in str(exc).lower():
                pytest.skip("Local Chrome is required for watchlist interaction tests")
            raise
        try:
            page = browser.new_page()
            page.route("**/*", route_request)
            page.goto("http://watchlist.test/watchlist")
            yield page, state
        finally:
            browser.close()


def test_pending_save_blocks_edits_and_recovers_after_http_and_network_errors(
    watchlist_page: tuple[Any, dict[str, Any]], decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = watchlist_page
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.locator("#ibkr-connect").click()
    expect(page.locator("#ibkr-sync")).to_be_enabled()
    checkbox = page.locator('[data-field="active"]').first
    checkbox.uncheck()
    page.locator("#save").click()
    expect(page.locator("#message")).to_have_text("正在保存…")
    expect(page.locator("#save")).to_be_disabled()
    expect(page.locator("#add")).to_be_disabled()
    expect(page.locator("#ibkr-connect")).to_be_disabled()
    expect(page.locator("#ibkr-sync")).to_be_disabled()
    expect(page.locator("#watchlist-table")).to_have_attribute("inert", "")
    query = page.locator('[data-field="query"]').first
    original = query.input_value()
    query.click(force=True)
    page.keyboard.insert_text("UNSAVED")
    expect(query).to_have_value(original)
    page.evaluate("document.getElementById('save').onclick()")
    assert state["saves"] == 1

    state["pending"].pop().fulfill(status=500, content_type="text/html", body="Unavailable")
    expect(page.locator("#message")).to_contain_text("HTTP 500")
    for selector in ("#save", "#add", "#ibkr-connect", "#ibkr-sync"):
        expect(page.locator(selector)).to_be_enabled()
    expect(page.locator("#watchlist-table")).not_to_have_attribute("inert", "")
    expect(checkbox).not_to_be_checked()

    state["mode"] = "network"
    page.locator("#save").click()
    expect(page.locator("#message")).to_contain_text("保存失败")
    expect(page.locator("#save")).to_be_enabled()
    expect(page.locator("#ibkr-sync")).to_be_enabled()
    expect(checkbox).not_to_be_checked()
    page.locator("#ibkr-sync").click()
    expect(page.locator("#ibkr-message")).to_contain_text("自选列表有未保存的修改")

    state["mode"] = "success"
    page.locator("#save").click()
    expect(page.locator("#message")).not_to_be_visible()
    expect(checkbox).not_to_be_checked()
    assert decisions_client.get("/api/v1/watchlist").json()[0]["active"] is False
    assert state["saves"] == 3
    assert errors == []


@pytest.mark.parametrize("mode", ["pending", "committed_pending"])
def test_watchlist_timeout_keeps_draft_and_never_resubmits(
    watchlist_page: tuple[Any, dict[str, Any]], decisions_client: TestClient, mode: str,
) -> None:
    from playwright.sync_api import expect

    page, state = watchlist_page
    state["mode"] = mode
    page.locator("#ibkr-connect").click()
    checkbox = page.locator('[data-field="active"]').first
    checkbox.uncheck()
    page.clock.install()
    page.locator("#save").click()
    expect(page.locator("#save")).to_be_disabled()
    page.clock.run_for(20001)
    expect(page.locator("#message")).to_contain_text("请先核对状态再重试")
    expect(checkbox).not_to_be_checked()
    expect(page.locator("#watchlist-table")).not_to_have_attribute("inert", "")
    for selector in ("#save", "#add", "#ibkr-connect", "#ibkr-sync"):
        expect(page.locator(selector)).to_be_enabled()
    assert decisions_client.get("/api/v1/watchlist").json()[0]["active"] is (
        mode != "committed_pending"
    )
    page.clock.run_for(60000)
    assert state["saves"] == 1


@pytest.mark.parametrize("endpoint", ["accounts", "sync"])
def test_ibkr_timeout_restores_controls_and_keeps_connection_inputs(
    watchlist_page: tuple[Any, dict[str, Any]], endpoint: str,
) -> None:
    from playwright.sync_api import expect

    page, state = watchlist_page
    page.locator("#ibkr-client-id").fill("123")
    if endpoint == "sync":
        page.locator("#ibkr-connect").click()
        expect(page.locator("#ibkr-sync")).to_be_enabled()
    state[f"{endpoint}_mode"] = "pending"
    page.clock.install()
    page.locator("#ibkr-connect" if endpoint == "accounts" else "#ibkr-sync").click()
    expect(page.locator("#save")).to_be_disabled()
    page.clock.run_for(20001)
    expect(page.locator("#ibkr-message")).to_contain_text("请先核对状态再重试")
    expect(page.locator("#ibkr-client-id")).to_have_value("123")
    expect(page.locator("#watchlist-table")).not_to_have_attribute("inert", "")
    for selector in ("#save", "#add", "#ibkr-connect"):
        expect(page.locator(selector)).to_be_enabled()
    page.clock.run_for(60000)
    assert state["ibkr_requests"].count(endpoint) == 1


def install_delayed_security_search(page: Any) -> None:
    page.evaluate("""() => {
      const original = window.fetch;
      window.searches = [];
      window.fetch = (url, options = {}) => {
        if (!url.startsWith('/api/v1/securities?')) return original(url, options);
        // Deliberately return cancelled responses to exercise the revision check too.
        return new Promise(resolve => window.searches.push({url, signal: options.signal,
          resolve: matches => resolve({ok: true, json: async () => matches})}));
      };
    }""")


@pytest.mark.parametrize("change", ["query", "market"])
def test_security_search_ignores_older_query_or_market_response(
    watchlist_page: tuple[Any, dict[str, Any]], change: str,
) -> None:
    from playwright.sync_api import expect

    page, _state = watchlist_page
    install_delayed_security_search(page)
    row = page.locator("#watchlist-table tbody tr").first
    query = row.locator('[data-field="query"]')
    query.fill("OLD")
    page.wait_for_function("window.searches.length === 1")
    if change == "query":
        query.fill("NEW")
    else:
        row.locator('[data-field="market"]').select_option("HK")
    page.wait_for_function("window.searches.length === 2")
    assert page.evaluate("window.searches[0].signal.aborted")
    page.evaluate("""() => {window.searches[1].resolve([
      {id: 2, market: 'HK', symbol: 'NEW', name: 'New company'}
    ]);} """)
    expect(row.locator(".search-results")).to_contain_text("New company")
    page.evaluate("""() => {window.searches[0].resolve([
      {id: 1, market: 'US', symbol: 'OLD', name: 'Old company'}
    ]);} """)
    expect(row.locator(".search-results")).to_contain_text("New company")
    expect(row.locator(".search-results")).not_to_contain_text("Old company")
    expect(query).to_have_value("NEW" if change == "query" else "OLD")
    row.locator(".search-option").click()
    expect(query).to_have_value("NEW")
    expect(row.locator('[data-field="market"]')).to_have_value("HK")
    expect(row.locator('[data-field="security_id"]')).to_have_value("2")
    expect(row.locator(".search-results")).to_have_class("search-results hidden")


@pytest.mark.parametrize("action", ["clear", "remove", "select"])
def test_security_search_is_invalidated_by_clear_remove_or_selection(
    watchlist_page: tuple[Any, dict[str, Any]], action: str,
) -> None:
    page, _state = watchlist_page
    install_delayed_security_search(page)
    row = page.locator("#watchlist-table tbody tr").first
    row.evaluate("row => { window.searchRow = row; }")
    query = row.locator('[data-field="query"]')
    query.fill("OLD")
    page.wait_for_function("window.searches.length === 1")
    if action == "clear":
        query.fill("")
    elif action == "remove":
        row.locator(".remove").click()
    else:
        query.fill("NEW")
        page.wait_for_function("window.searches.length === 2")
        page.evaluate("""() => {window.searches[1].resolve([
          {id: 2, market: 'US', symbol: 'NEW', name: 'Selected company'}
        ]);} """)
        row.locator(".search-option").click()
    assert page.evaluate("window.searches[0].signal.aborted")
    page.evaluate("""async () => {
      window.searches[0].resolve([{id: 1, market: 'US', symbol: 'OLD', name: 'Old company'}]);
      await new Promise(resolve => setTimeout(resolve, 0));
    }""")
    assert page.evaluate(
        "window.searchRow.querySelector('.search-results').classList.contains('hidden')"
    )
    assert "Old company" not in page.evaluate(
        "window.searchRow.querySelector('.search-results').textContent"
    )
