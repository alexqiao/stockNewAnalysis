from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from . import test_api_busy as busy_fixtures
from . import test_decisions_api as api_fixtures

decisions_client = api_fixtures.decisions_client
pending_post = busy_fixtures.pending_post
recent_pending_post = busy_fixtures.recent_pending_post


@pytest.fixture
def recovery_page(decisions_client: TestClient) -> Iterator[tuple[Any, dict[str, Any]]]:
    playwright_api = pytest.importorskip("playwright.sync_api")
    state: dict[str, Any] = {
        "decision_mode": "pending", "decisions": 0, "pending": [],
        "analysis_mode": None, "analyses": 0,
    }

    def route_request(route: Any) -> None:
        request = route.request
        url = urlsplit(request.url)
        if url.hostname != "recovery.test":
            route.abort()
            return
        if url.path.endswith("/analyses") and request.method == "POST" \
                and state["analysis_mode"] is not None:
            state["analyses"] += 1
            if state["analysis_mode"] == "committed_pending":
                response = decisions_client.post(url.path)
                assert response.status_code == 202
            state["pending"].append(route)
            return
        if url.path.endswith("/decision") and request.method == "POST":
            state["decisions"] += 1
            if state["decision_mode"] == "committed_pending":
                response = decisions_client.post(
                    url.path, content=request.post_data,
                    headers={"Content-Type": "application/json"},
                )
                assert response.status_code == 200
            state["pending"].append(route)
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
                pytest.skip("Local Chrome is required for interaction recovery tests")
            raise
        try:
            page = browser.new_page()
            page.route("**/*", route_request)
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            yield page, state
            assert errors == []
        finally:
            browser.close()


@pytest.mark.parametrize("mode", ["pending", "committed_pending"])
def test_x_decision_timeout_restores_buttons_without_resubmitting(
    recovery_page: tuple[Any, dict[str, Any]], pending_post: tuple[int, int],
    decisions_client: TestClient, mode: str,
) -> None:
    from playwright.sync_api import expect

    page, state = recovery_page
    state["decision_mode"] = mode
    post_id, _event_id = pending_post
    page.goto("http://recovery.test/x")
    card = page.locator(f"#post-{post_id}")
    original_text = card.inner_text()
    page.clock.install()
    card.locator('[data-decision="ignore"]').click()
    expect(card.locator('[data-decision="ignore"]')).to_be_disabled()
    page.clock.run_for(20001)
    expect(page.locator("#decision-message")).to_contain_text("请先核对状态再重试")
    for decision in ("ignore", "context", "promote"):
        expect(card.locator(f'[data-decision="{decision}"]')).to_be_enabled()
    assert card.inner_text() == original_text
    status = decisions_client.get(
        "/api/v1/x/posts", params={"post_id": post_id},
    ).json()[0]["screening_status"]
    assert status == ("ignore" if mode == "committed_pending" else "review")
    page.clock.run_for(60000)
    assert state["decisions"] == 1


def test_home_pageshow_restores_only_one_poller_and_ignores_stopped_responses(
    recovery_page: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _state = recovery_page
    page.goto("http://recovery.test/")
    page.evaluate("""() => {
      const original = window.fetch;
      window.runCalls = []; window.runCreates = 0;
      window.fetch = (url, options = {}) => {
        if (url === '/api/v1/runs/ingest') {
          window.runCreates += 1;
          return Promise.resolve({ok: true, json: async () => ({id: 777})});
        }
        if (url === '/api/v1/runs/777') {
          return new Promise(resolve => window.runCalls.push({signal: options.signal,
            resolve: data => resolve({ok: true, json: async () => data})}));
        }
        return original(url, options);
      };
    }""")
    page.locator("#ingest-button").click()
    page.wait_for_function("window.runCalls.length === 1")
    page.evaluate("""() => {
      window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}));
      window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}));
      window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}));
    }""")
    page.wait_for_function("window.runCalls.length === 3")
    assert page.evaluate("window.runCalls.filter(call => !call.signal.aborted).length") == 1
    page.evaluate("""async () => {
      window.runCalls.slice(0, 2).forEach(call => call.resolve({
        id: 777, status: 'completed', is_terminal: true, articles_new: 99
      }));
      await new Promise(resolve => setTimeout(resolve, 0));
    }""")
    expect(page.locator("#ingest-button")).to_be_disabled()
    assert page.evaluate("sessionStorage.getItem('pipeline-run')") == "777"
    page.evaluate("""() => {window.runCalls[2].resolve({
      id: 777, status: 'completed', is_terminal: true, articles_new: 2, errors: []
    });} """)
    expect(page.locator("#ingest-button")).to_be_enabled()
    expect(page.locator("#run-message")).to_contain_text("新增 2 条新闻")
    assert page.evaluate("sessionStorage.getItem('pipeline-run')") is None
    assert page.evaluate("window.runCreates") == 1


@pytest.mark.parametrize("mode", ["pending", "committed_pending"])
def test_event_reanalysis_timeout_does_not_claim_failure_or_resubmit(
    recovery_page: tuple[Any, dict[str, Any]], recent_pending_post: tuple[int, int],
    decisions_client: TestClient, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from playwright.sync_api import expect

    page, state = recovery_page
    state["analysis_mode"] = mode
    _post_id, event_id = recent_pending_post
    submitted: list[int] = []
    monkeypatch.setattr(decisions_client.app.state.coordinator, "submit_analysis", submitted.append)
    page.goto(f"http://recovery.test/events/{event_id}")
    page.clock.install()
    page.locator("#reanalyze").click()
    expect(page.locator("#reanalyze")).to_be_disabled()
    page.clock.run_for(20001)
    expect(page.locator("#reanalyze")).to_be_enabled()
    expect(page.locator("#reanalyze-message")).to_contain_text("提交结果未确认")
    expect(page.locator("#reanalyze-message")).to_contain_text("请先核对状态再重试")
    expect(page.locator("#reanalyze-message")).not_to_contain_text("未启动")
    page.clock.run_for(60000)
    assert state["analyses"] == 1
    assert submitted == ([event_id] if mode == "committed_pending" else [])


def install_delayed_theme_body(page: Any) -> None:
    page.evaluate("""() => {
      const original = window.fetch;
      window.themeCalls = [];
      window.fetch = (url, options = {}) => {
        if (!url.startsWith('/api/v1/themes?')) return original(url, options);
        let resolveBody;
        const body = new Promise(resolve => {resolveBody = resolve;});
        window.themeCalls.push({signal: options.signal, resolveBody});
        return Promise.resolve({ok: true, json: () => body});
      };
    }""")


@pytest.mark.parametrize("aba", [False, True])
def test_theme_search_checks_revision_after_delayed_body(
    recovery_page: tuple[Any, dict[str, Any]], aba: bool,
) -> None:
    from playwright.sync_api import expect

    page, _state = recovery_page
    page.goto("http://recovery.test/")
    install_delayed_theme_body(page)
    query = page.locator("#theme-search")
    query.fill("A")
    page.wait_for_function("window.themeCalls.length === 1")
    query.fill("B")
    page.wait_for_function("window.themeCalls.length === 2")
    if aba:
        query.fill("A")
        page.wait_for_function("window.themeCalls.length === 3")
    current = 2 if aba else 1
    page.evaluate("index => {window.themeCalls[index].resolveBody([{name: 'Latest result'}]);}",
                  current)
    expect(page.locator("#theme-options option")).to_have_attribute("value", "Latest result")
    page.evaluate("""async current => {
      window.themeCalls.slice(0, current).forEach(call => call.resolveBody([{name:'Old result'}]));
      await new Promise(resolve => setTimeout(resolve, 0));
    }""", current)
    expect(page.locator("#theme-options option")).to_have_attribute("value", "Latest result")
    expect(query).to_have_value("A" if aba else "B")
    assert page.evaluate("window.themeCalls.slice(0, -1).every(call => call.signal.aborted)")
