import json
from typing import Any

import pytest

from . import test_research_browser as fixtures

decision_security = fixtures.decision_security
decisions_client = fixtures.decisions_client
research_browser = fixtures.research_browser


def _batch(status: str = "completed") -> dict[str, Any]:
    return {"id": 77, "status": status, "attempt_limit": 3, "error": None,
            "counts": {"total": 1, "completed": int(status == "completed"),
                       "failed": int(status == "interrupted"), "skipped": 0,
                       "queued": 0, "running": int(status == "running")},
            "items": [{"event_id": 42,
                       "status": "failed" if status == "interrupted" else "completed",
                       "attempts": 1, "retryable": status == "interrupted",
                       "original_state": {"model": "old-model", "error": "旧模型不可用"},
                       "last_error": None, "skip_reason": None}]}


@pytest.mark.parametrize("mode", ["recent_stale", "failed", "recent_pending"])
def test_recovery_preview_and_uncertain_submission_reuse_request_after_reload(
    research_browser: tuple[Any, dict[str, Any]],
    mode: str,
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    requests: list[dict[str, Any]] = []

    def recovery_route(route: Any) -> None:
        if "/preview?" in route.request.url:
            assert f"mode={mode}" in route.request.url
            route.fulfill(json={"limit": 2, "total_eligible": 5, "model_configured": True,
                                "candidates": [{"event_id": 42, "expected_evidence_version": 7,
                                    "title": '<img src=x onerror="window.injected=true">',
                                    "related_securities": [{"market": "US", "symbol": "AAPL"}],
                                    "news_published_at": "2026-10-22T00:00:00Z",
                                    "analysis_attempts": 3}]})
        elif route.request.method == "POST":
            requests.append(json.loads(route.request.post_data))
            if len(requests) == 1:
                route.abort()
            else:
                route.fulfill(status=202, json=_batch())
        else:
            route.fulfill(json={"items": [_batch()] if len(requests) > 1 else []})

    page.route("**/api/v1/analysis-recovery/**", recovery_route)
    page.goto("http://research.test/status")
    assert page.locator("#recovery-mode").input_value() == "recent_stale"
    page.locator("#recovery-mode").select_option(mode)
    page.locator("#recovery-limit").fill("2")
    page.locator("#recovery-preview").click()
    expect(page.locator("#recovery-candidates label")).to_have_count(1)
    assert page.locator("#recovery-candidates img").count() == 0
    assert not page.evaluate("Boolean(window.injected)")
    assert page.locator("#recovery-submit").is_disabled()
    page.locator("#recovery-candidates input").check()
    page.locator("#recovery-submit").click()
    expect(page.locator("#recovery-submit")).to_have_text("确认上次提交结果")
    assert len(requests) == 1
    assert requests[0]["selections"] == [{"event_id": 42, "expected_evidence_version": 7}]
    assert requests[0]["max_events"] == 2
    assert requests[0]["mode"] == mode
    expect(page.locator("#recovery-mode")).to_be_disabled()
    assert page.locator("#recovery-preview").is_disabled()
    assert page.locator("#recovery-candidates").evaluate("node => node.inert")
    page.reload()
    expect(page.locator("#recovery-submit")).to_be_enabled()
    expect(page.locator("#recovery-submit")).to_have_text("确认上次提交结果")
    assert page.locator("#recovery-mode").input_value() == mode
    expect(page.locator("#recovery-mode")).to_be_disabled()
    page.locator("#recovery-submit").click()
    expect(page.locator('[data-batch-id="77"]')).to_contain_text("完成 1")
    assert len(requests) == 2 and requests[0] == requests[1]
    assert page.evaluate("localStorage.getItem('analysis-recovery-pending-request')") is None


def test_recovery_mode_change_discards_preview_selection(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    def route_recovery(route: Any) -> None:
        if "/preview?" in route.request.url:
            route.fulfill(json={"limit": 20, "total_eligible": 1, "model_configured": True,
                "candidates": [{"event_id": 42, "expected_evidence_version": 7,
                    "title": "近期事件", "related_securities": [], "analysis_attempts": 1,
                    "news_published_at": "2026-10-22T00:00:00Z"}]})
        else:
            route.fulfill(json={"items": []})
    page.route("**/api/v1/analysis-recovery/**", route_recovery)
    page.goto("http://research.test/status")
    page.locator("#recovery-preview").click()
    page.locator("#recovery-candidates input").check()
    expect(page.locator("#recovery-submit")).to_be_enabled()
    page.locator("#recovery-mode").select_option("failed")
    expect(page.locator("#recovery-candidates input")).to_have_count(0)
    expect(page.locator("#recovery-submit")).to_be_disabled()
    expect(page.locator("#recovery-message")).to_contain_text("请重新预览")


def test_one_click_submits_recent_pending_without_a_preview(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _ = research_browser
    requests = []

    def recovery_route(route: Any) -> None:
        assert "/preview" not in route.request.url
        if route.request.method == "POST":
            requests.append(route.request.post_data_json)
            route.fulfill(status=202, json=_batch())
        else:
            route.fulfill(json={"items": []})

    page.route("**/api/v1/analysis-recovery/**", recovery_route)
    page.goto("http://research.test/status")
    page.locator("#recovery-limit").fill("3")
    page.get_by_role("button", name="一键恢复近期待分析事件").click()
    expect(page.locator("#recovery-message")).to_contain_text("批次 #77")
    assert len(requests) == 1 and requests[0]["idempotency_key"]
    assert requests[0]["mode"] == "recent_pending" and requests[0]["max_events"] == 3
    assert "selections" not in requests[0]


def test_recovery_resumes_interrupted_batch_and_keeps_details_open(
    research_browser: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    state = {"resumed": False, "posts": 0}

    def recovery_route(route: Any) -> None:
        if route.request.method == "POST":
            assert route.request.url.endswith("/batches/77/resume")
            state["resumed"] = True
            state["posts"] += 1
            route.fulfill(status=202, json=_batch())
        else:
            route.fulfill(json={"items": [_batch(
                "completed" if state["resumed"] else "interrupted",
            )]})

    page.route("**/api/v1/analysis-recovery/**", recovery_route)
    page.goto("http://research.test/status")
    card = page.locator('[data-batch-id="77"]')
    expect(card).to_contain_text("任务中断")
    card.locator("summary").click()
    card.get_by_role("button", name="继续剩余次数").click()
    expect(card).to_contain_text("完成 1")
    assert state["posts"] == 1
    assert card.locator("details").get_attribute("open") is not None
    expect(card).to_contain_text("旧模型不可用")


@pytest.mark.parametrize("refresh_pending", [False, True])
def test_recovery_distinguishes_exhausted_attempts_and_snapshot_retry(
    research_browser: tuple[Any, dict[str, Any]], refresh_pending: bool,
) -> None:
    from playwright.sync_api import expect

    page, _state = research_browser
    batch = _batch("interrupted")
    batch["refresh_pending"] = refresh_pending
    batch["items"][0].update(attempts=3, retryable=False)
    page.route(
        "**/api/v1/analysis-recovery/**", lambda route: route.fulfill(json={"items": [batch]}),
    )
    page.goto("http://research.test/status")
    card = page.locator('[data-batch-id="77"]')
    if refresh_pending:
        expect(card.get_by_role("button", name="补刷新快照")).to_be_visible()
        expect(card).to_contain_text("不增加分析次数")
    else:
        expect(card).to_contain_text("尝试次数已用尽")
        assert card.locator("button").count() == 0
