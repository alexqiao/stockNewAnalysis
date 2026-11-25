from __future__ import annotations

import base64
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import XAccount, XPost

from . import test_x_accounts as account_fixtures

client = account_fixtures.client
account_page = account_fixtures.account_page


@pytest.fixture
def content_page(
    account_page: tuple[Any, dict[str, str], list[str]], client: TestClient,
    session_factory: SessionFactory, settings: Settings,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    page, _, _ = account_page
    settings.llm_enabled = False
    state: dict[str, Any] = {"writes": [], "pending": [], "errors": [], "external": [],
                             "run_status": "idle"}
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        for name, body, truncated in [
            ("partial", "第一行：$AAPL 的订单观察\n第二行：公开原文片段", True),
            ("complete", "另一条已经完整采集的原文", False),
            ("missing", "", False),
            ("restricted", "带有订阅访问标记的原文", False),
        ]:
            post = XPost(
                account_id=account.id, post_id=f"fixture-{name}",
                url=f"https://x.com/{account.handle}/status/{name}", post_type="original",
                text=body, quoted_text="", published_at=datetime.now(UTC),
                screening_status="pending", screening={},
                raw_data={"is_truncated": truncated},
            )
            if name == "partial":
                post.raw_data = {
                    "is_truncated": True, "content_access": "subscription_required",
                    "content_fetch": {"status": "restricted", "attempts": 1,
                                      "last_attempt_at": "2026-11-08T01:00:00+00:00",
                                      "next_retry_at": "2026-11-09T01:00:00+00:00",
                                      "message": "当前账号无法访问订阅全文"},
                }
                post.media = [
                    {"type": "image", "url": "https://pbs.twimg.com/fixture.jpg",
                     "alt": "原文配图"},
                    {"type": "video", "url": "https://video.twimg.com/fixture.mp4",
                     "poster": "https://pbs.twimg.com/fixture-poster.jpg"},
                    {"type": "image", "url": "https://unknown.example/chart.png"},
                    {"type": "image", "url": "https://pbs.twimg.com.evil.test/chart.png"},
                    {"type": "image", "url": "javascript:window.injected=true"},
                ]
                post.external_links = ["https://example.test/report", "http://example.test/data",
                                       "javascript:window.injected=true"]
            elif name == "restricted":
                post.raw_data = {"content_access": "subscription_required"}
            elif name == "missing":
                post.raw_data = {"content_fetch": {
                    "status": "failed", "message": "上次连接失败",
                    "next_retry_at": "2026-11-09T01:00:00+00:00",
                }}
            session.add(post)
            session.flush()
            state[name] = post.id
        session.commit()

    def api_request(route: Any) -> None:
        request = route.request
        path = urlsplit(request.url).path
        if request.method not in {"GET", "HEAD"}:
            state["writes"].append({"path": path, "body": request.post_data})
            if path.endswith("/refresh-content"):
                state["pending"].append(route)
            elif path.endswith("/decision"):
                route.fulfill(status=503, json={"detail": "测试中的审核请求失败"})
            else:
                route.abort()
        elif path.endswith("/x-ingest/status"):
            route.fulfill(json={"status": state["run_status"]})
        else:
            route.fallback()

    page.route("**/api/v1/**", api_request)
    pixel = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6"
        "AAAAAElFTkSuQmCC",
    )
    page.route("https://pbs.twimg.com/**", lambda route: route.fulfill(
        status=200, content_type="image/png", body=pixel,
    ))
    page.on("pageerror", lambda error: state["errors"].append(str(error)))
    page.on("request", lambda request: state["external"].append(request.url)
            if urlsplit(request.url).hostname != "accounts.test" else None)
    yield page, state
    assert state["errors"] == []


def test_paused_x_feed_keeps_text_and_safe_media_visible_on_mobile(
    content_page: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = content_page
    page.set_viewport_size({"width": 390, "height": 844})
    state["run_status"] = "completed"
    page.goto("http://accounts.test/x")
    expect(page.locator("[data-x-model-note]")).to_contain_text("模型筛选已暂停")
    expect(page.locator("#message")).to_contain_text("本轮 X 任务已结束")
    expect(page.locator("#message")).not_to_contain_text("筛选流程已结束")
    card = page.locator(f'#post-{state["partial"]}')
    expect(card.locator(".x-post-text")).to_have_text(
        "第一行：$AAPL 的订单观察\n第二行：公开原文片段",
    )
    assert card.locator(".x-post-text").evaluate(
        "element => getComputedStyle(element).whiteSpace",
    ) == "pre-wrap"
    expect(card.locator("[data-content-access]")).to_contain_text("不会解除订阅限制")
    expect(card.locator("[data-content-fetch]")).to_contain_text("当前账号无法访问订阅全文")
    expect(card.locator("[data-content-fetch]")).not_to_contain_text("最早可再次自动补抓")
    expect(page.locator(f'#post-{state["missing"]} [data-content-fetch]')).to_contain_text(
        "最早可再次自动补抓",
    )
    expect(card.locator(".x-post-media img")).to_have_count(2)
    expect(card.locator(".x-post-media iframe, .x-post-media video")).to_have_count(0)
    expect(card.locator('a[href="https://unknown.example/chart.png"]')).to_have_count(1)
    expect(card.locator('a[href="https://pbs.twimg.com.evil.test/chart.png"]')).to_have_count(1)
    expect(card.locator(".x-post-links a")).to_have_count(2)
    expect(card.locator('a[href^="javascript:"]')).to_have_count(0)
    expect(card.locator('[data-decision="promote"]')).to_be_disabled()
    expect(page.locator(f'#post-{state["missing"]} [data-decision="promote"]')).to_be_disabled()
    expect(page.locator(f'#post-{state["restricted"]} [data-decision="promote"]')).to_be_disabled()
    expect(page.locator(f'#post-{state["complete"]} [data-decision="promote"]')).to_be_enabled()
    assert all(urlsplit(url).hostname == "pbs.twimg.com" for url in state["external"])
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not page.evaluate("Boolean(window.injected)")
    assert state["writes"] == []


@pytest.mark.parametrize("failure", ["network", "server"])
def test_content_refresh_failure_keeps_text_and_does_not_enable_promotion(
    content_page: tuple[Any, dict[str, Any]], failure: str,
) -> None:
    from playwright.sync_api import expect

    page, state = content_page
    page.goto("http://accounts.test/x")
    card = page.locator(f'#post-{state["partial"]}')
    original = card.locator(".x-post-text").text_content()
    button = card.locator("[data-refresh-content]")
    button.click()
    expect(button).to_be_disabled()
    expect(card.locator('[data-decision="context"]')).to_be_disabled()
    expect(page.locator(f'#post-{state["complete"]} [data-refresh-content]')).to_be_enabled()
    button.evaluate("element => element.click()")
    assert len(state["writes"]) == 1
    request = state["pending"].pop()
    if failure == "network":
        request.abort()
    else:
        request.fulfill(status=500, content_type="text/html", body="Unavailable")
    expect(card.locator("[data-content-message]")).to_contain_text("原有内容已保留")
    if failure == "server":
        expect(card.locator("[data-content-message]")).to_contain_text("HTTP 500")
    expect(card.locator(".x-post-text")).to_have_text(original)
    expect(button).to_be_enabled()
    expect(card.locator('[data-decision="context"]')).to_be_enabled()
    expect(card.locator('[data-decision="promote"]')).to_be_disabled()
    assert state["writes"] == [{
        "path": f'/api/v1/x/posts/{state["partial"]}/refresh-content', "body": None,
    }]


def test_content_refresh_reloads_saved_text_and_keeps_result_notice(
    content_page: tuple[Any, dict[str, Any]], session_factory: SessionFactory,
) -> None:
    from playwright.sync_api import expect

    page, state = content_page
    page.goto("http://accounts.test/x")
    card = page.locator(f'#post-{state["partial"]}')
    card.locator("[data-refresh-content]").click()
    request = state["pending"].pop()
    with session_factory() as session:
        post = session.get(XPost, state["partial"])
        assert post is not None
        post.text = "已补全的第一行\n已补全的第二行"
        post.raw_data = {"is_truncated": False, "content_fetch": {"status": "complete"}}
        session.commit()
    with page.expect_navigation():
        request.fulfill(json={"post_id": state["partial"], "status": "complete",
                              "message": "正文已补全，未调用模型。", "post": {}})
    expect(card.locator(".x-post-text")).to_have_text("已补全的第一行\n已补全的第二行")
    expect(page.locator("#decision-message")).to_contain_text("正文已补全，未调用模型")
    expect(card.locator('[data-decision="promote"]')).to_be_enabled()
    assert len(state["writes"]) == 1
    assert state["writes"][0]["path"].endswith("/refresh-content")


def test_restricted_refresh_remains_visible_and_does_not_claim_success(
    content_page: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = content_page
    page.goto("http://accounts.test/x")
    card = page.locator(f'#post-{state["partial"]}')
    card.locator("[data-refresh-content]").click()
    request = state["pending"].pop()
    with page.expect_navigation():
        request.fulfill(json={"post_id": state["partial"], "status": "restricted",
                              "message": "订阅限制仍在，保留已采集片段。", "post": {}})
    expect(page.locator("#decision-message")).to_contain_text("订阅限制仍在")
    expect(card.locator(".x-post-text")).to_contain_text("公开原文片段")
    expect(card.locator('[data-decision="promote"]')).to_be_disabled()
    expect(card.locator("[data-refresh-content]")).to_be_enabled()
    assert len(state["writes"]) == 1


def test_failed_context_decision_does_not_unlock_incomplete_post_promotion(
    content_page: tuple[Any, dict[str, Any]],
) -> None:
    from playwright.sync_api import expect

    page, state = content_page
    page.goto("http://accounts.test/x")
    card = page.locator(f'#post-{state["partial"]}')
    card.locator('[data-decision="context"]').click()
    expect(page.locator("#decision-message")).to_contain_text("测试中的审核请求失败")
    expect(card.locator('[data-decision="promote"]')).to_be_disabled()
    expect(card.locator('[data-decision="context"]')).to_be_enabled()
    expect(card.locator("[data-refresh-content]")).to_be_enabled()
    assert len(state["writes"]) == 1
    assert '"decision":"context"' in state["writes"][0]["body"]
