from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from email.message import Message
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest
from pydantic import SecretStr

from trade_news_analysis.config import Settings
from trade_news_analysis.services import x_posts
from trade_news_analysis.services.x_posts import (
    BrowserPost,
    PlaywrightXFetcher,
    PublicProfileXFetcher,
    ResilientXFetcher,
    XBrowserError,
)


def sample_post() -> BrowserPost:
    return BrowserPost(
        post_id="123", url="https://x.com/example/status/123", post_type="original",
        text="公司更新", published_at=datetime.now(UTC),
    )


def test_auto_falls_back_and_retries_browser_on_next_run(settings: Settings) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=XBrowserError("browser", "浏览器启动失败"))
    public = Mock(return_value=[sample_post()])
    fetcher.browser.fetch = browser  # type: ignore[method-assign]
    fetcher.public.fetch = public  # type: ignore[method-assign]

    assert fetcher.fetch("example")
    assert fetcher.coverage == "public_page"
    assert fetcher.fetch("second")
    assert browser.call_count == 1
    assert public.call_count == 2
    fetcher.begin_run()
    fetcher.fetch("example")
    assert browser.call_count == 2


@pytest.mark.parametrize("code", ["http", "network", "page", "parse"])
def test_account_failure_does_not_disable_browser_for_other_accounts(
    settings: Settings, code: str,
) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=[XBrowserError(code, "账号页面请求失败"), [sample_post()]])
    fetcher.browser.fetch = browser  # type: ignore[method-assign]
    fetcher.public.fetch = Mock(return_value=[sample_post()])  # type: ignore[method-assign]

    fetcher.fetch("example")
    fetcher.fetch("second")
    assert browser.call_count == 2
    assert fetcher.coverage == "curated"


@pytest.mark.parametrize("failure", [
    XBrowserError("browser", "浏览器启动失败"),
    XBrowserError("auth", "登录已失效，请运行 uv run trade-news x-login"),
    XBrowserError("proxy", "代理配置无效"),
    RuntimeError("请运行 uv sync --extra social"),
])
def test_skipped_browser_retains_failure_until_next_run(
    settings: Settings, failure: RuntimeError,
) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=[failure, [sample_post()]])
    public = Mock(side_effect=[
        [sample_post()],
        XBrowserError("parse", "公开页面无帖子"),
        XBrowserError("parse", "公开页面无帖子"),
    ])
    fetcher.browser.fetch = browser  # type: ignore[method-assign]
    fetcher.public.fetch = public  # type: ignore[method-assign]

    assert fetcher.fetch("first")
    for handle in ("second", "third"):
        with pytest.raises(XBrowserError) as caught:
            fetcher.fetch(handle)
        assert str(failure) in str(caught.value)
        assert "公开页面无帖子" in str(caught.value)
    assert browser.call_count == 1

    fetcher.begin_run()
    assert fetcher.fetch("first")
    assert fetcher.coverage == "curated"
    assert browser.call_count == 2
    assert public.call_count == 3


def test_network_and_public_failure_do_not_prevent_next_account_recovery(
    settings: Settings,
) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=[
        XBrowserError("network", "X 网络请求失败（net::ERR_HTTP_RESPONSE_CODE_FAILURE）"),
        [sample_post()],
    ])
    public = Mock(side_effect=XBrowserError("parse", "公开页面无帖子"))
    fetcher.browser.fetch = browser  # type: ignore[method-assign]
    fetcher.public.fetch = public  # type: ignore[method-assign]

    with pytest.raises(XBrowserError, match="ERR_HTTP_RESPONSE_CODE_FAILURE.*公开页面无帖子"):
        fetcher.fetch("first")
    assert fetcher.fetch("second")
    assert fetcher.coverage == "curated"
    assert browser.call_count == 2
    public.assert_called_once_with("first")


def test_suspended_account_does_not_fall_back_or_disable_other_accounts(
    settings: Settings,
) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=[XBrowserError("account", "账号已停用"), [sample_post()]])
    public = Mock(side_effect=AssertionError("unexpected fallback"))
    fetcher.browser.fetch = browser  # type: ignore[method-assign]
    fetcher.public.fetch = public  # type: ignore[method-assign]

    with pytest.raises(XBrowserError, match="账号已停用"):
        fetcher.fetch("first")
    assert fetcher.fetch("second")
    assert browser.call_count == 2
    public.assert_not_called()


@pytest.mark.parametrize("mode", ["browser", "public"])
def test_explicit_mode_does_not_use_other_transport(settings: Settings, mode: str) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": mode}))
    selected = Mock(side_effect=XBrowserError("network", "请求失败"))
    other = Mock(side_effect=AssertionError("unexpected transport"))
    fetcher.browser.fetch = selected if mode == "browser" else other  # type: ignore[method-assign]
    fetcher.public.fetch = selected if mode == "public" else other  # type: ignore[method-assign]

    with pytest.raises(XBrowserError, match="请求失败"):
        fetcher.fetch("example")
    selected.assert_called_once()
    other.assert_not_called()


def test_both_failures_are_reported(settings: Settings) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    fetcher.browser.fetch = Mock(  # type: ignore[method-assign]
        side_effect=XBrowserError("network", "浏览器网络失败")
    )
    fetcher.public.fetch = Mock(  # type: ignore[method-assign]
        side_effect=XBrowserError("parse", "公开页面无帖子")
    )

    with pytest.raises(XBrowserError, match="浏览器网络失败.*公开页面无帖子"):
        fetcher.fetch("example")


class HtmlResponse(BytesIO):
    def __init__(self, body: bytes, content_type: str = "text/html") -> None:
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


def mock_opener(monkeypatch: pytest.MonkeyPatch, result: object) -> Mock:
    opener = Mock()
    if isinstance(result, Exception):
        opener.open.side_effect = result
    else:
        opener.open.return_value = result
    monkeypatch.setattr(x_posts, "getproxies", lambda: {})
    build = Mock(return_value=opener)
    monkeypatch.setattr(x_posts, "build_opener", build)
    return build


def test_public_fetch_parses_html_and_uses_proxy(
    monkeypatch: pytest.MonkeyPatch, settings: Settings,
) -> None:
    body = b'''<article data-testid="tweet"><a href="/example/status/1855961006029328823">
    <time datetime="2024-11-11T12:00:00Z"></time></a>
    <div data-testid="tweetText">Company update</div></article>'''
    response = HtmlResponse(body)
    build = mock_opener(monkeypatch, response)
    configured = settings.model_copy(update={
        "x_browser_proxy_url": SecretStr("http://name:p%40ss@proxy:7890")
    })

    posts = PublicProfileXFetcher(configured).fetch("example")

    assert posts[0].text == "Company update"
    assert response.closed
    assert build.call_args.args[0].proxies == {"https": "http://name:p%40ss@proxy:7890"}
    request = build.return_value.open.call_args.args[0]
    assert request.full_url == "https://x.com/example"
    assert not request.has_header("Cookie")


def test_public_fetch_post_reads_only_the_requested_original(
    monkeypatch: pytest.MonkeyPatch, settings: Settings,
) -> None:
    identifier = "1855961006029328823"
    body = f'''<article><a href="/example/status/{identifier}">1h</a>
    <div class="whitespace-pre-wrap text-primary">Restored original text</div></article>'''
    build = mock_opener(monkeypatch, HtmlResponse(body.encode()))

    post = PublicProfileXFetcher(settings).fetch_post(f"https://x.com/example/status/{identifier}")

    assert post.post_id == identifier
    assert post.text == "Restored original text"
    assert build.return_value.open.call_args.args[0].full_url == post.url


def test_public_detail_rejects_same_id_under_different_author(
    monkeypatch: pytest.MonkeyPatch, settings: Settings,
) -> None:
    identifier = "1855961006029328823"
    body = f'''<article><a href="/other/status/{identifier}">1h</a>
    <div class="whitespace-pre-wrap text-primary">Other author</div></article>'''
    mock_opener(monkeypatch, HtmlResponse(body.encode()))
    with pytest.raises(XBrowserError, match="正文未能解析"):
        PublicProfileXFetcher(settings).fetch_post(f"https://x.com/example/status/{identifier}")


@pytest.mark.parametrize("mode", ["browser", "public"])
def test_detail_fetch_respects_explicit_transport(settings: Settings, mode: str) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": mode}))
    selected = Mock(return_value=sample_post())
    other = Mock(side_effect=AssertionError("unexpected transport"))
    fetcher.browser.fetch_post = selected if mode == "browser" else other  # type: ignore[method-assign]
    fetcher.public.fetch_post = selected if mode == "public" else other  # type: ignore[method-assign]
    assert fetcher.fetch_post(sample_post().url).text == "公司更新"
    selected.assert_called_once_with(sample_post().url)
    other.assert_not_called()


def test_detail_auto_falls_back_after_browser_setup_failure(settings: Settings) -> None:
    fetcher = ResilientXFetcher(settings.model_copy(update={"x_fetch_mode": "auto"}))
    browser = Mock(side_effect=XBrowserError("auth", "登录失效"))
    public = Mock(return_value=sample_post())
    fetcher.browser.fetch_post = browser  # type: ignore[method-assign]
    fetcher.public.fetch_post = public  # type: ignore[method-assign]
    assert fetcher.fetch_post(sample_post().url).text == "公司更新"
    assert fetcher.fetch_post(sample_post().url).text == "公司更新"
    assert browser.call_count == 1 and public.call_count == 2


@pytest.mark.parametrize("close_case", ["normal", "already_closed", "race"])
def test_login_tolerates_only_confirmed_normal_window_closure(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, close_case: str,
) -> None:
    from playwright.sync_api import Error

    page = Mock()
    context = Mock(pages=[page])
    callbacks: dict[str, Callable[..., None]] = {}
    context.on.side_effect = lambda event, callback: callbacks.update({event: callback})
    fetcher = PlaywrightXFetcher(settings)
    monkeypatch.setattr(fetcher, "_playwright", lambda: lambda: nullcontext(object()))
    monkeypatch.setattr(fetcher, "_context", lambda _playwright, **_kwargs: context)

    def enter(_prompt: str) -> str:
        if close_case == "already_closed":
            callbacks["close"]()
        return ""

    def close() -> None:
        if close_case == "race":
            callbacks["close"]()
            raise Error("Target page, context or browser has been closed")

    monkeypatch.setattr("builtins.input", enter)
    context.close.side_effect = close
    fetcher.login()
    assert context.close.call_count == (0 if close_case == "already_closed" else 1)


@pytest.mark.parametrize("error_case", ["goto", "other_close", "unconfirmed_closed"])
def test_login_does_not_swallow_unrelated_or_unconfirmed_errors(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, error_case: str,
) -> None:
    from playwright.sync_api import Error

    page = Mock()
    context = Mock(pages=[page])
    callbacks: dict[str, Callable[..., None]] = {}
    context.on.side_effect = lambda event, callback: callbacks.update({event: callback})
    fetcher = PlaywrightXFetcher(settings)
    monkeypatch.setattr(fetcher, "_playwright", lambda: lambda: nullcontext(object()))
    monkeypatch.setattr(fetcher, "_context", lambda _playwright, **_kwargs: context)
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    if error_case == "goto":
        page.goto.side_effect = Error("navigation failed")
    else:
        def close() -> None:
            if error_case == "other_close":
                callbacks["close"]()
                raise Error("storage failed")
            raise Error("Target page, context or browser has been closed")
        context.close.side_effect = close
    with pytest.raises(Error):
        fetcher.login()


@pytest.mark.parametrize("url", [
    "https://example.org/example/status/123", "http://x.com/example/status/123",
    "https://x.com/example", "https://x.com/example/status/123/photo/1",
])
def test_public_fetch_post_rejects_invalid_links_without_a_request(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, url: str,
) -> None:
    build = mock_opener(monkeypatch, HtmlResponse(b""))
    with pytest.raises(XBrowserError, match="链接格式无效"):
        PublicProfileXFetcher(settings).fetch_post(url)
    build.assert_not_called()


@pytest.mark.parametrize("body,content_type", [
    (b"<html>Log in</html>", "text/html"),
    (b"{}", "application/json"),
    (b"x" * 5_000_001, "text/html"),
])
def test_invalid_public_pages_never_succeed(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, body: bytes, content_type: str,
) -> None:
    response = HtmlResponse(body, content_type)
    mock_opener(monkeypatch, response)
    with pytest.raises(XBrowserError) as caught:
        PublicProfileXFetcher(settings).fetch("example")
    assert caught.value.code == "parse"
    assert response.closed


def test_public_suspended_account_reports_account_error(
    monkeypatch: pytest.MonkeyPatch, settings: Settings,
) -> None:
    response = HtmlResponse(b"<main><h2>Account suspended</h2></main>")
    mock_opener(monkeypatch, response)

    with pytest.raises(XBrowserError, match="账号已停用") as caught:
        PublicProfileXFetcher(settings).fetch("example")

    assert caught.value.code == "account"
    assert response.closed


@pytest.mark.parametrize("failure", [
    HTTPError("https://x.com/example", 403, "private-detail", {}, None),  # type: ignore[arg-type]
    URLError("proxy-secret"),
    TimeoutError("private-detail"),
])
def test_public_network_errors_hide_connection_details(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, failure: Exception,
) -> None:
    mock_opener(monkeypatch, failure)
    with pytest.raises(XBrowserError) as caught:
        PublicProfileXFetcher(settings).fetch("example")
    assert "private-detail" not in str(caught.value)
    assert "proxy-secret" not in str(caught.value)


@pytest.mark.parametrize("handle", ["../home", "example?key=value", "", "a" * 16])
def test_invalid_handle_is_rejected_before_request(settings: Settings, handle: str) -> None:
    with pytest.raises(XBrowserError, match="账号格式无效"):
        PublicProfileXFetcher(settings).fetch(handle)


def test_public_redirect_does_not_follow_external_host() -> None:
    handler = x_posts._XRedirectHandler()
    with pytest.raises(XBrowserError, match="非预期跳转"):
        handler.redirect_request(None, None, 302, "", {}, "https://example.org/")
