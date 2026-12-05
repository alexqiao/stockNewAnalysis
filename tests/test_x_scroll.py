from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from trade_news_analysis.services.x_posts import _SCROLL_AND_COLLECT_SCRIPT

playwright_api = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

NOW = datetime(2026, 9, 15, 8, tzinfo=UTC)
NOW_MS = int(NOW.timestamp() * 1000)


def post_id(*, age_hours: int = 1, sequence: int = 1) -> str:
    timestamp = int((NOW - timedelta(hours=age_hours)).timestamp() * 1000)
    return str(((timestamp - 1288834974657) << 22) + sequence)


def modern_article(
    identifier: str, *, author: str = "example", text: str = "Public announcement"
) -> str:
    return (
        f'<article><a href="/{author}/status/{identifier}">1h</a>'
        f'<div class="whitespace-pre-wrap text-text">{text}</div></article>'
    )


@pytest.fixture(scope="module")
def local_browser() -> Iterator[Any]:
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        except playwright_api.Error as exc:
            if "executable" in str(exc).lower() or "not found" in str(exc).lower():
                pytest.skip("Local Google Chrome is required for DOM collector tests")
            raise
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def local_page(local_browser: Any) -> Iterator[Any]:
    context = local_browser.new_context()
    context.route("**/*", lambda route: route.abort())
    page = context.new_page()
    try:
        yield page
    finally:
        context.close()


def collect(local_page: Any, html: str, *, max_scrolls: int = 0) -> list[dict[str, Any]]:
    local_page.set_content(f'<base href="https://x.com">{html}')
    local_page.evaluate("now => { Date.now = () => now; }", NOW_MS)
    result: list[dict[str, Any]] = local_page.evaluate(
        _SCROLL_AND_COLLECT_SCRIPT,
        {"handle": "example", "lookbackMs": 24 * 60 * 60 * 1000, "maxScrolls": max_scrolls},
    )
    return result


def test_modern_dom_uses_snowflake_time_and_skips_empty_author_layout(local_page: Any) -> None:
    identifier = post_id(sequence=(1 << 22) - 1)
    html = f"""
    <article>
      <div class="whitespace-pre-wrap"> </div>
      <div class="whitespace-pre-wrap text-gray-700">Pinned</div>
      <a href="/example/status/{identifier}">1h</a>
      <div class="whitespace-pre-wrap text-text">正文<br>第二行</div>
    </article>
    """

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["url"] == f"https://x.com/example/status/{identifier}"
    assert rows[0]["published_at"] == "2026-09-15T07:00:00.000Z"
    assert rows[0]["text"] == "正文\n第二行"
    assert rows[0]["post_type"] == "original"
    assert rows[0]["collection_method"] == "public_profile"


def test_browser_collector_distinguishes_quoted_subscription_lock(local_page: Any) -> None:
    quote = modern_article(post_id(sequence=2), author="locked", text="引用摘要")
    quote = quote.replace("</article>",
        '<a href="/locked/superfollows/subscribe">Subscribe to unlock</a></article>')
    main = modern_article(post_id(), text="作者完整评论").replace("</article>",
        '<a href="/example/superfollows/subscribe">Subscribe</a></article>')
    rows = collect(local_page, main.replace("</article>", f"{quote}</article>"))
    assert rows[0]["content_access"] == "subscription_required"
    assert rows[0]["content_access_scope"] == "quote"
    assert rows[0]["text"] == "作者完整评论"


def test_browser_collector_does_not_infer_lock_from_plain_subscribe_link(local_page: Any) -> None:
    main = modern_article(post_id()).replace("</article>",
        '<a href="/example/superfollows/subscribe">Subscribe</a></article>')
    post = collect(local_page, main)[0]
    assert post["content_access"] == "unknown" and post["is_truncated"] is False


def test_current_dom_prefers_text_primary_body_over_layout_text(local_page: Any) -> None:
    html = f"""
    <article>
      <a href="/example/status/{post_id()}">1h</a>
      <div class="whitespace-pre-wrap">Unrelated layout text</div>
      <div class="max-w-full text-body font-normal text-primary whitespace-pre-wrap
                  wrap-break-word">当前正文<br>第二行</div>
    </article>
    """

    rows = collect(local_page, html)

    assert rows[0]["text"] == "当前正文\n第二行"
    assert rows[0]["content_missing"] is False


def test_legacy_dom_prefers_explicit_time_and_tweet_text(local_page: Any) -> None:
    html = f"""
    <article data-testid="tweet">
      <a href="/example/status/{post_id(age_hours=40)}">
        <time datetime="2026-09-15T06:00:00Z">2h</time>
      </a>
      <div class="whitespace-pre-wrap">An unrelated layout string</div>
      <div data-testid="tweetText">Legacy announcement</div>
      <button data-testid="like" aria-label="42 Likes">42</button>
    </article>
    """

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["published_at"] == "2026-09-15T06:00:00.000Z"
    assert rows[0]["text"] == "Legacy announcement"
    assert rows[0]["public_metrics"]["likes"] == "42 Likes"
    assert rows[0]["collection_method"] == "browser"


def test_modern_nested_quote_is_attached_without_becoming_an_independent_post(
    local_page: Any,
) -> None:
    original_id = post_id()
    quote_id = post_id(age_hours=2)
    html = f"""
    <article>
      <a href="/example/status/{original_id}">1h</a>
      <div class="whitespace-pre-wrap text-text">My interpretation</div>
      <div role="link">
        <article>
          <a href="/source/status/{quote_id}">2h</a>
          <div class="whitespace-pre-wrap text-text line-clamp-5">Original source</div>
        </article>
      </div>
    </article>
    """

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["post_type"] == "quote"
    assert rows[0]["text"] == "My interpretation"
    assert rows[0]["quoted_post_id"] == quote_id
    assert rows[0]["quoted_author_handle"] == "source"
    assert rows[0]["quoted_text"] == "Original source"
    assert rows[0]["is_truncated"] is False


def test_legacy_quote_uses_second_text_node(local_page: Any) -> None:
    original_id = post_id()
    quote_id = post_id(age_hours=2)
    html = f"""
    <article data-testid="tweet">
      <a href="/example/status/{original_id}"><time datetime="2026-09-15T07:00:00Z"></time></a>
      <div data-testid="tweetText">My interpretation</div>
      <a href="/source/status/{quote_id}">Source</a>
      <div data-testid="tweetText">The source statement</div>
    </article>
    """

    rows = collect(local_page, html)

    assert rows[0]["post_type"] == "quote"
    assert rows[0]["quoted_post_id"] == quote_id
    assert rows[0]["quoted_text"] == "The source statement"


@pytest.mark.parametrize(
    ("author", "text", "expected_type"),
    [
        ("source", "A source post", "repost"),
        ("EXAMPLE", "A case insensitive author match", "original"),
        ("example", "Replying to @source A reply", "reply"),
        ("example", "正在回复 @source 回复正文", "reply"),
    ],
)
def test_collector_preserves_repost_and_reply_classification(
    local_page: Any, author: str, text: str, expected_type: str
) -> None:
    rows = collect(local_page, modern_article(post_id(), author=author, text=text))

    assert rows[0]["post_type"] == expected_type


def test_collector_requires_exact_public_status_paths(local_page: Any) -> None:
    identifier = post_id()
    html = f"""
    <article>
      <a href="/i/status/{identifier}">Internal link</a>
      <a href="/wrong/status/{identifier}/photo/1">Photo</a>
      <a href="https://example.org/wrong/status/{identifier}">External link</a>
      <a href="/example/status/{identifier}">1h</a>
      <div class="whitespace-pre-wrap">The main body</div>
    </article>
    """

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["url"] == f"https://x.com/example/status/{identifier}"
    assert rows[0]["post_type"] == "original"
    assert rows[0]["quoted_post_id"] is None
    assert rows[0]["external_links"] == [f"https://example.org/wrong/status/{identifier}"]


@pytest.mark.parametrize("source_first", [False, True])
def test_collector_ignores_video_source_link_for_main_post_and_quote(
    local_page: Any, source_first: bool,
) -> None:
    identifier = post_id()
    source = (
        '<div class="group/controls absolute">'
        f'<a href="/source/status/{post_id(age_hours=2)}">Video source</a></div>'
    )
    main = (
        '<div class="whitespace-pre-wrap text-primary">Main post commentary</div>'
        f'<a href="/example/status/{identifier}">8 AM · Sep 15, 2026</a>'
    )
    html = f'<article>{source + main if source_first else main + source}</article>'

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["url"] == f"https://x.com/example/status/{identifier}"
    assert rows[0]["text"] == "Main post commentary"
    assert rows[0]["post_type"] == "original"
    assert rows[0]["quoted_post_id"] is None


def test_collector_ignores_media_carousel_attribution(local_page: Any) -> None:
    identifier = post_id()
    html = f"""<article>
      <div class="whitespace-pre-wrap text-primary">Main post commentary</div>
      <div class="scrollbar-hide overflow-x-auto snap-x">
        <div class="absolute bottom-3">
          <a href="/source/status/{post_id(age_hours=2)}">Video source</a>
        </div>
      </div>
      <a href="/example/status/{identifier}">8 AM · Sep 15, 2026</a>
      <a href="/example/status/{identifier}" aria-current="page">Views</a>
    </article>"""

    rows = collect(local_page, html)

    assert rows[0]["url"] == f"https://x.com/example/status/{identifier}"
    assert rows[0]["text"] == "Main post commentary"
    assert rows[0]["post_type"] == "original"
    assert rows[0]["quoted_post_id"] is None


def test_collector_prefers_canonical_permalink_without_time(local_page: Any) -> None:
    identifier = post_id()
    html = f"""<article>
      <a href="/source/status/{post_id(age_hours=2)}">Linked post</a>
      <div class="whitespace-pre-wrap text-primary">Main post commentary</div>
      <a href="/example/status/{identifier}" aria-current="page">Views</a>
    </article>"""

    rows = collect(local_page, html)

    assert rows[0]["url"] == f"https://x.com/example/status/{identifier}"


@pytest.mark.parametrize(
    "identifier", [post_id(age_hours=25), post_id(age_hours=-1), "0", str(2**63)]
)
def test_collector_ignores_old_future_or_invalid_snowflakes(
    local_page: Any, identifier: str
) -> None:
    assert collect(local_page, modern_article(identifier)) == []


def test_collector_rejects_future_explicit_timestamp(local_page: Any) -> None:
    html = f"""
    <article><a href="/example/status/{post_id()}">
      <time datetime="2026-09-16T07:00:00Z"></time>
    </a><div data-testid="tweetText">Future dated item</div></article>
    """

    assert collect(local_page, html) == []


def test_collector_removes_show_more_control_and_marks_truncated_text(local_page: Any) -> None:
    html = modern_article(post_id(), text='An excerpt <button>Show more</button>')

    rows = collect(local_page, html)

    assert rows[0]["text"] == "An excerpt"
    assert rows[0]["is_truncated"] is True


@pytest.mark.parametrize(
    "truncated_content",
    [
        '<div class="whitespace-pre-wrap text-text mask-[linear-gradient(...)]">Excerpt</div>',
        '<div class="whitespace-pre-wrap text-text">Excerpt<button>Show more</button></div>',
        '<div class="whitespace-pre-wrap text-text">Excerpt</div>'
        '<a href="/source/superfollows/subscribe">Subscribe to unlock</a>',
    ],
)
def test_collector_marks_quote_excerpts_as_truncated(
    local_page: Any, truncated_content: str
) -> None:
    html = f"""
    <article><a href="/example/status/{post_id()}">1h</a>
      <div class="whitespace-pre-wrap text-text">My interpretation</div>
      <article><a href="/source/status/{post_id(age_hours=2)}">2h</a>
        {truncated_content}
      </article>
    </article>
    """

    rows = collect(local_page, html)

    assert rows[0]["is_truncated"] is True
    assert rows[0]["quoted_text"] == "Excerpt"


def test_collector_deduplicates_repeated_posts(local_page: Any) -> None:
    html = modern_article(post_id()) * 2

    assert len(collect(local_page, html)) == 1


@pytest.mark.parametrize(
    "replacement", ["", 'Excerpt<button>Show more</button>',
                    'Excerpt<a href="/example/superfollows/subscribe">Subscribe to unlock</a>'],
)
def test_repeated_sample_keeps_complete_body(local_page: Any, replacement: str) -> None:
    identifier = post_id()
    html = modern_article(identifier, text="Complete original statement") + modern_article(
        identifier, text=replacement,
    )

    rows = collect(local_page, html)

    assert len(rows) == 1
    assert rows[0]["text"] == "Complete original statement"
    assert rows[0]["is_truncated"] is False
    assert rows[0]["content_missing"] is False


@pytest.mark.parametrize("initial", ["", 'Excerpt<button>Show more</button>'])
def test_repeated_sample_upgrades_missing_or_truncated_body(
    local_page: Any, initial: str,
) -> None:
    identifier = post_id()
    html = modern_article(identifier, text=initial) + modern_article(
        identifier, text="Complete recovered statement",
    )

    rows = collect(local_page, html)

    assert rows[0]["text"] == "Complete recovered statement"
    assert rows[0]["is_truncated"] is False
    assert rows[0]["content_missing"] is False


@pytest.mark.parametrize(
    "replacement", ["", 'Excerpt<button>Show more</button>',
                    'Excerpt<a href="/source/superfollows/subscribe">Subscribe to unlock</a>'],
)
def test_repeated_sample_keeps_complete_quote(local_page: Any, replacement: str) -> None:
    identifier = post_id()
    quote_id = post_id(age_hours=2)

    def article(quoted_text: str) -> str:
        return f"""
        <article><a href="/example/status/{identifier}">1h</a>
          <div class="whitespace-pre-wrap text-primary">Commentary</div>
          <article><a href="/source/status/{quote_id}">2h</a>
            <div class="whitespace-pre-wrap text-primary">{quoted_text}</div>
          </article>
        </article>
        """

    rows = collect(local_page, article("Complete source statement") + article(replacement))

    assert rows[0]["text"] == "Commentary"
    assert rows[0]["quoted_text"] == "Complete source statement"
    assert rows[0]["quoted_post_id"] == quote_id
    assert rows[0]["is_truncated"] is False


def test_repeated_sample_keeps_quote_when_quote_card_disappears(local_page: Any) -> None:
    identifier = post_id()
    quote_id = post_id(age_hours=2)
    html = f"""
    <article><a href="/example/status/{identifier}">1h</a>
      <article><a href="/source/status/{quote_id}">2h</a>
        <div class="whitespace-pre-wrap text-primary">Source statement</div>
      </article>
    </article>
    {modern_article(identifier, text="")}
    """

    rows = collect(local_page, html)

    assert rows[0]["text"] == ""
    assert rows[0]["quoted_text"] == "Source statement"
    assert rows[0]["quoted_post_id"] == quote_id
    assert rows[0]["post_type"] == "quote"
    assert rows[0]["content_missing"] is False


def test_collector_marks_missing_text_and_filters_interface_images(local_page: Any) -> None:
    html = f"""
    <article><a href="/example/status/{post_id()}">1h</a>
      <img src="https://pbs.twimg.com/profile_images/avatar.jpg">
      <img src="https://abs-0.twimg.com/emoji/v2/svg/1f914.svg">
      <img src="https://example.org/icons/verified.png">
      <img src="https://example.org/verified.svg">
      <div data-testid="Tweet-User-Avatar"><img src="https://example.org/avatar.png"></div>
      <img src="https://pbs.twimg.com/media/chart.jpg">
      <video poster="https://pbs.twimg.com/ext_tw_video_thumb/123/preview.jpg"></video>
    </article>
    """

    rows = collect(local_page, html)

    assert rows[0]["content_missing"] is True
    assert rows[0]["media"] == [
        {"type": "image", "url": "https://pbs.twimg.com/media/chart.jpg", "alt": ""},
        {
            "type": "video",
            "url": "https://pbs.twimg.com/ext_tw_video_thumb/123/preview.jpg",
            "alt": "",
        },
    ]


def test_collector_preserves_inline_emoji_as_text_without_counting_media(local_page: Any) -> None:
    html = modern_article(
        post_id(), text='Company update<img src="https://example.org/emoji.png" alt="🤔">',
    )

    rows = collect(local_page, html)

    assert rows[0]["text"] == "Company update🤔"
    assert rows[0]["media"] == []
    assert rows[0]["content_missing"] is False


def test_collector_collects_posts_added_during_scroll(local_page: Any) -> None:
    initial_id = post_id(sequence=1)
    new_id = post_id(sequence=2)
    local_page.evaluate(
        """html => {
          window.scrollBy = () => document.body.insertAdjacentHTML('beforeend', html);
          window.setTimeout = callback => { callback(); return 0; };
        }""",
        modern_article(new_id, text="Loaded after scrolling"),
    )

    rows = collect(local_page, modern_article(initial_id), max_scrolls=2)

    assert {row["url"] for row in rows} == {
        f"https://x.com/example/status/{initial_id}",
        f"https://x.com/example/status/{new_id}",
    }
