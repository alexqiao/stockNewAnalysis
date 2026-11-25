from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from trade_news_analysis.config import DEFAULT_X_ACCOUNTS, Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.models import (
    Article,
    Event,
    EventArticle,
    SourceHealth,
    XAccount,
    XPost,
)
from trade_news_analysis.services import x_posts
from trade_news_analysis.services.coordinator import PipelineCoordinator
from trade_news_analysis.services.ingestion import IngestionService
from trade_news_analysis.services.scoring import evidence_quality
from trade_news_analysis.services.x_posts import (
    BrowserPost,
    PlaywrightXFetcher,
    XIngestionService,
    XPostScreener,
    independent_evidence_count,
)

SCREENING = {
    "classification": "fact",
    "claim_summary": "某公司已签署新的供应协议",
    "themes": ["供应链"],
    "entities": ["Example Corp"],
    "stance": "bullish",
    "horizon": "1m",
    "market_relevance": 4,
    "specificity": 4,
    "incrementality": 4,
    "factual_claims": ["帖子称协议已经签署"],
    "verification_needs": ["核对公司公告"],
    "rationale": "具体但仍需核验",
}


@pytest.mark.parametrize("decision", ["ignore", "context", "promote"])
@pytest.mark.parametrize("model_fails", [False, True])
def test_manual_decision_during_screening_wins_atomically(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
    decision: str, model_fails: bool,
) -> None:
    from trade_news_analysis.schemas import XPostScreeningPayload

    service = x_service(session_factory, settings, FakeFetcher([browser_post("99001")]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        account.account_type = "company"
        session.commit()
    service.execute(screen_posts=False)
    saved: dict[str, object] = {}

    def screen(post: XPost, _account: XAccount) -> XPostScreeningPayload:
        # This second connection must be able to write while the model is waiting.
        with session_factory() as session:
            service.apply_decision(session, post.id, decision)
            session.commit()
            current = session.get(XPost, post.id)
            assert current is not None
            saved.update({
                "status": current.screening_status,
                "article": current.promoted_article_id,
                "event": current.related_event_id,
            })
        if model_fails:
            raise TimeoutError("model unavailable")
        return XPostScreeningPayload.model_validate(SCREENING)

    monkeypatch.setattr(service.screener, "screen", screen)
    assert service.screen_pending() == set()
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "99001"))
        assert post is not None
        assert post.screening_status == saved["status"] == (
            "promoted" if decision == "promote" else decision
        )
        assert post.promoted_article_id == saved["article"]
        assert post.related_event_id == saved["event"]
        assert "error" not in post.screening
        assert session.scalar(select(func.count()).select_from(Article)) == (
            1 if decision == "promote" else 0
        )


def test_changed_post_discards_outdated_screening_result(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_news_analysis.schemas import XPostScreeningPayload

    service = x_service(session_factory, settings, FakeFetcher([browser_post("99002")]))
    service.execute(screen_posts=False)

    def screen(post: XPost, _account: XAccount) -> XPostScreeningPayload:
        with session_factory() as session:
            account = session.get(XAccount, post.account_id)
            assert account is not None
            changed = browser_post("99002")
            changed.text = "Corrected source text"
            service._upsert_post(session, account, changed)
            session.commit()
        return XPostScreeningPayload.model_validate(SCREENING)

    monkeypatch.setattr(service.screener, "screen", screen)
    assert service.screen_pending() == set()
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "99002"))
        assert post is not None
        assert post.text == "Corrected source text"
        assert post.screening_status == "pending"
        assert post.screening == {}


class FakeFetcher:
    def __init__(self, posts: list[BrowserPost]):
        self.posts = posts
        self.calls: list[str] = []

    def fetch(self, handle: str) -> list[BrowserPost]:
        self.calls.append(handle)
        return self.posts if handle == DEFAULT_X_ACCOUNTS[0] else []


class DetailFetcher(FakeFetcher):
    def __init__(self, posts: list[BrowserPost], detail: BrowserPost | Exception):
        super().__init__(posts)
        self.detail = detail
        self.detail_calls: list[str] = []

    def fetch_post(self, url: str) -> BrowserPost:
        self.detail_calls.append(url)
        if isinstance(self.detail, Exception):
            raise self.detail
        return replace(self.detail, post_id=url.rsplit("/", 1)[-1], url=url)


def browser_post(
    post_id: str,
    *,
    post_type: str = "original",
    age_hours: int = 1,
) -> BrowserPost:
    return BrowserPost(
        post_id=post_id,
        url=f"https://x.com/{DEFAULT_X_ACCOUNTS[0]}/status/{post_id}",
        post_type=post_type,
        text="Example Corp signed a new supply agreement.",
        published_at=datetime.now(UTC) - timedelta(hours=age_hours),
        quoted_post_id="999" if post_type == "quote" else None,
        quoted_author_handle="example" if post_type == "quote" else None,
        quoted_text="Primary announcement" if post_type == "quote" else "",
        external_links=["https://example.com/announcement"],
        media=[{"type": "image", "url": "https://example.com/chart.png"}],
    )


def x_service(
    session_factory: SessionFactory,
    settings: Settings,
    fetcher: FakeFetcher,
) -> XIngestionService:
    ingestion = IngestionService(
        session_factory,
        settings,
        source_factory=lambda _securities, _settings: [],
        master_factory=lambda _settings: None,
    )
    screener = XPostScreener(
        settings,
        completion=lambda _system, _prompt: json.dumps(SCREENING, ensure_ascii=False),
    )
    return XIngestionService(
        session_factory,
        settings,
        ingestion,
        fetcher=fetcher,
        screener=screener,
    )


def test_browser_context_uses_installed_google_chrome(
    tmp_path: Path, settings: Settings
) -> None:
    class FakeChromium:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        def launch_persistent_context(self, **kwargs: object) -> object:
            self.kwargs = kwargs
            return object()

    chromium = FakeChromium()
    playwright = SimpleNamespace(chromium=chromium)
    configured = settings.model_copy(
        update={"x_browser_profile_path": tmp_path / "x-profile"}
    )

    result = PlaywrightXFetcher(configured)._context(playwright, headless=False)

    assert result is not None
    assert chromium.kwargs["channel"] == "chrome"
    assert chromium.kwargs["headless"] is False
    assert chromium.kwargs["user_data_dir"] == str(tmp_path / "x-profile")


def test_database_seeds_curated_x_accounts(session_factory: SessionFactory) -> None:
    with session_factory() as session:
        accounts = session.scalars(
            select(XAccount).order_by(XAccount.priority, XAccount.id)
        ).all()
        assert [item.handle for item in accounts] == list(DEFAULT_X_ACCOUNTS)
        assert {item.account_type for item in accounts} == {"commentator"}


def test_truncated_public_fact_stays_in_review_with_coverage(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    item = browser_post("888")
    item.raw_data = {"is_truncated": True}
    fetcher = FakeFetcher([item])
    fetcher.coverage = "public_page"  # type: ignore[attr-defined]
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        account.account_type = "company"
        session.commit()

    assert x_service(session_factory, settings, fetcher).execute() == set()

    with session_factory() as session:
        saved = session.scalar(select(XPost).where(XPost.post_id == "888"))
        assert saved is not None
        assert saved.screening_status == "review"
        assert saved.promoted_article_id is None
        assert "打开原帖核对完整正文" in saved.screening["verification_needs"]
        health = session.scalar(select(SourceHealth).where(
            SourceHealth.source == f"X:@{DEFAULT_X_ACCOUNTS[0]}"
        ))
        assert health is not None and health.coverage == "public_page"
        assert health.last_success_at is not None


def test_public_summary_never_overwrites_full_post_and_full_text_can_be_rescreened(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    item = browser_post("777")
    service = x_service(session_factory, settings, FakeFetcher([item]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        post, _ = service._upsert_post(session, account, item)
        full_text = post.text
        post.screening_status = "context"
        post.screening = {"classification": "opinion"}
        item.text = "Only a summary…"
        item.raw_data = {"is_truncated": True}
        post, created = service._upsert_post(session, account, item)
        assert not created
        assert post.text == full_text
        assert post.screening == {"classification": "opinion"}

        short = browser_post("778")
        short.raw_data = {"is_truncated": True}
        post, _ = service._upsert_post(session, account, short)
        post.screening_status = "review"
        post.screening = {"classification": "fact"}
        short.raw_data = {"is_truncated": False}
        short.text = "Now includes the full announcement."
        post, _ = service._upsert_post(session, account, short)
        assert post.text == short.text
        assert post.screening == {}


def test_empty_sample_does_not_erase_captured_post_or_quoted_text(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    item = browser_post("779", post_type="quote")
    service = x_service(session_factory, settings, FakeFetcher([item]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        post, _ = service._upsert_post(session, account, item)
        post.screening_status = "context"
        post.screening = {"classification": "opinion"}
        for text, quote in (("", ""), (item.text, "")):
            empty = browser_post("779", post_type="quote")
            empty.text, empty.quoted_text = text, quote
            service._upsert_post(session, account, empty)
            assert post.text == item.text
            assert post.quoted_text == item.quoted_text
            assert post.screening == {"classification": "opinion"}


@pytest.mark.parametrize("missing_part", ["main", "quote"])
def test_partial_samples_merge_recovered_main_and_quote(
    session_factory: SessionFactory, settings: Settings, missing_part: str,
) -> None:
    original = browser_post("7791", post_type="quote")
    service = x_service(session_factory, settings, FakeFetcher([original]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        first = replace(original, text="" if missing_part == "main" else original.text,
                        quoted_text="" if missing_part == "quote" else original.quoted_text)
        post, _ = service._upsert_post(session, account, first)
        post.screening_status = "ignored"
        post.screening = {"classification": "irrelevant"}
        second = replace(original, text=original.text if missing_part == "main" else "",
                         quoted_text=original.quoted_text if missing_part == "quote" else "")
        service._upsert_post(session, account, second)
        assert post.text == original.text
        assert post.quoted_text == original.quoted_text
        assert post.screening_status == "pending"
        assert post.screening == {}


@pytest.mark.parametrize("old_status", ["ignored", "ignore", "context"])
def test_recovered_text_rescreens_automatic_ignore_and_preserves_manual_decisions(
    session_factory: SessionFactory, settings: Settings, old_status: str,
) -> None:
    item = browser_post("780")
    service = x_service(session_factory, settings, FakeFetcher([item]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        empty = browser_post("780")
        empty.text = ""
        post, _ = service._upsert_post(session, account, empty)
        post.screening_status = old_status
        post.screening = {"classification": "irrelevant", "claim_summary": "Only media"}
        service._upsert_post(session, account, item)
        assert post.text == item.text
        assert post.raw_data["content_missing"] is False
        assert post.screening_status == ("pending" if old_status == "ignored" else old_status)
        assert post.screening == ({} if old_status == "ignored" else {
            "classification": "irrelevant", "claim_summary": "Only media",
        })
        session.commit()
    service.screen_pending()
    with session_factory() as session:
        saved = session.get(XPost, post.id)
        assert saved is not None
        assert saved.screening.get("classification") == (
            "fact" if old_status == "ignored" else "irrelevant"
        )


def test_missing_text_is_deferred_without_calling_screening_model(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    item = browser_post("781")
    item.text = ""
    service = x_service(session_factory, settings, FakeFetcher([item]))
    calls = []

    def unexpected_completion(_system: str, _prompt: str) -> str:
        calls.append(True)
        raise AssertionError("Missing text must not be classified by the model")

    service.screener = XPostScreener(settings, completion=unexpected_completion)
    service.execute()
    assert calls == []
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == item.post_id))
        assert post is not None
        assert post.screening_status == "review"
        assert post.screening["content_missing"] is True
        assert "classification" not in post.screening
        with pytest.raises(ValueError, match="未取得正文"):
            service.screener.screen(post, post.account)


def test_failed_account_does_not_return_rolled_back_event_ids(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = x_service(session_factory, settings, FakeFetcher([
        browser_post("901"), browser_post("902")
    ]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        account.account_type = "company"
        session.commit()
    original_upsert = service._upsert_post

    def failing_upsert(
        session: Session, account: XAccount, item: BrowserPost
    ) -> tuple[XPost, bool]:
        if item.post_id == "902":
            raise RuntimeError("second post failed")
        return original_upsert(session, account, item)

    monkeypatch.setattr(service, "_upsert_post", failing_upsert)
    assert service.execute() == set()
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Event)) == 0
        assert session.scalar(select(func.count()).select_from(XPost)) == 0


def test_x_ingestion_filters_types_and_keeps_commentator_fact_for_review(
    session_factory: SessionFactory, settings: Settings
) -> None:
    fetcher = FakeFetcher(
        [
            browser_post("1001"),
            browser_post("1002", post_type="quote"),
            browser_post("1003", post_type="reply"),
            browser_post("1004", post_type="repost"),
            browser_post("1005", age_hours=30),
        ]
    )
    service = x_service(session_factory, settings, fetcher)

    assert service.execute() == set()
    assert service.execute() == set()

    with session_factory() as session:
        posts = session.scalars(select(XPost).order_by(XPost.post_id)).all()
        assert [item.post_id for item in posts] == ["1001", "1002"]
        assert {item.screening_status for item in posts} == {"review"}
        assert all(item.promoted_article_id is None for item in posts)
        assert session.scalar(select(func.count()).select_from(Article)) == 0


def test_x_ingestion_retries_failed_screening_once_provider_recovers(
    session_factory: SessionFactory, settings: Settings
) -> None:
    calls: list[str] = []

    def completion(_system: str, prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("temporary provider failure")
        return json.dumps(SCREENING, ensure_ascii=False)

    service = x_service(session_factory, settings, FakeFetcher([browser_post("1101")]))
    service.screener = XPostScreener(settings, completion=completion)
    assert service.execute() == set()
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "1101"))
        assert post is not None
        assert post.screening_status == "review"
        assert "error" in post.screening

    assert service.execute() == set()
    assert service.execute() == set()

    assert len(calls) == 2
    with session_factory() as session:
        posts = session.scalars(select(XPost).where(XPost.post_id == "1101")).all()
        assert len(posts) == 1
        assert posts[0].screening == SCREENING
        assert posts[0].screening_status == "review"
        assert posts[0].promoted_article_id is None


@pytest.mark.parametrize("status", ["pending", "review"])
@pytest.mark.parametrize("screening", [{}, {"error": ""}])
def test_x_ingestion_retries_existing_posts_without_successful_screening(
    session_factory: SessionFactory,
    settings: Settings,
    status: str,
    screening: dict[str, object],
) -> None:
    service = x_service(session_factory, settings, FakeFetcher([browser_post("1201")]))
    service.execute()
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "1201"))
        assert post is not None
        post.screening_status = status
        post.screening = screening
        session.commit()

    calls: list[str] = []

    def completion(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(SCREENING, ensure_ascii=False)

    service.screener = XPostScreener(settings, completion=completion)
    service.execute()
    service.execute()

    assert len(calls) == 1
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "1201"))
        assert post is not None
        assert post.screening == SCREENING
        assert post.screening_status == "review"


@pytest.mark.parametrize(
    ("status", "screening"),
    [
        (status, screening)
        for status in ("context", "ignore", "ignored", "promoted")
        for screening in ({}, {"error": "prior failure"})
    ]
    + [("review", SCREENING), ("pending", SCREENING)],
)
def test_x_ingestion_preserves_decisions_and_successful_screening(
    session_factory: SessionFactory,
    settings: Settings,
    status: str,
    screening: dict[str, object],
) -> None:
    service = x_service(session_factory, settings, FakeFetcher([browser_post("1301")]))
    service.execute()
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "1301"))
        assert post is not None
        post.screening_status = status
        post.screening = screening
        session.commit()

    calls: list[str] = []

    def completion(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(SCREENING, ensure_ascii=False)

    service.screener = XPostScreener(settings, completion=completion)
    service.execute()

    assert calls == []
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "1301"))
        assert post is not None
        assert post.screening_status == status
        assert post.screening == screening


def test_trusted_account_auto_promotes_and_manual_retraction_excludes_event(
    session_factory: SessionFactory, settings: Settings
) -> None:
    with session_factory() as session:
        session.execute(update(XAccount).values(active=False))
        account = session.scalar(
            select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0])
        )
        assert account is not None
        account.active = True
        account.account_type = "company"
        session.commit()

    service = x_service(session_factory, settings, FakeFetcher([browser_post("2001")]))
    queued = service.execute()
    assert len(queued) == 1

    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "2001"))
        assert post is not None
        assert post.screening_status == "promoted"
        article = session.get(Article, post.promoted_article_id)
        assert article is not None
        assert article.content_kind == "social_post"
        assert article.evidence_role == "official_primary"
        assert article.analysis_eligible is True
        event_id = post.related_event_id
        assert event_id in queued

        assert service.apply_decision(session, post.id, "context") == event_id
        session.commit()
        assert article.analysis_eligible is False
        event = session.get(Event, event_id)
        assert event is not None
        assert event.status == "excluded"


def test_changed_promoted_post_requires_review_and_repromotion_uses_current_text(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    service = x_service(session_factory, settings, FakeFetcher([browser_post("2002")]))
    service.execute(screen_posts=False)
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "2002"))
        assert post is not None
        event_id = service.apply_decision(session, post.id, "promote")
        session.commit()
        article = session.get(Article, post.promoted_article_id)
        assert article is not None and article.analysis_eligible
        previous_event = session.get(Event, event_id)
        assert previous_event is not None
        previous_version = previous_event.evidence_version
        changed = browser_post("2002")
        changed.text = "Corrected official text after publication"
        service._upsert_post(session, post.account, changed)
        session.commit()
        event = session.get(Event, event_id)
        assert event is not None and event.status == "excluded"
        assert event.evidence_version > previous_version
        assert not article.analysis_eligible
        service.apply_decision(session, post.id, "promote")
        session.commit()
        assert article.analysis_eligible
        assert article.summary == changed.text


def test_independent_evidence_count_excludes_personal_social_leads(
    session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        event = Event(event_key="evidence-test", title="Evidence", status="pending")
        session.add(event)
        session.flush()
        articles = [
            Article(
                fingerprint=str(index) * 64,
                canonical_url=f"https://example.com/{index}",
                source=source,
                title=f"Article {index}",
                story_cluster_id=event.event_key,
                content_kind=kind,
                evidence_role=role,
                author_handle=handle,
            )
            for index, (source, kind, role, handle) in enumerate(
                [
                    ("Wire", "news", "reporting", None),
                    ("X:@blogger", "social_post", "social_lead", "blogger"),
                    ("X:@official", "social_post", "official_primary", "official"),
                    ("X:@official", "social_post", "official_primary", "official"),
                ],
                1,
            )
        ]
        session.add_all(articles)
        session.flush()
        session.add_all(
            [EventArticle(event_id=event.id, article_id=item.id) for item in articles]
        )
        session.commit()
        session.refresh(event)
        assert independent_evidence_count(event) == 2
        assert evidence_quality(0) == 0


def test_x_account_and_feed_api(
    session_factory: SessionFactory, settings: Settings
) -> None:
    coordinator = PipelineCoordinator(
        session_factory,
        settings,
        source_factory=lambda _securities, _settings: [],
    )
    app = create_app(settings, session_factory, coordinator)
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/x/accounts",
            json={"handle": "@new_author", "account_type": "media"},
        )
        assert created.status_code == 201
        account_id = created.json()["id"]
        updated = client.patch(
            f"/api/v1/x/accounts/{account_id}",
            json={"display_name": "New Author", "active": False},
        )
        assert updated.status_code == 200
        assert updated.json()["display_name"] == "New Author"
        assert client.post(
            "/api/v1/x/accounts", json={"handle": "new_author"}
        ).status_code == 409

        assert client.get("/x/accounts").status_code == 200
        feed = client.get("/x")
        assert feed.status_code == 200
        assert "博主动态" in feed.text


@pytest.mark.parametrize("manual_status", ["ignore", "context"])
def test_missing_content_api_and_page_preserve_manual_decision(
    session_factory: SessionFactory, settings: Settings, manual_status: str,
) -> None:
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        post = XPost(account_id=account.id, post_id="88001",
                     url=f"https://x.com/{account.handle}/status/88001", post_type="original",
                     text="", quoted_text="", published_at=datetime.now(UTC), media=[],
                     screening_status=manual_status,
                     screening={"classification": "irrelevant", "claim_summary": "Only media"})
        session.add(post)
        session.commit()
        post_id = post.id
    coordinator = PipelineCoordinator(session_factory, settings,
                                      source_factory=lambda _securities, _settings: [])
    with TestClient(create_app(settings, session_factory, coordinator)) as client:
        payload = client.get(f"/api/v1/x/posts?post_id={post_id}").json()[0]
        assert payload["content_missing"] is True
        assert payload["screening_status"] == manual_status
        feed = client.get(f"/x?post_id={post_id}").text
        assert "正文待补抓" in feed
        assert f'data-screening-status="{manual_status}"' in feed
        assert payload["screening_status_label"] in feed
        assert "未完成筛选" in feed
        assert "仅媒体" not in feed
        assert "Only media" not in feed
        assert ">irrelevant</span>" not in feed


def test_collection_completes_detail_without_model_and_retains_full_text(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99101"), text="摘要", raw_data={"is_truncated": True})
    full = replace(preview, text="完整原帖正文以及财务来源", raw_data={"is_truncated": False})
    fetcher = DetailFetcher([preview], full)
    service = x_service(session_factory, settings.model_copy(update={"llm_enabled": False}),
                        fetcher)
    assert service.execute() == set()
    assert fetcher.detail_calls == [preview.url]
    service.execute()
    assert fetcher.detail_calls == [preview.url]
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == preview.post_id))
        assert post is not None
        assert post.text == full.text and post.screening_status == "pending"
        assert post.raw_data["content_fetch"]["status"] == "complete"
        assert post.raw_data["content_fetch"]["automatic_attempts"] == 1


def test_existing_incomplete_post_is_retried_outside_profile_first_page(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99102"), raw_data={"is_truncated": True})
    fetcher = DetailFetcher([], replace(preview, raw_data={"is_truncated": False}))
    service = x_service(session_factory, settings, fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        service._upsert_post(session, account, preview)
        session.commit()
    service.execute(screen_posts=False)
    assert fetcher.detail_calls == [preview.url]


def test_detail_automatic_retry_is_bounded_and_manual_does_not_reset_budget(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [datetime.now(UTC)]
    monkeypatch.setattr(x_posts, "utc_now", lambda: clock[0])
    preview = replace(browser_post("99103"), text="摘要", raw_data={"is_truncated": True})
    fetcher = DetailFetcher([preview], preview)
    service = x_service(session_factory, settings, fetcher)
    for hours, expected in ((0, 1), (0, 1), (1, 2), (1, 2), (5, 3), (24, 3)):
        clock[0] += timedelta(hours=hours)
        service.execute(screen_posts=False)
        assert len(fetcher.detail_calls) == expected
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == preview.post_id))
        assert post is not None
        post_id = post.id
        state = post.raw_data["content_fetch"]
        assert state["automatic_attempts"] == 3 and state["status"] == "stopped"
        assert state["next_retry_at"] is None
    assert service.refresh_post(post_id)["status"] == "stopped"
    assert len(fetcher.detail_calls) == 4
    service.execute(screen_posts=False)
    assert len(fetcher.detail_calls) == 4
    with session_factory() as session:
        post = session.get(XPost, post_id)
        assert post is not None
        assert post.raw_data["content_fetch"]["attempts"] == 4
        assert post.raw_data["content_fetch"]["automatic_attempts"] == 3
        assert post.raw_data["content_fetch"]["manual_attempts"] == 1


def test_detail_batch_limit_and_subscription_do_not_hammer_public_pages(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    previews = [replace(browser_post(str(99200 + i)), raw_data={"is_truncated": True})
                for i in range(8)]
    restricted = replace(browser_post("99300"), raw_data={
        "is_truncated": True, "content_access": "subscription_required",
    })
    fetcher = DetailFetcher([*previews, restricted], previews[0])
    service = x_service(session_factory, settings, fetcher)
    service.execute(screen_posts=False)
    assert len(fetcher.detail_calls) == 5
    assert restricted.url not in fetcher.detail_calls
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == restricted.post_id))
        assert post is not None
        assert post.raw_data["content_fetch"]["status"] == "restricted"
        post_id = post.id
    fetcher.detail = restricted
    assert service.refresh_post(post_id)["status"] == "restricted"
    assert len(fetcher.detail_calls) == 6


def test_failed_detail_preserves_text_and_profile_success_without_error_secrets(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99104"), raw_data={"is_truncated": True})
    fetcher = DetailFetcher([preview], RuntimeError("PRIVATE_COOKIE_SENTINEL"))
    service = x_service(session_factory, settings, fetcher)
    service.execute(screen_posts=False)
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == preview.post_id))
        assert post is not None and post.text == preview.text
        state = post.raw_data["content_fetch"]
        assert state["status"] == "failed" and state["next_retry_at"]
        assert "PRIVATE_COOKIE_SENTINEL" not in json.dumps(post.raw_data)
        health = session.scalar(select(SourceHealth).where(
            SourceHealth.source == f"X:@{DEFAULT_X_ACCOUNTS[0]}"))
        assert health is not None and health.last_success_at is not None
        assert health.last_error is None


def test_detail_does_not_hold_write_transaction_or_overwrite_manual_decision(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    preview = replace(browser_post("99105"), raw_data={"is_truncated": True})
    fetcher = DetailFetcher([], preview)
    service = x_service(session_factory, settings, fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        session.commit()
        post_id = post.id

    def detail(_url: str) -> BrowserPost:
        with session_factory() as session:
            service.apply_decision(session, post_id, "ignore")
            session.commit()
        return replace(preview, text="补抓后的完整正文", raw_data={"is_truncated": False})

    monkeypatch.setattr(fetcher, "fetch_post", detail)
    assert service.refresh_post(post_id)["status"] == "complete"
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None and current.screening_status == "ignore"
        assert current.text == "补抓后的完整正文"
        assert current.raw_data["content_fetch"]["manual_attempts"] == 1


def test_shorter_preview_and_profile_refresh_preserve_detail_metadata(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99106"), text="较长的已取得正文摘要", raw_data={
        "is_truncated": True, "content_fetch": {"attempts": 2, "status": "partial"},
    })
    service = x_service(session_factory, settings, FakeFetcher([]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        service._upsert_post(session, account, replace(preview, text="较短摘要", raw_data={
            "is_truncated": True,
        }))
        assert post.text == preview.text
        assert post.raw_data["content_fetch"] == {"attempts": 2, "status": "partial"}


@pytest.mark.parametrize("kind", ["missing", "truncated", "subscription"])
def test_manual_promotion_requires_complete_content(
    session_factory: SessionFactory, settings: Settings, kind: str,
) -> None:
    item = browser_post("99107")
    if kind == "missing":
        item.text = ""
    item.raw_data = {"is_truncated": kind == "truncated", "content_access": (
        "subscription_required" if kind == "subscription" else "unknown"
    )}
    service = x_service(session_factory, settings, FakeFetcher([]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, item)
        with pytest.raises(ValueError, match="正文"):
            service.apply_decision(session, post.id, "promote")
        assert session.scalar(select(func.count()).select_from(Article)) == 0
        assert post.promoted_article_id is None


def test_manual_complete_promotion_still_works_with_model_paused(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    service = x_service(session_factory, settings.model_copy(update={"llm_enabled": False}),
                        FakeFetcher([]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, browser_post("99108"))
        event_id = service.apply_decision(session, post.id, "promote")
        assert event_id is not None
        article = session.get(Article, post.promoted_article_id)
        assert article is not None and article.raw_data["is_truncated"] is False
        assert article.raw_data["content_access"] == "unknown"


def test_failed_refresh_of_existing_complete_body_is_not_reported_successful(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    full = browser_post("99109")
    service = x_service(session_factory, settings, DetailFetcher([], TimeoutError()))
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, full)
        session.commit()
        post_id = post.id
    result = service.refresh_post(post_id)
    assert result["status"] == "failed" and "此前" in result["message"]
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None and current.text == full.text
        assert not current.raw_data.get("is_truncated")
        assert current.raw_data["content_fetch"]["next_retry_at"] is None


@pytest.mark.parametrize("field", ["text", "quoted_text"])
@pytest.mark.parametrize("length", [15_000, 50_001])
def test_long_post_is_preserved_or_explicitly_marked_locally_truncated(
    field: str, length: int,
) -> None:
    payload = {"url": "https://x.com/example/status/99110", "text": "正文",
               "quoted_text": "引用", "published_at": datetime.now(UTC).isoformat(),
               field: "长" * length}
    post = BrowserPost.from_payload(payload)
    assert post is not None
    assert len(getattr(post, field)) == min(length, 50_000)
    assert post.raw_data["is_truncated"] is (length > 50_000)
    assert len(post.raw_data[field]) == min(length, 50_000)


def test_late_detail_response_cannot_overwrite_newer_fetch(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    preview = replace(browser_post("99111"), raw_data={"is_truncated": True})
    fetcher = DetailFetcher([], preview)
    service = x_service(session_factory, settings, fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        session.commit()
        post_id = post.id

    def newer(_url: str) -> BrowserPost:
        return replace(preview, text="较新补抓的完整正文", raw_data={"is_truncated": False})

    def older(_url: str) -> BrowserPost:
        monkeypatch.setattr(fetcher, "fetch_post", newer)
        assert service.refresh_post(post_id)["status"] == "complete"
        return replace(preview, text="较早请求迟到的正文", raw_data={"is_truncated": False})

    monkeypatch.setattr(fetcher, "fetch_post", older)
    result = service.refresh_post(post_id)
    assert "未覆盖" in result["message"]
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None and current.text == "较新补抓的完整正文"
        assert current.raw_data["content_fetch"]["attempts"] == 2


def test_detail_identity_mismatch_retains_original_and_records_parse_failure(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    preview = replace(browser_post("99112"), raw_data={"is_truncated": True})
    fetcher = DetailFetcher([], preview)
    service = x_service(session_factory, settings, fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        session.commit()
        post_id = post.id
    monkeypatch.setattr(fetcher, "fetch_post", lambda _url: replace(
        preview, url="https://x.com/another/status/99112", text="错误作者的正文"))
    assert service.refresh_post(post_id)["status"] == "failed"
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None and current.text == preview.text
        assert current.raw_data["content_fetch"]["error_code"] == "parse"


@pytest.mark.parametrize("mode", ["public", "auto", "browser"])
def test_only_explicit_browser_rechecks_previously_public_restricted_post(
    session_factory: SessionFactory, settings: Settings, mode: str,
) -> None:
    preview = replace(browser_post("99401"), raw_data={
        "is_truncated": True, "content_access": "subscription_required",
        "collection_method": "public_profile",
    })
    fetcher = DetailFetcher([], replace(preview, text="登录后可见的完整正文", raw_data={
        "is_truncated": False, "collection_method": "browser",
    }))
    service = x_service(session_factory, settings.model_copy(update={"x_fetch_mode": mode}),
                        fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        session.commit()
        post_id = post.id
    service.execute(screen_posts=False)
    if mode == "browser":
        assert fetcher.detail_calls == [preview.url]
        with session_factory() as session:
            current = session.get(XPost, post_id)
            assert current is not None and current.text == "登录后可见的完整正文"
            assert current.raw_data["content_fetch"]["automatic_attempts"] == 1
            assert current.raw_data["content_fetch"]["status"] == "complete"
    else:
        assert not fetcher.detail_calls
        service._refresh_post(post_id, automatic=True)
        assert not fetcher.detail_calls


def test_browser_confirmed_subscription_restriction_is_only_rechecked_once(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99402"), raw_data={
        "is_truncated": True, "content_access": "subscription_required",
    })
    fetcher = DetailFetcher([preview], preview)
    service = x_service(session_factory, settings.model_copy(update={"x_fetch_mode": "browser"}),
                        fetcher)
    service.execute(screen_posts=False)
    service.execute(screen_posts=False)
    assert fetcher.detail_calls == [preview.url]
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == preview.post_id))
        assert post is not None
        state = post.raw_data["content_fetch"]
        assert state["browser_access_checked"] is True
        assert state["status"] == "restricted" and state["next_retry_at"] is None
        post_id = post.id
    service._refresh_post(post_id, automatic=True)
    assert len(fetcher.detail_calls) == 1


def test_browser_access_network_failure_keeps_backoff_without_confirming_restriction(
    session_factory: SessionFactory, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [datetime.now(UTC)]
    monkeypatch.setattr(x_posts, "utc_now", lambda: clock[0])
    preview = replace(browser_post("99403"), raw_data={
        "is_truncated": True, "content_access": "subscription_required",
    })
    fetcher = DetailFetcher([preview], TimeoutError())
    service = x_service(session_factory, settings.model_copy(update={"x_fetch_mode": "browser"}),
                        fetcher)
    service.execute(screen_posts=False)
    service.execute(screen_posts=False)
    assert len(fetcher.detail_calls) == 1
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == preview.post_id))
        assert post is not None
        state = post.raw_data["content_fetch"]
        assert state.get("browser_access_checked") is not True
        assert state["status"] == "failed" and state["next_retry_at"]
        assert state["automatic_attempts"] == 1
        post_id = post.id
    service._refresh_post(post_id, automatic=True)
    assert len(fetcher.detail_calls) == 1
    clock[0] += timedelta(hours=1)
    fetcher.detail = replace(preview, raw_data={"is_truncated": False})
    service.execute(screen_posts=False)
    assert len(fetcher.detail_calls) == 2
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None and current.raw_data["content_fetch"]["status"] == "complete"


def test_browser_recheck_keeps_exhausted_automatic_budget_and_allows_manual_retry(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    preview = replace(browser_post("99404"), raw_data={
        "is_truncated": True, "content_access": "subscription_required",
        "content_fetch": {"attempts": 3, "automatic_attempts": 3},
    })
    fetcher = DetailFetcher([], replace(preview, raw_data={"is_truncated": False}))
    service = x_service(session_factory, settings.model_copy(update={"x_fetch_mode": "browser"}),
                        fetcher)
    with session_factory() as session:
        account = session.scalar(select(XAccount).order_by(XAccount.id))
        assert account is not None
        post, _ = service._upsert_post(session, account, preview)
        session.commit()
        post_id = post.id
    service.execute(screen_posts=False)
    service._refresh_post(post_id, automatic=True)
    assert not fetcher.detail_calls
    assert service.refresh_post(post_id)["status"] == "complete"
    with session_factory() as session:
        current = session.get(XPost, post_id)
        assert current is not None
        assert current.raw_data["content_fetch"]["automatic_attempts"] == 3
        assert current.raw_data["content_fetch"]["manual_attempts"] == 1
