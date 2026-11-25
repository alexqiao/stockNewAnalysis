from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from trade_news_analysis.config import DEFAULT_X_ACCOUNTS, Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.models import Article, XAccount
from trade_news_analysis.services.coordinator import PipelineCoordinator
from trade_news_analysis.services.x_posts import XIngestionService

from .test_x_posts import FakeFetcher, browser_post, x_service


@pytest.fixture
def content_client(
    settings: Settings, session_factory: SessionFactory,
) -> Iterator[tuple[TestClient, XIngestionService, int]]:
    paused = settings.model_copy(update={"llm_enabled": False})
    service = x_service(session_factory, paused, FakeFetcher([]))
    with session_factory() as session:
        account = session.scalar(select(XAccount).where(XAccount.handle == DEFAULT_X_ACCOUNTS[0]))
        assert account is not None
        item = browser_post("2118927860950085916")
        item.text = "已知摘要…"
        item.raw_data = {"is_truncated": True, "collection_method": "public_profile"}
        post, _ = service._upsert_post(session, account, item)
        session.commit()
        identifier = post.id
    coordinator = PipelineCoordinator(session_factory, paused, x_ingestion=service)
    with TestClient(create_app(paused, session_factory, coordinator)) as client:
        yield client, service, identifier


def test_paused_model_does_not_hide_collected_text(
    content_client: tuple[TestClient, XIngestionService, int],
) -> None:
    client, _service, identifier = content_client
    data = client.get(f"/api/v1/x/posts?post_id={identifier}").json()[0]
    assert data["text"] == "已知摘要…"
    assert data["screening_status_label"] == "待筛选"
    assert "模型筛选已暂停" in data["screening_note"]


@pytest.mark.parametrize("restricted", [False, True])
def test_content_refresh_is_separate_from_screening_and_promotion(
    content_client: tuple[TestClient, XIngestionService, int],
    session_factory: SessionFactory, monkeypatch: pytest.MonkeyPatch, restricted: bool,
) -> None:
    client, service, identifier = content_client
    item = replace(browser_post("2118927860950085916"),
                   text="已知摘要…" if restricted else "补抓得到的完整原文，保持来源内容。",
                   raw_data={"is_truncated": restricted,
                             "content_access": "subscription_required" if restricted else None})
    fetch = Mock(return_value=item)
    monkeypatch.setattr(service.fetcher, "fetch_post", fetch, raising=False)
    screen = Mock(side_effect=AssertionError("content refresh must not call model"))
    monkeypatch.setattr(service.screener, "screen", screen)
    response = client.post(f"/api/v1/x/posts/{identifier}/refresh-content")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == ("restricted" if restricted else "complete")
    assert data["post"]["text"] == item.text
    assert data["post"]["is_truncated"] is restricted
    assert data["post"]["screening_status"] == "pending"
    assert data["post"]["content_fetch"]["attempts"] == 1
    screen.assert_not_called()
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Article)) == 0


def test_failed_content_refresh_preserves_text_and_redacts_exception(
    content_client: tuple[TestClient, XIngestionService, int], monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, service, identifier = content_client
    fetch = Mock(side_effect=RuntimeError("synthetic-private-credential-value"))
    monkeypatch.setattr(service.fetcher, "fetch_post", fetch, raising=False)
    response = client.post(f"/api/v1/x/posts/{identifier}/refresh-content")
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["post"]["text"] == "已知摘要…"
    assert "synthetic-private-credential-value" not in response.text
    assert client.post("/api/v1/x/posts/999999/refresh-content").status_code == 404


def test_incomplete_post_cannot_be_manually_promoted(
    content_client: tuple[TestClient, XIngestionService, int],
) -> None:
    client, _service, identifier = content_client
    response = client.post(f"/api/v1/x/posts/{identifier}/decision", json={"decision": "promote"})
    assert response.status_code == 422

