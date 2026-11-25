from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pytest
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Article, Event, EventSecurityImpact, IngestionRun, XPost
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.coordinator import PipelineCoordinator
from trade_news_analysis.services.ingestion import IngestionService
from trade_news_analysis.services.normalization import NormalizedArticle
from trade_news_analysis.services.sources import SourceResult
from trade_news_analysis.services.x_posts import XPostScreener

from .test_analysis import add_pending_event
from .test_x_posts import FakeFetcher, browser_post, x_service


@pytest.fixture
def paused_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={
        "llm_enabled": False,
        "llm_api_key": SecretStr("test-paused-key"),
        "research_refresh_enabled": False,
    })


def test_pause_disables_configured_model_without_removing_key(
    paused_settings: Settings,
) -> None:
    assert paused_settings.llm_api_key is not None
    assert not paused_settings.llm_enabled
    assert not paused_settings.llm_configured
    assert paused_settings.model_copy(update={"llm_enabled": True}).llm_configured


def test_pause_flag_is_loaded_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ENABLED", "false")
    configured = Settings(llm_api_key=SecretStr("test-paused-key"))

    assert not configured.llm_enabled
    assert not configured.llm_configured


@pytest.mark.parametrize("service", ["analysis", "x_posts"])
@pytest.mark.parametrize("injected", [False, True])
def test_pause_stops_every_completion_before_client_or_injected_callback(
    paused_settings: Settings, service: str, injected: bool,
) -> None:
    completion = Mock(return_value="{}")
    with patch("trade_news_analysis.services.llm_gateway.OpenAI") as client:
        with pytest.raises(RuntimeError, match="暂停"):
            if service == "analysis":
                EventAnalyzer(
                    paused_settings, completion=completion if injected else None,
                )._complete("system", "prompt")
            else:
                XPostScreener(
                    paused_settings, completion=completion if injected else None,
                )._complete("prompt")

    client.assert_not_called()
    completion.assert_not_called()


def test_paused_event_stays_unavailable_without_model_attempts(
    session: Session, paused_settings: Settings,
) -> None:
    event = add_pending_event(session)
    completion = Mock(return_value="{}")
    with patch("trade_news_analysis.services.llm_gateway.OpenAI") as client:
        EventAnalyzer(paused_settings, completion=completion).analyze_event(session, event)

    assert event.status == "unavailable"
    assert "暂停" in (event.error or "")
    assert event.analysis_next_retry_at is None
    assert event.analysis_attempts == 0
    assert session.scalar(select(func.count()).select_from(EventSecurityImpact)) == 0
    client.assert_not_called()
    completion.assert_not_called()


def test_paused_x_screening_keeps_collected_posts_pending_without_errors(
    session_factory: SessionFactory, paused_settings: Settings,
) -> None:
    service = x_service(
        session_factory, paused_settings, FakeFetcher([browser_post("99077")]),
    )
    service.execute(screen_posts=False)
    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "99077"))
        assert post is not None and post.screening_status == "pending"
        version, text = post.screening_version, post.text

    with patch.object(service.screener, "screen") as screen:
        assert service.screen_pending() == set()
        assert service.screen_pending() == set()
        screen.assert_not_called()

    with session_factory() as session:
        post = session.scalar(select(XPost).where(XPost.post_id == "99077"))
        assert post is not None and post.screening_status == "pending"
        assert post.screening_version == version and post.text == text
        assert not post.screening


@pytest.mark.parametrize("auto_analyze", [False, True])
def test_paused_model_preserves_news_collection_even_when_auto_analysis_is_enabled(
    session_factory: SessionFactory, paused_settings: Settings, auto_analyze: bool,
) -> None:
    configured = paused_settings.model_copy(update={"auto_analyze": auto_analyze})

    class RecentSource:
        name = "paused-model-test-feed"
        markets: tuple[str, ...] = ("US",)
        coverage = "broad"

        def fetch(self) -> SourceResult:
            first = NormalizedArticle(
                source="Example Wire",
                title="朱雀三号成功完成火箭回收",
                summary="火箭完成返回和回收验证。",
                url="https://example.com/story-one",
                published_at=datetime.now(UTC),
            )
            second = replace(
                first, source="Another Wire", title=f"{first.title}！",
                url="https://example.com/story-two",
            )
            return SourceResult(
                source=self.name,
                articles=[first, second, first],
            )

    completion = Mock(return_value="{}")
    coordinator = PipelineCoordinator(
        session_factory, configured,
        analyzer=EventAnalyzer(configured, completion=completion),
    )
    coordinator.ingestion = IngestionService(
        session_factory, configured,
        source_factory=lambda _securities, _settings: [RecentSource()],
        master_factory=lambda _settings: None,
    )
    with patch("trade_news_analysis.services.llm_gateway.OpenAI") as client:
        try:
            run_id = coordinator.submit_pipeline("pause-test")
            coordinator.wait_for_pipeline()
        finally:
            coordinator.shutdown()

    client.assert_not_called()
    completion.assert_not_called()
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Article)) == 2
        assert session.scalar(select(func.count()).select_from(Event)) == 1
        assert session.scalar(select(func.count()).select_from(EventSecurityImpact)) == 0
        run = session.get(IngestionRun, run_id)
        assert run is not None and run.articles_new == 2 and run.completed_at is not None
        event = session.scalar(select(Event))
        assert event is not None
        assert event.status == ("unavailable" if auto_analyze else "pending")
