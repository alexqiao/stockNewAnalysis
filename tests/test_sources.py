from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr, ValidationError
from sqlalchemy import select

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Article, Event, IngestionRun, Security
from trade_news_analysis.services.analysis import build_event_prompt, pending_analysis_predicate
from trade_news_analysis.services.analysis_window import (
    batch_news_window,
    event_news_window,
    recent_news_predicate,
)
from trade_news_analysis.services.ingestion import IngestionService
from trade_news_analysis.services.sources import (
    BlsEmploymentSituationSource,
    FinnhubCompanyNewsSource,
    GdeltNewsSource,
    SecEdgarFilingsSource,
    SecTickerDirectory,
    TushareNewsSource,
    YFinanceTickerSource,
    build_default_sources,
)

NOW = datetime(2026, 8, 27, 12, tzinfo=UTC)


def apple() -> Security:
    return Security(
        market="US",
        exchange="NASDAQ",
        symbol="AAPL",
        name="Apple Inc.",
        aliases=["Apple"],
        active=True,
    )


def test_finnhub_company_news_uses_header_key_and_filters_lookback(
    settings: Settings,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_fetcher(url: str, _timeout: float, headers: dict[str, str]) -> Any:
        calls.append((url, headers))
        return [
            {
                "headline": "Apple signs a new supply agreement",
                "summary": "The supplier disclosed a multi-year agreement.",
                "source": "Example Wire",
                "url": "https://example.com/apple?utm_source=finnhub",
                "datetime": int(datetime(2026, 8, 27, 10, tzinfo=UTC).timestamp()),
            },
            {
                "headline": "Old Apple story",
                "source": "Example Wire",
                "url": "https://example.com/old",
                "datetime": int(datetime(2026, 8, 20, 10, tzinfo=UTC).timestamp()),
            },
        ]

    configured = settings.model_copy(
        update={
            "finnhub_api_key": SecretStr("secret-key"),
            "finnhub_news_enabled": True,
            "news_lookback_hours": 48,
        }
    )
    result = FinnhubCompanyNewsSource(
        apple(), configured, fetcher=fake_fetcher, now=lambda: NOW
    ).fetch()

    assert len(result.articles) == 1
    assert result.articles[0].hinted_symbols == {"AAPL"}
    assert result.articles[0].url == "https://example.com/apple"
    assert "secret-key" not in calls[0][0]
    assert calls[0][1]["X-Finnhub-Token"] == "secret-key"


def test_sec_edgar_emits_only_recent_material_filings(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    def fake_fetcher(url: str, _timeout: float, _headers: dict[str, str]) -> Any:
        if url.endswith("company_tickers.json"):
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
        assert url.endswith("CIK0000320193.json")
        return {
            "filings": {
                "recent": {
                    "form": ["8-K", "4", "10-Q/A", "10-K"],
                    "acceptanceDateTime": [
                        "2026-08-27T10:30:00Z",
                        "2026-08-27T10:00:00Z",
                        "2026-08-26T09:00:00Z",
                        "2026-08-01T09:00:00Z",
                    ],
                    "filingDate": ["2026-08-27", "2026-08-27", "2026-08-26", "2026-08-01"],
                    "accessionNumber": [
                        "0000320193-26-000001",
                        "0000320193-26-000002",
                        "0000320193-26-000003",
                        "0000320193-26-000004",
                    ],
                    "primaryDocument": ["aapl-8k.htm", "form4.xml", "aapl-10q.htm", "aapl-10k.htm"],
                }
            }
        }

    configured = settings.model_copy(update={"news_lookback_hours": 48})
    directory = SecTickerDirectory(configured, fetcher=fake_fetcher)
    result = SecEdgarFilingsSource(
        apple(),
        configured,
        directory,
        fetcher=fake_fetcher,
        document_fetcher=lambda _url, _timeout, _headers: (
            "<html><body>Apple signed a material supply agreement.</body></html>"
        ),
        now=lambda: NOW,
    ).fetch()

    assert [article.title for article in result.articles] == [
        "Apple Inc. filed 8-K with the SEC",
        "Apple Inc. filed 10-Q with the SEC",
    ]
    assert all(article.hinted_symbols == {"AAPL"} for article in result.articles)
    assert result.articles[0].url.endswith("/000032019326000001/aapl-8k.htm")
    assert "material supply agreement" in result.articles[0].summary
    assert result.articles[0].raw_data["document_loaded"] is True
    with session_factory() as session:
        _, event_id = IngestionService(session_factory, settings)._persist_article(
            session, result.articles[0],
        )
        event = session.get(Event, event_id)
        assert event
        prompt = build_event_prompt(event)
        assert '"basis": "sec_filer"' in prompt and '"cik": "320193"' in prompt
        assert '"symbol": "AAPL"' in prompt
        article = event.article_links[0].article
        article.raw_data = {k: v for k, v in article.raw_data.items() if k != "issuer_hints"}
        assert '"cik": "320193"' in build_event_prompt(event)


def test_yahoo_feed_and_related_tickers_reach_discovery(
    settings: Settings, session_factory: SessionFactory,
) -> None:
    stock = SimpleNamespace(news=[{"title": "Supply agreement", "relatedTickers": ["MSFT"]}])
    article, = YFinanceTickerSource(apple(), stock_factory=lambda _: stock).fetch().articles
    with session_factory() as session:
        _, event_id = IngestionService(session_factory, settings)._persist_article(session, article)
        event = session.get(Event, event_id)
        assert event
        prompt = build_event_prompt(event)
        assert '"basis": "yahoo_feed"' in prompt and '"symbol": "AAPL"' in prompt
        assert '"symbol": "MSFT", "basis": "yahoo_related"' in prompt
        event.article_links[0].article.raw_data = {
            "content": {"finance": {"stockTickers": [{"symbol": "MSFT"}]}},
        }
        assert '"symbol": "MSFT", "basis": "yahoo_related"' in build_event_prompt(event)


def test_gdelt_company_query_normalizes_compact_timestamp(settings: Settings) -> None:
    requested_url = ""
    requested_query = ""

    def fake_fetcher(url: str, _timeout: float, _headers: dict[str, str]) -> Any:
        nonlocal requested_query, requested_url
        requested_url = url
        requested_query = parse_qs(urlsplit(url).query)["query"][0]
        return {
            "articles": [
                {
                    "title": "Apple supplier expands production capacity",
                    "url": "https://example.com/supply-chain?utm_medium=feed",
                    "domain": "example.com",
                    "seendate": "20260827T103000Z",
                    "language": "English",
                }
            ]
        }

    configured = settings.model_copy(
        update={
            "gdelt_base_url": "http://api.gdeltproject.org/api/v2/doc/doc"
        }
    )
    result = GdeltNewsSource([apple()], configured, fetcher=fake_fetcher).fetch()

    assert requested_url.startswith("http://api.gdeltproject.org/")
    assert requested_query == '"Apple Inc."'
    assert len(result.articles) == 1
    assert result.articles[0].source == "GDELT:example.com"
    assert result.articles[0].hinted_symbols == {"AAPL"}
    assert result.articles[0].published_at == datetime(2026, 8, 27, 10, 30, tzinfo=UTC)


def test_gdelt_base_url_rejects_non_official_hosts() -> None:
    with pytest.raises(ValidationError, match="GDELT_BASE_URL"):
        Settings(
            gdelt_base_url="http://127.0.0.1/api/v2/doc/doc",
        )


def test_tushare_news_preserves_record_id_and_local_timestamp(
    settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = TushareNewsSource(settings.model_copy(update={"tushare_token": SecretStr("test")}))
    row = {"id": 17, "datetime": "2026-08-20 13:45:16.123", "title": "标题", "content": "正文"}
    monkeypatch.setattr(source.client, "query", lambda *args: [row.copy()])
    first = source.fetch().articles
    assert first[0].published_at == datetime(2026, 8, 20, 5, 45, 16, 123000, tzinfo=UTC)
    assert len({item.fingerprint for item in first}) == len(first)
    row.update(title="修订标题", content="修订正文")
    assert source.fetch().articles[0].fingerprint == first[0].fingerprint


def test_bls_employment_source_builds_observed_macro_release(settings: Settings) -> None:
    def fake_fetcher(url: str, _timeout: float, _headers: dict[str, str]) -> Any:
        series_id = url.split("/data/", 1)[1].split("?", 1)[0]
        if series_id == "CES0000000001":
            rows = [
                {
                    "year": "2026",
                    "period": "M08",
                    "periodName": "August",
                    "latest": "true",
                    "value": "159075",
                },
                {
                    "year": "2026",
                    "period": "M07",
                    "periodName": "July",
                    "value": "158913",
                },
            ]
        else:
            rows = [
                {
                    "year": "2026",
                    "period": "M08",
                    "periodName": "August",
                    "latest": "true",
                    "value": "4.1",
                }
            ]
        return {
            "status": "REQUEST_SUCCEEDED",
            "Results": {"series": [{"seriesID": series_id, "data": rows}]},
        }

    released_at = datetime(2026, 9, 5, 2, tzinfo=UTC)
    result = BlsEmploymentSituationSource(
        settings, fetcher=fake_fetcher, now=lambda: released_at
    ).fetch()

    assert len(result.articles) == 1
    article = result.articles[0]
    assert article.source == "BLS Employment Situation"
    assert article.published_at is None and article.fetched_at == released_at
    assert article.title == "美国 2026 年 8 月非农就业增加 16.2 万，失业率 4.1%"
    assert article.raw_data["payroll_change_thousands"] == 162
    assert "15907.5 万" in article.summary
    assert "缺少市场一致预期" in article.summary
    next_run = BlsEmploymentSituationSource(
        settings,
        fetcher=fake_fetcher,
        now=lambda: datetime(2026, 9, 6, 2, tzinfo=UTC),
    ).fetch()
    assert article.fingerprint == next_run.articles[0].fingerprint


@pytest.mark.parametrize("legacy", [False, True])
def test_bls_ingestion_only_invalidates_on_observation_revisions(
    session_factory: SessionFactory, settings: Settings, legacy: bool,
) -> None:
    at = datetime(2026, 9, 5, 2, tzinfo=UTC)
    latest = {"year": "2026", "period": "M08", "latest": "true", "value": "159075"}

    def fetcher(url: str, _timeout: float, _headers: dict[str, str]) -> Any:
        rows = ([latest, {"year": "2026", "period": "M07", "value": "158913"}]
                if "CES0000000001" in url else [{**latest, "value": "4.1"}])
        return {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": rows}]}}

    source = BlsEmploymentSituationSource(settings, fetcher=fetcher, now=lambda: at)
    service = IngestionService(session_factory, settings, source_factory=lambda *_: [source],
                               master_factory=lambda _: None)
    service.execute_run(service.create_run("first"))
    with session_factory() as session:
        event = session.scalars(select(Event)).one()
        event.status, event.analyzed_evidence_version = "complete", event.evidence_version
        article = session.scalars(select(Article)).one()
        if legacy:
            article.published_at = at
            article.fingerprint = "legacy-value-specific-key"
        before = article.raw_data
        session.commit()

    at = at.replace(day=6)
    run_id = service.create_run("repeat")
    service.execute_run(run_id)
    with session_factory() as session:
        run = session.get(IngestionRun, run_id)
        assert run is not None and run.status == "complete"
        assert run.articles_seen == 1 and run.articles_new == run.analyses_created == 0
        event = session.scalars(select(Event)).one()
        assert event.status == "complete" and not event.analysis_stale
        assert event.evidence_version == event.analyzed_evidence_version == 0
        assert session.scalars(select(Article)).one().raw_data == before
        assert event_news_window(event, at)["reason"] == "missing_news_time"
        assert batch_news_window(session, [event.id], at)[event.id] == event_news_window(event, at)
        assert session.scalar(select(Event.id).where(recent_news_predicate(at))) is None

    latest["value"] = "159075.01"  # Both displayed headlines round to the same value.
    service.execute_run(service.create_run("corrected"))
    service.execute_run(service.create_run("unchanged correction"))
    with session_factory() as session:
        event = session.scalars(select(Event)).one()
        assert event.status == "stale" and event.evidence_version == 1
        article = session.scalars(select(Article)).one()
        assert article.raw_data["payroll_level_thousands"] == 159075.01
        assert article.published_at is None and article.fetched_at.replace(tzinfo=UTC) == at
        assert session.scalar(select(Event.id).where(pending_analysis_predicate(True, at))) is None

    latest["vintage"] = "final"
    service.execute_run(service.create_run("new vintage"))
    with session_factory() as session:
        assert session.scalars(select(Event.evidence_version)).one() == 2


def test_default_source_factory_adds_optional_providers(settings: Settings) -> None:
    configured = settings.model_copy(
        update={
            "finnhub_api_key": SecretStr("secret-key"),
            "finnhub_news_enabled": True,
            "sec_edgar_enabled": True,
            "gdelt_news_enabled": True,
        }
    )
    names = {source.name for source in build_default_sources([apple()], configured)}

    assert "Finnhub:AAPL" in names
    assert "SEC EDGAR:AAPL" in names
    assert "GDELT DOC" in names
    assert "BLS Employment Situation" in names
