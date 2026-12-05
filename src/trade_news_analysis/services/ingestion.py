"""Idempotent raw-news persistence and event clustering."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import OPPORTUNITY_ASSET_SYMBOLS, Settings
from ..db import SessionFactory
from ..models import (
    Article,
    Event,
    EventArticle,
    IngestionRun,
    Security,
    SourceHealth,
    Watchlist,
    utc_now,
)
from .analysis_versions import invalidate_event_analysis
from .news_materiality import is_repeat_report, same_news_text
from .normalization import (
    BLS_EMPLOYMENT_SOURCE,
    NormalizedArticle,
    article_fingerprint,
    ensure_aware,
    legacy_fallback_fingerprint,
    normalize_url,
    parse_datetime,
    title_similarity,
)
from .providers import (
    SecurityMasterProvider,
    SecurityRecord,
    build_security_master_provider,
    hk_stock_code,
)
from .semantic import SemanticTitleMatcher, SentenceTransformerTitleMatcher
from .sources import NewsSource, build_default_sources

SourceFactory = Callable[[list[Security], Settings], list[NewsSource]]
MasterFactory = Callable[[Settings], SecurityMasterProvider | None]
SOURCE_FAILURE_BACKOFF = timedelta(hours=6)


class IngestionService:
    def __init__(
        self,
        session_factory: SessionFactory,
        settings: Settings,
        source_factory: SourceFactory = build_default_sources,
        master_factory: MasterFactory = build_security_master_provider,
        semantic_matcher: SemanticTitleMatcher | None = None,
    ):
        self.session_factory = session_factory
        self.settings = settings
        self.source_factory = source_factory
        self.master_factory = master_factory
        self.semantic_matcher = semantic_matcher or SentenceTransformerTitleMatcher(settings)

    def create_run(self, trigger: str) -> int:
        with self.session_factory() as session:
            run = IngestionRun(trigger=trigger, status="queued")
            session.add(run)
            session.commit()
            return run.id

    def _cluster_id(self, session: Session, item: NormalizedArticle) -> str:
        anchor = ensure_aware(item.published_at or item.fetched_at or utc_now())
        start, end = anchor - timedelta(hours=72), anchor + timedelta(hours=72)
        nearby = session.scalars(
            select(Article).where(
                Article.published_at.between(start, end)
                | (Article.published_at.is_(None) & Article.fetched_at.between(start, end))
            )
        ).all()
        lexical_scores = [title_similarity(candidate.title, item.title) for candidate in nearby]
        semantic_scores = self.semantic_matcher.similarities(
            item.title, [candidate.title for candidate in nearby]
        )
        if semantic_scores is None or len(semantic_scores) != len(nearby):
            semantic_scores = [0.0] * len(nearby)
        matches: list[tuple[float, float, int, Article]] = []
        for candidate, lexical_score, semantic_score in zip(
            nearby, lexical_scores, semantic_scores, strict=True
        ):
            if (
                lexical_score < 0.72
                and semantic_score < self.settings.semantic_clustering_threshold
            ):
                continue
            published_score = (
                ensure_aware(candidate.published_at).timestamp()
                if candidate.published_at is not None
                else float("-inf")
            )
            matches.append(
                (
                    max(lexical_score, semantic_score),
                    published_score,
                    candidate.id,
                    candidate,
                )
            )
        if matches:
            return max(matches, key=lambda match: match[:3])[3].story_cluster_id
        return uuid4().hex

    @staticmethod
    def _source_health(
        session: Session,
        source: str,
        capability: str = "news",
        markets: list[str] | None = None,
        coverage: str = "partial",
    ) -> SourceHealth:
        health = session.scalar(select(SourceHealth).where(SourceHealth.source == source))
        if not health:
            health = SourceHealth(
                source=source,
                consecutive_failures=0,
                items_last_run=0,
                markets=[],
            )
            session.add(health)
        health.capability = capability
        health.markets = markets or []
        health.coverage = coverage
        return health

    @staticmethod
    def _in_failure_backoff(health: SourceHealth) -> bool:
        return bool(
            (health.consecutive_failures or 0) >= 3
            and health.last_attempt_at is not None
            and ensure_aware(health.last_attempt_at)
            > utc_now() - SOURCE_FAILURE_BACKOFF
        )

    @staticmethod
    def _upsert_security(session: Session, record: SecurityRecord) -> Security:
        security = session.scalar(
            select(Security).where(
                Security.market == record.market,
                Security.exchange == record.exchange,
                Security.symbol == record.symbol,
            )
        )
        if security is None:
            symbols = {record.symbol}
            if record.market == "HK" and (code := hk_stock_code(record.symbol)) is not None:
                symbols.update(f"{code:0{width}d}{suffix}" for width in range(1, 6)
                               for suffix in ("", ".HK"))
            symbol_matches = session.scalars(
                select(Security).where(
                    Security.market == record.market,
                    Security.symbol.in_(symbols),
                )
            ).all()
            security = symbol_matches[0] if len(symbol_matches) == 1 else None
        if security is None:
            security = Security(
                market=record.market,
                exchange=record.exchange,
                symbol=record.symbol,
                name=record.name,
            )
            session.add(security)
        security.name = record.name
        security.aliases = sorted(set([*(security.aliases or []), *record.aliases]))
        existing_provider_data = security.provider_data or {}
        is_research_asset = bool(existing_provider_data.get("research_asset"))
        security.industry = (
            security.industry if is_research_asset else record.industry or security.industry
        )
        security.business_summary = record.business_summary or security.business_summary
        if record.market_cap is not None:
            security.market_cap = record.market_cap
        security.currency = record.currency
        security.timezone = record.timezone
        security.calendar = record.calendar
        local_metadata = {
            key: existing_provider_data[key]
            for key in (
                "research_asset", "opportunity_group", "opportunity_scope",
                "official_ir_url", "ibkr_con_id", "sec_cik", "cik",
            )
            if key in existing_provider_data
        }
        security.provider_data = {**(record.provider_data or {}), **local_metadata}
        security.updated_at = utc_now()
        return security

    def _sync_security_master(self, session: Session, errors: list[str]) -> None:
        provider = self.master_factory(self.settings)
        if provider is None:
            return
        health = self._source_health(
            session, provider.name, "security_master", list(provider.markets), "broad"
        )
        if self._in_failure_backoff(health):
            return
        try:
            records = provider.fetch_securities()
            health.last_attempt_at = utc_now()
            for record in records:
                self._upsert_security(session, record)
            health.last_success_at = utc_now()
            market_errors = getattr(provider, "market_errors", {})
            health.last_error = (
                "; ".join(
                    f"{market}: {error}" for market, error in market_errors.items()
                )[:1000]
                or None
            )
            if market_errors:
                health.coverage = "partial"
            health.consecutive_failures = 0
            health.items_last_run = len(records)
            session.commit()
        except Exception as exc:
            session.rollback()
            health = self._source_health(
                session, provider.name, "security_master", list(provider.markets), "broad"
            )
            health.last_attempt_at = utc_now()
            message = f"{provider.name}: {type(exc).__name__}: {exc}"[:1000]
            errors.append(message)
            health.last_error = message
            health.consecutive_failures = (health.consecutive_failures or 0) + 1
            health.items_last_run = 0
            session.commit()

    @staticmethod
    def _existing_article(session: Session, item: NormalizedArticle) -> Article | None:
        article = session.scalar(select(Article).where(Article.fingerprint == item.fingerprint))
        if article is not None:
            return article
        if item.source == BLS_EMPLOYMENT_SOURCE and item.fingerprint_hint.startswith(
            "bls-employment:"
        ):
            # Earlier fingerprints included the numeric vintage of the monthly release.
            raw = item.raw_data
            article = session.scalar(select(Article).where(
                Article.source == item.source,
                Article.raw_data["reference_year"].as_integer() == raw["reference_year"],
                Article.raw_data["reference_month"].as_integer() == raw["reference_month"],
            ).order_by(Article.fetched_at.desc(), Article.id.desc()).limit(1))
        elif not (item.url or item.fingerprint_hint):
            # Old Tushare rows labelled the provider's wall clock as UTC.
            old_time = item.published_at
            if item.source.startswith("Tushare:") and item.raw_data.get("datetime"):
                old_time = parse_datetime(item.raw_data["datetime"])
            old_key = legacy_fallback_fingerprint(item.source, item.title, old_time)
            legacy = session.scalar(select(Article).where(Article.fingerprint == old_key))
            if legacy is not None and (
                article_fingerprint(legacy.source, legacy.title, legacy.published_at, "",
                                    summary=legacy.summary)
                == article_fingerprint(item.source, item.title, old_time, "", summary=item.summary)
                and (not item.provider_record_id or legacy.raw_data == item.raw_data)
            ):
                article = legacy
        if article is not None:
            article.fingerprint = item.fingerprint
        return article

    def _persist_article(
        self, session: Session, item: NormalizedArticle
    ) -> tuple[bool, int | None]:
        article = self._existing_article(session, item)
        created = article is None
        article_changed = False
        if article is not None:
            old_hints = article.raw_data.get("issuer_hints", [])
            hints = [*old_hints, *(hint for hint in item.raw_data.get("issuer_hints", [])
                                   if hint not in old_hints)]
            title = item.title or article.title
            summary = item.summary or article.summary
            source_changed = bool(item.source and item.source != article.source)
            published_changed = item.published_at is not None and (
                article.published_at is None
                or ensure_aware(item.published_at) != ensure_aware(article.published_at)
            )
            url_changed = bool(
                item.url and normalize_url(item.url) != normalize_url(article.canonical_url)
            )
            article_changed = bool(
                not same_news_text(title, article.title)
                or not same_news_text(summary, article.summary)
                or source_changed or published_changed or url_changed or hints != old_hints
            )
            if item.source == BLS_EMPLOYMENT_SOURCE:
                article_changed = any(
                    article.raw_data.get(key) != item.raw_data.get(key) for key in (
                        "payroll_level_thousands", "payroll_change_thousands",
                        "unemployment_rate", "revisions",
                    )
                )
            # Cosmetic edits must not change the raw-evidence fingerprint of a manual review.
            if article_changed:
                article.title = title
                article.summary = summary
                article.source = item.source or article.source
                article.published_at = (
                    None if item.source == BLS_EMPLOYMENT_SOURCE
                    else item.published_at or article.published_at
                )
                if item.fetched_at is not None:
                    article.fetched_at = item.fetched_at
                if url_changed:
                    article.canonical_url = item.url
                article.raw_data = {**item.raw_data, **({"issuer_hints": hints} if hints else {})}
        if article is None:
            article = Article(
                fingerprint=item.fingerprint,
                canonical_url=item.url,
                source=item.source,
                title=item.title,
                summary=item.summary,
                published_at=item.published_at,
                fetched_at=item.fetched_at or utc_now(),
                story_cluster_id=self._cluster_id(session, item),
                raw_data=item.raw_data,
            )
            session.add(article)
            session.flush()
        event = session.scalar(
            select(Event).where(Event.event_key == article.story_cluster_id)
        )
        event_created = event is None
        if event is None:
            event = Event(
                event_key=article.story_cluster_id,
                status="pending",
                title=article.title,
                summary=article.summary,
                occurred_at=article.published_at,
            )
            session.add(event)
            session.flush()
        link = session.scalar(
            select(EventArticle).where(
                EventArticle.event_id == event.id, EventArticle.article_id == article.id
            )
        )
        if link is None:
            repeated = not event_created and not event.fact_time_verified and any(
                is_repeat_report(article, previous)
                for previous in session.scalars(
                    select(Article).join(EventArticle).where(EventArticle.event_id == event.id)
                )
            )
            session.add(EventArticle(event_id=event.id, article_id=article.id))
            should_queue = not event_created and not repeated and event.status in {
                "complete", "partial", "error", "unavailable",
            }
            if should_queue:
                invalidate_event_analysis(session, [event.id], "事件新增报道")
            elif not event_created and not repeated:
                initial_analysis = event.status == "pending"
                invalidate_event_analysis(session, [event.id], "事件证据已变化")
                if initial_analysis:
                    event.status = "pending"
                    event.analysis_stale = False
                    event.analysis_stale_reason = None
            elif repeated:
                session.expire(event, ["article_links"])
        else:
            should_queue = False
            if article_changed:
                initial_analysis = event.status == "pending"
                invalidate_event_analysis(session, [event.id], "原报道正文已修订")
                if initial_analysis:
                    event.status = "pending"
                    event.analysis_stale = False
                    event.analysis_stale_reason = None
        return created, event.id if event_created or should_queue else None

    def execute_run(self, run_id: int, *, finalize: bool = True) -> None:
        with self.session_factory() as session:
            run = session.get(IngestionRun, run_id)
            if run is None:
                return
            run.status = "running"
            run.started_at = utc_now()
            session.commit()
            errors: list[str] = []
            self._sync_security_master(session, errors)
            tracked = session.scalars(
                select(Security)
                .join(Watchlist, Watchlist.security_id == Security.id)
                .where(Watchlist.active.is_(True), Security.active.is_(True))
                .order_by(Security.market, Security.symbol)
            ).all()
            research_assets = session.scalars(
                select(Security).where(
                    Security.active.is_(True),
                    Security.market == "US",
                    Security.symbol.in_(OPPORTUNITY_ASSET_SYMBOLS),
                )
            ).all()
            tracked = list({item.id: item for item in [*tracked, *research_assets]}.values())
            seen = new = 0
            sources_succeeded = sources_failed = sources_skipped = 0
            queued_events: set[int] = set()
            for source in self.source_factory(list(tracked), self.settings):
                health = self._source_health(
                    session,
                    source.name,
                    "news",
                    list(getattr(source, "markets", ())),
                    getattr(source, "coverage", "partial"),
                )
                if self._in_failure_backoff(health):
                    sources_skipped += 1
                    continue
                try:
                    result = source.fetch()
                    source_seen = source_new = 0
                    source_queued: set[int] = set()
                    health.last_attempt_at = utc_now()
                    health.last_success_at = utc_now()
                    health.last_error = None
                    health.consecutive_failures = 0
                    health.items_last_run = len(result.articles)
                    for item in result.articles:
                        source_seen += 1
                        was_new, queued_event_id = self._persist_article(session, item)
                        source_new += int(was_new)
                        if queued_event_id is not None:
                            source_queued.add(queued_event_id)
                    session.commit()
                    seen += source_seen
                    new += source_new
                    queued_events.update(source_queued)
                    sources_succeeded += 1
                except Exception as exc:
                    sources_failed += 1
                    session.rollback()
                    health = self._source_health(
                        session, source.name, "news", list(getattr(source, "markets", ())),
                        getattr(source, "coverage", "partial"),
                    )
                    health.last_attempt_at = utc_now()
                    message = f"{source.name}: {type(exc).__name__}: {exc}"[:1000]
                    errors.append(message)
                    health.last_error = message
                    health.consecutive_failures = (health.consecutive_failures or 0) + 1
                    health.items_last_run = 0
                    session.commit()
            run.articles_seen = seen
            run.articles_new = new
            run.analyses_created = len(queued_events)
            run.errors = errors
            run.summary = {
                **(run.summary or {}), "sources_succeeded": sources_succeeded,
                "sources_failed": sources_failed, "sources_skipped": sources_skipped,
            }
            run.status = ("partial" if errors else "complete") if finalize else "running"
            run.completed_at = utc_now() if finalize else None
            session.commit()
