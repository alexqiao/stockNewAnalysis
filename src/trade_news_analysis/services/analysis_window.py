"""One publication-time window for automatic analysis and explicit recovery."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Literal, TypedDict

from sqlalchemy import Select, and_, case, func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from ..models import Article, Event, EventArticle, utc_now
from .normalization import BLS_EMPLOYMENT_SOURCE

RECENT_NEWS_DAYS = 7
NewsWindowReason = Literal[
    "recent", "outside_recent_window", "missing_news_time", "future_news_time",
    "no_eligible_source",
]


class NewsWindow(TypedDict):
    eligible: bool
    reason: NewsWindowReason
    published_at: str | None
    window_start: str
    window_end: str


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _bounds(now: datetime | None) -> tuple[datetime, datetime]:
    end = _utc(now or utc_now())
    return end - timedelta(days=RECENT_NEWS_DAYS), end


def _recent_articles(now: datetime | None) -> Select[tuple[int]]:
    start, end = _bounds(now)
    return select(EventArticle.event_id).join(Article).where(
        EventArticle.event_id == Event.id,
        Article.analysis_eligible.is_(True),
        Article.source != BLS_EMPLOYMENT_SOURCE,
        Article.published_at >= start,
        Article.published_at <= end,
    ).correlate(Event)


def recent_news_predicate(now: datetime | None = None) -> ColumnElement[bool]:
    return _recent_articles(now).exists()


def latest_recent_news_time(now: datetime) -> ColumnElement[datetime | None]:
    return _recent_articles(now).with_only_columns(func.max(Article.published_at)).scalar_subquery()


def _result(
    start: datetime, end: datetime, source_count: int,
    recent: datetime | None, past: datetime | None, future: datetime | None,
) -> NewsWindow:
    reason: NewsWindowReason
    if not source_count:
        reason, published = "no_eligible_source", None
    elif recent is not None:
        reason, published = "recent", recent
    elif past is not None:
        reason, published = "outside_recent_window", past
    elif future is not None:
        reason, published = "future_news_time", future
    else:
        reason, published = "missing_news_time", None
    return {"eligible": reason == "recent", "reason": reason,
            "published_at": _utc(published).isoformat() if published else None,
            "window_start": start.isoformat(), "window_end": end.isoformat()}


def event_news_window(event: Event, now: datetime | None = None) -> NewsWindow:
    """Use already loaded sources; never substitute collection or fact timestamps."""
    start, end = _bounds(now)
    articles = [link.article for link in event.article_links if link.article.analysis_eligible]
    # Legacy BLS sequence rows stored collection time in published_at.
    dates = [_utc(article.published_at) for article in articles
             if article.published_at and article.source != BLS_EMPLOYMENT_SOURCE]
    recent = max((value for value in dates if start <= value <= end), default=None)
    past = max((value for value in dates if value <= end), default=None)
    future = min((value for value in dates if value > end), default=None)
    return _result(start, end, len(articles), recent, past, future)


def batch_news_window(
    session: Session, event_ids: Iterable[int], now: datetime | None = None,
) -> dict[int, NewsWindow]:
    """Read only aggregate dates for the requested IDs, without article bodies."""
    start, end = _bounds(now)
    identifiers = sorted(set(event_ids))
    result = {identity: _result(start, end, 0, None, None, None) for identity in identifiers}
    published = case((Article.source != BLS_EMPLOYMENT_SOURCE, Article.published_at))
    for offset in range(0, len(identifiers), 500):
        rows = session.execute(select(
            EventArticle.event_id,
            func.count(Article.id),
            func.max(case((and_(published >= start, published <= end), published))),
            func.max(case((published <= end, published))),
            func.min(case((published > end, published))),
        ).join(Article).where(
            EventArticle.event_id.in_(identifiers[offset:offset + 500]),
            Article.analysis_eligible.is_(True),
        ).group_by(EventArticle.event_id))
        for identity, count, recent, past, future in rows:
            result[identity] = _result(start, end, count, recent, past, future)
    return result
