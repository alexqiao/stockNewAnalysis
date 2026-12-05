from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import event as sql_events
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.models import (
    Article,
    Event,
    EventArticle,
    EventSecurityImpact,
    Security,
    Watchlist,
)
from trade_news_analysis.services.analysis import EventAnalyzer, pending_analysis_predicate
from trade_news_analysis.services.analysis_window import (
    RECENT_NEWS_DAYS,
    batch_news_window,
    event_news_window,
    recent_news_predicate,
)

NOW = datetime(2026, 10, 22, 12, tzinfo=UTC)


def add_event(
    session: Session, key: str, dates: list[datetime | None], *,
    eligible: bool = True, status: str = "pending", stale: bool = False,
) -> Event:
    record = Event(event_key=key, title=key, status=status, analysis_stale=stale,
                   occurred_at=NOW - timedelta(days=40),
                   first_disclosed_at=NOW - timedelta(days=40),
                   created_at=NOW, updated_at=NOW)
    session.add(record)
    session.flush()
    for index, timestamp in enumerate(dates):
        article = Article(fingerprint=f"{key}-{index}", canonical_url="https://example.com/news",
                          source="Wire", title="News", summary="not needed by the window query",
                          story_cluster_id=key, published_at=timestamp, fetched_at=NOW,
                          analysis_eligible=eligible)
        session.add(article)
        session.flush()
        session.add(EventArticle(event_id=record.id, article_id=article.id))
    session.commit()
    return record


@pytest.mark.parametrize(("dates", "eligible", "reason"), [
    ([NOW - timedelta(days=7)], True, "recent"),
    ([NOW], True, "recent"),
    ([NOW - timedelta(days=7, microseconds=1)], True, "outside_recent_window"),
    ([NOW + timedelta(microseconds=1)], True, "future_news_time"),
    ([None], True, "missing_news_time"),
    ([NOW], False, "no_eligible_source"),
    ([], True, "no_eligible_source"),
    ([NOW - timedelta(days=40), NOW - timedelta(hours=1)], True, "recent"),
    ([NOW - timedelta(days=40), NOW + timedelta(days=1)], True, "outside_recent_window"),
])
def test_loaded_batch_and_sql_window_agree(
    session: Session, dates: list[datetime | None], eligible: bool, reason: str,
) -> None:
    record = add_event(session, "window", dates, eligible=eligible)
    loaded = event_news_window(record, NOW)
    assert RECENT_NEWS_DAYS == 7
    assert loaded["reason"] == reason
    assert loaded["eligible"] is (reason == "recent")
    assert loaded["window_start"] == (NOW - timedelta(days=7)).isoformat()
    assert loaded["window_end"] == NOW.isoformat()
    assert batch_news_window(session, [record.id], NOW) == {record.id: loaded}
    selected = list(session.scalars(select(Event.id).where(recent_news_predicate(NOW))))
    assert selected == ([record.id] if loaded["eligible"] else [])
    assert record.created_at.replace(tzinfo=UTC) == NOW
    assert record.first_disclosed_at.replace(tzinfo=UTC) == NOW - timedelta(days=40)


def test_batch_window_is_bounded_and_never_loads_article_bodies(session: Session) -> None:
    record = add_event(session, "bounded", [NOW])
    statements: list[str] = []

    def observed(_connection, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    sql_events.listen(session.get_bind(), "before_cursor_execute", observed)
    try:
        result = batch_news_window(session, [record.id, *range(10000, 10500)], NOW)
    finally:
        sql_events.remove(session.get_bind(), "before_cursor_execute", observed)
    assert len(result) == 501 and len(statements) == 2
    assert result[record.id]["eligible"]
    assert all("articles.summary" not in sql and "articles.raw_data" not in sql
               and "articles.title" not in sql for sql in statements)
    assert batch_news_window(session, [], NOW) == {}


def test_pending_predicate_includes_new_work_but_respects_retry_budget(session: Session) -> None:
    pending = add_event(session, "pending", [NOW])
    unavailable = add_event(session, "unavailable", [NOW], status="unavailable")
    stale = add_event(session, "stale", [NOW], status="stale", stale=True)
    retry = add_event(session, "retry", [NOW], status="error", stale=True)
    retry.analysis_attempts, retry.analysis_next_retry_at = 2, NOW - timedelta(minutes=1)
    terminal = add_event(session, "terminal", [NOW], status="error", stale=True)
    terminal.analysis_attempts, terminal.analysis_next_retry_at = 3, NOW - timedelta(minutes=1)
    stopped = add_event(session, "stopped", [NOW], status="partial", stale=True)
    stopped.analysis_attempts, stopped.analysis_next_retry_at = 1, None
    old = add_event(session, "old", [NOW - timedelta(days=8)], status="stale", stale=True)
    session.commit()
    configured = set(session.scalars(select(Event.id).where(pending_analysis_predicate(True, NOW))))
    assert configured == {pending.id, unavailable.id, stale.id, retry.id}
    assert {terminal.id, stopped.id, old.id}.isdisjoint(configured)
    assert list(session.scalars(select(Event.id).where(
        pending_analysis_predicate(False, NOW)
    ))) == [pending.id]
    retry.analysis_next_retry_at = NOW + timedelta(hours=1)
    session.commit()
    local_now = NOW.astimezone(timezone(timedelta(hours=8)))
    local_selected = set(session.scalars(select(Event.id).where(
        pending_analysis_predicate(True, local_now)
    )))
    assert local_selected == {pending.id, unavailable.id, stale.id}


def test_queue_priority_callbacks_and_exclusion_do_not_change_fact_dates(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pending = add_event(session, "first", [NOW])
    due = add_event(session, "due", [NOW], status="error")
    due.analysis_attempts, due.analysis_next_retry_at = 2, NOW - timedelta(minutes=1)
    stale = add_event(session, "review", [NOW], status="stale", stale=True)
    old = add_event(session, "old-review", [NOW - timedelta(days=8)], status="stale", stale=True)
    session.commit()
    analyzer = EventAnalyzer(settings, completion=lambda *_args: "unused")
    monkeypatch.setattr("trade_news_analysis.services.analysis.utc_now", lambda: NOW)
    attempts: list[tuple[int, bool]] = []
    callbacks: list[tuple[str, int]] = []

    def analyze(_session: Session, record: Event, *, retry: bool = False) -> Event:
        attempts.append((record.id, retry))
        return record

    monkeypatch.setattr(analyzer, "analyze_event", analyze)
    count = analyzer.analyze_pending(
        session, on_event_start=lambda item: callbacks.append(("start", item.id)),
        on_event_finish=lambda item: callbacks.append(("finish", item.id)),
    )
    assert count == 3
    assert attempts == [(stale.id, False), (due.id, True), (pending.id, False)]
    assert callbacks == [(stage, identity) for identity in [stale.id, due.id, pending.id]
                         for stage in ["start", "finish"]]
    assert old.id not in analyzer.last_processed_event_ids
    assert all(item.first_disclosed_at.replace(tzinfo=UTC) == NOW - timedelta(days=40)
               for item in [pending, due, stale, old])
    assert due.analysis_attempts == 2


def test_finish_callback_runs_when_analyzer_raises(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = add_event(session, "callback", [NOW])
    analyzer = EventAnalyzer(settings, completion=lambda *_args: "unused")
    monkeypatch.setattr("trade_news_analysis.services.analysis.utc_now", lambda: NOW)
    finished: list[int] = []

    def fail(*_args, **_kwargs):
        raise RuntimeError("isolated failure")

    monkeypatch.setattr(analyzer, "analyze_event", fail)
    with pytest.raises(RuntimeError, match="isolated failure"):
        analyzer.analyze_pending(session, on_event_finish=lambda item: finished.append(item.id))
    assert finished == [record.id]


def test_same_priority_prefers_active_watchlist_then_latest_news(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    apple = session.scalars(select(Security).where(Security.symbol == "AAPL")).one()
    session.query(Watchlist).filter(Watchlist.security_id != apple.id).update({"active": False})
    old = add_event(session, "unrelated", [NOW - timedelta(days=4)])
    named = add_event(session, "Apple 新订单", [NOW - timedelta(days=3)])
    symbol = add_event(session, "aapl 新公告", [NOW - timedelta(days=2)])
    linked = add_event(session, "发行人公告", [NOW - timedelta(days=1)])
    new = add_event(session, "MSFT 最新公告", [NOW])
    session.add(EventSecurityImpact(event_id=linked.id, security_id=apple.id, is_current=False))
    session.commit()
    analyzer = EventAnalyzer(settings, completion=lambda *_: "unused")
    monkeypatch.setattr("trade_news_analysis.services.analysis.utc_now", lambda: NOW)
    monkeypatch.setattr(analyzer, "analyze_event", lambda _, event, **kw: event)
    assert analyzer.analyze_pending(session) == 5
    assert analyzer.last_processed_event_ids == [linked.id, symbol.id, named.id, new.id, old.id]
