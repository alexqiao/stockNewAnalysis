"""Explicit recovery of relevant recent failures, without an unbounded retry loop."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, load_only, selectinload

from ..db import SessionFactory
from ..models import Article, Event, EventArticle, EventSecurityImpact, Security, Watchlist, utc_now
from ..recovery_models import AnalysisRecoveryBatch, AnalysisRecoveryItem
from .analysis import MAX_ANALYSIS_ATTEMPTS, EventAnalyzer, _transient_failure, pending_queue_order
from .analysis_window import (
    RECENT_NEWS_DAYS,
    batch_news_window,
    event_news_window,
    recent_news_predicate,
)
from .llm_budget import LLMBudgetError
from .market_research import quote_session_age

DEFAULT_RECOVERY_LIMIT = 20
MAX_RECOVERY_LIMIT = 100
ITEM_STATES = ("queued", "running", "completed", "failed", "skipped")
RecoveryMode = Literal["failed", "recent_stale", "recent_pending"]


class RecoveryConflictError(ValueError):
    pass


class RecoveryBusyError(RecoveryConflictError):
    pass


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _iso(value: datetime | None) -> str | None:
    return _utc(value).isoformat() if value else None


def _limit(value: int) -> int:
    if isinstance(value, bool) or not 1 <= value <= MAX_RECOVERY_LIMIT:
        raise ValueError("恢复数量必须介于 1 和 100，默认 20")
    return value


def _mode(value: str) -> RecoveryMode:
    if value not in {"failed", "recent_stale", "recent_pending"}:
        raise ValueError("恢复模式必须是 failed、recent_stale 或 recent_pending")
    return cast(RecoveryMode, value)


def _scope(mode: RecoveryMode, now: datetime) -> dict[str, Any]:
    return {"mode": mode, "lookback_days": RECENT_NEWS_DAYS,
            "window_start": _iso(now - timedelta(days=RECENT_NEWS_DAYS)),
            "window_end": _iso(now)}


def analyzer_available(analyzer: EventAnalyzer) -> bool:
    return analyzer.settings.llm_enabled and bool(
        analyzer.settings.llm_configured or getattr(analyzer, "_completion", None)
    )


def recovery_requires_model(session: Session, batch_id: int) -> bool:
    return session.scalar(select(AnalysisRecoveryItem.id).where(
        AnalysisRecoveryItem.batch_id == batch_id,
        AnalysisRecoveryItem.status == "queued",
    ).limit(1)) is not None


def _candidate(
    session: Session, event: Event, now: datetime, *, require_failure: bool = True,
    active_securities: Mapping[int, Security] | None = None,
    mode: RecoveryMode = "failed",
) -> tuple[dict[str, Any] | None, str | None]:
    failed = event.status in {"error", "partial", "unavailable"} or (
        event.analysis_stale and (bool(event.error) or any(
            impact.status == "error" for impact in event.impacts
        ))
    )
    if event.status == "excluded" or (mode == "failed" and require_failure and not failed):
        return None, "not_failed"
    if mode == "recent_stale" and require_failure and not event.analysis_stale:
        return None, "not_stale"
    if mode == "recent_pending" and require_failure and event.status != "pending":
        return None, "not_pending"
    news = event_news_window(event, now)
    if not news["eligible"]:
        return None, news["reason"]
    if active_securities is None:
        active_securities = _active_securities(session)
    securities = [active_securities[identifier]
                  for identifier in {impact.security_id for impact in event.impacts}
                  if identifier in active_securities]
    if mode == "failed" and not securities:
        return None, "no_active_watchlist_link"
    assert news["published_at"] is not None
    timestamp = datetime.fromisoformat(news["published_at"])
    ages = {security.id: quote_session_age(security.market, timestamp, now)
            for security in securities}
    return {
        "event_id": event.id, "expected_evidence_version": event.evidence_version or 0,
        "title": event.title, "status": event.status, "analysis_stale": event.analysis_stale,
        "occurred_at": _iso(timestamp), "news_published_at": news["published_at"],
        "analysis_attempts": event.analysis_attempts,
        "model": event.model, "error": event.error,
        "related_securities": [{"id": item.id, "symbol": item.symbol, "market": item.market,
                                "age_sessions": ages[item.id]} for item in securities],
    }, None


def _active_securities(session: Session) -> dict[int, Security]:
    return {security.id: security for security in session.scalars(select(Security).join(
        Watchlist,
    ).where(Watchlist.active.is_(True), Security.active.is_(True)).options(
        load_only(Security.id, Security.market, Security.symbol),
    ))}


def preview_analysis_recovery(
    session: Session, limit: int = DEFAULT_RECOVERY_LIMIT, *, now: datetime | None = None,
    mode: RecoveryMode = "failed",
) -> dict[str, Any]:
    limit, timestamp = _limit(limit), _utc(now or utc_now())
    mode = _mode(mode)
    candidates, exclusions = [], Counter[str]()
    with session.no_autoflush:
        active = _active_securities(session)
        failed = or_(
            Event.status.in_(["error", "partial", "unavailable"]),
            Event.analysis_stale.is_(True) & or_(
                (Event.error.is_not(None) & (Event.error != "")),
                Event.impacts.any(EventSecurityImpact.status == "error"),
            ),
        )
        link_count = select(func.count(func.distinct(EventSecurityImpact.security_id))).where(
            EventSecurityImpact.event_id == Event.id,
            EventSecurityImpact.security_id.in_(active),
        ).correlate(Event).scalar_subquery()
        condition = {"failed": failed, "recent_stale": Event.analysis_stale.is_(True),
                     "recent_pending": Event.status == "pending"}[mode]
        rows = session.execute(select(Event.id, link_count).where(
            condition, Event.status != "excluded",
        )).all()
        news = batch_news_window(session, (identifier for identifier, _ in rows), timestamp)
        eligible = []
        for identifier, links in rows:
            if not news[identifier]["eligible"]:
                exclusions[news[identifier]["reason"]] += 1
            elif mode == "failed" and not links:
                exclusions["no_active_watchlist_link"] += 1
            else:
                eligible.append((links, news[identifier]["published_at"] or "", identifier))
        eligible.sort(reverse=True)
        eligible_ids = [identifier for _, _, identifier in eligible[:limit]]
        events = session.scalars(select(Event).where(Event.id.in_(eligible_ids)).options(
            load_only(Event.id, Event.title, Event.status, Event.error, Event.model,
                      Event.analysis_stale, Event.analysis_attempts, Event.evidence_version,
                      Event.first_disclosed_at, Event.occurred_at),
            selectinload(Event.article_links).selectinload(EventArticle.article).load_only(
                Article.analysis_eligible, Article.published_at, Article.source,
            ),
            selectinload(Event.impacts).load_only(EventSecurityImpact.security_id,
                                                 EventSecurityImpact.status),
        ))
        for event in events:
            candidate, reason = _candidate(session, event, timestamp, active_securities=active,
                                           mode=mode)
            if candidate:
                candidates.append(candidate)
            elif reason:
                exclusions[reason] += 1
    candidates.sort(key=lambda item: (len(item["related_securities"]), item["occurred_at"],
                                      item["event_id"]), reverse=True)
    return {"candidates": candidates, "total_eligible": len(eligible), "limit": limit,
            **_scope(mode, timestamp), "attempt_limit": MAX_ANALYSIS_ATTEMPTS,
            "exclusions": dict(exclusions)}


def _audit(event: Event) -> dict[str, Any]:
    return {
        "status": event.status, "error": event.error, "model": event.model,
        "raw_response": event.raw_response, "analysis_attempts": event.analysis_attempts,
        "analysis_stage": event.analysis_stage,
        "analysis_next_retry_at": _iso(event.analysis_next_retry_at),
        "analysis_stale": event.analysis_stale,
        "analysis_stale_reason": event.analysis_stale_reason,
        "evidence_version": event.evidence_version,
        "analyzed_evidence_version": event.analyzed_evidence_version,
        "impacts": [{"id": impact.id, "security_id": impact.security_id,
                     "status": impact.status, "error": impact.error, "model": impact.model,
                     "retryable": impact.retryable, "is_current": impact.is_current}
                    for impact in event.impacts],
    }


def _items(session: Session, batch_id: int) -> list[AnalysisRecoveryItem]:
    return list(session.scalars(select(AnalysisRecoveryItem).where(
        AnalysisRecoveryItem.batch_id == batch_id,
    ).order_by(AnalysisRecoveryItem.id)))


def _update_counts(session: Session, batch: AnalysisRecoveryBatch) -> None:
    counts = Counter(item.status for item in _items(session, batch.id))
    batch.counts = {**(batch.counts or {}), **{state: counts[state] for state in ITEM_STATES},
                    "refresh_pending": bool((batch.counts or {}).get("refresh_pending"))}
    batch.counts["total"] = sum(counts.values())


def create_analysis_recovery(
    session: Session, selections: list[dict[str, int]] | None, *, idempotency_key: str,
    max_events: int = DEFAULT_RECOVERY_LIMIT,
    mode: RecoveryMode = "failed",
) -> AnalysisRecoveryBatch:
    max_events = _limit(max_events)
    mode = _mode(mode)
    if not idempotency_key.strip() or len(idempotency_key) > 64:
        raise ValueError("idempotency_key 必须是 1–64 个字符")
    if selections is None and mode != "recent_pending":
        raise ValueError("请选择预览中的事件")
    if selections is not None and not 1 <= len(selections) <= max_events:
        raise ValueError(f"请选择 1–{max_events} 个预览中的事件")
    normalized = sorted((int(item["event_id"]), int(item["expected_evidence_version"]))
                        for item in selections or [])
    if len({item[0] for item in normalized}) != len(normalized):
        raise ValueError("恢复事件不能重复")
    # A retry of one-click recovery must find the original batch even if the queue has moved.
    identity = [normalized if selections is not None else None, max_events, mode]
    request_hash = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    existing = session.scalar(select(AnalysisRecoveryBatch).where(
        AnalysisRecoveryBatch.idempotency_key == idempotency_key,
    ))
    if existing:
        legacy_hash = hashlib.sha256(json.dumps([normalized, max_events]).encode()).hexdigest()
        legacy_replay = mode == "failed" and "mode" not in (existing.counts or {}) and (
            existing.request_hash == legacy_hash
        )
        if existing.request_hash != request_hash and not legacy_replay:
            raise RecoveryConflictError("幂等标识已用于不同的恢复请求")
        return existing
    if session.scalar(select(AnalysisRecoveryBatch.id).where(
        AnalysisRecoveryBatch.active_slot == 1,
    )):
        raise RecoveryBusyError("已有持久化恢复批次等待或正在执行，请先查看该批次")
    timestamp = _utc(utc_now())
    if selections is None:
        normalized = list(session.execute(select(Event.id, Event.evidence_version).where(
            Event.status == "pending", recent_news_predicate(timestamp),
        ).order_by(*pending_queue_order(session, timestamp)).limit(max_events)).tuples())
        if not normalized:
            raise RecoveryConflictError("当前窗口没有待分析事件")
    active = _active_securities(session)
    selected: list[tuple[Event, dict[str, Any]]] = []
    for event_id, version in normalized:
        event = session.get(Event, event_id)
        if event is None or event.evidence_version != version:
            raise RecoveryConflictError(f"事件 {event_id} 的证据版本已变化，请重新预览")
        candidate, reason = _candidate(session, event, timestamp, mode=mode,
                                       active_securities=active)
        if not candidate:
            raise RecoveryConflictError(f"事件 {event_id} 不再符合恢复条件：{reason}")
        selected.append((event, candidate))
    selected.sort(key=lambda pair: (len(pair[1]["related_securities"]), pair[1]["occurred_at"],
                                    pair[0].id), reverse=True)
    batch = AnalysisRecoveryBatch(idempotency_key=idempotency_key, request_hash=request_hash,
                                  active_slot=1, status="queued", max_events=max_events,
                                  counts=_scope(mode, timestamp),
                                  attempt_limit=MAX_ANALYSIS_ATTEMPTS)
    try:
        with session.begin_nested():
            session.add(batch)
            session.flush()
            for event, _candidate_data in selected:
                session.add(AnalysisRecoveryItem(
                    batch_id=batch.id, event_id=event.id,
                    expected_evidence_version=event.evidence_version, status="queued",
                    attempts=0, original_state=_audit(event), attempt_history=[],
                ))
            session.flush()
            _update_counts(session, batch)
    except IntegrityError as exc:
        existing = session.scalar(select(AnalysisRecoveryBatch).where(
            AnalysisRecoveryBatch.idempotency_key == idempotency_key,
        ))
        if existing and existing.request_hash == request_hash:
            return existing
        raise RecoveryBusyError("恢复请求已被另一请求提交，请刷新批次状态") from exc
    return batch


def recovery_batch_payload(session: Session, batch: AnalysisRecoveryBatch) -> dict[str, Any]:
    items = _items(session, batch.id)
    counts = Counter(item.status for item in items)
    return {
        "id": batch.id, "status": batch.status, "idempotency_key": batch.idempotency_key,
        "max_events": batch.max_events, "attempt_limit": batch.attempt_limit,
        **{key: (batch.counts or {}).get(key, "failed" if key == "mode" else None)
           for key in ("mode", "window_start", "window_end", "lookback_days")},
        "refresh_pending": bool((batch.counts or {}).get("refresh_pending")),
        "counts": {**{state: counts[state] for state in ITEM_STATES}, "total": len(items)},
        "error": batch.error, "created_at": _iso(batch.created_at),
        "started_at": _iso(batch.started_at), "completed_at": _iso(batch.completed_at),
        "items": [{"id": item.id, "event_id": item.event_id,
                   "expected_evidence_version": item.expected_evidence_version,
                   "status": item.status, "attempts": item.attempts,
                   "retryable": item.retryable, "last_error": item.last_error,
                   "skip_reason": item.skip_reason,
                   "original_state": {key: value for key, value in item.original_state.items()
                                      if key != "raw_response"},
                   "attempt_history": item.attempt_history} for item in items],
    }


def recover_interrupted_recoveries(session: Session) -> None:
    for batch in session.scalars(select(AnalysisRecoveryBatch).where(
        AnalysisRecoveryBatch.status == "running",
    )):
        items = _items(session, batch.id)
        # Older workers could commit an item before persisting the refresh marker.
        if any(item.attempts > 0 for item in items):
            batch.counts = {**batch.counts, "refresh_pending": True}
        for item in items:
            if item.status == "running":
                item.status = "failed"
                item.last_error = "服务重启中断，已消耗的尝试次数保留"
                item.retryable = item.attempts < batch.attempt_limit
                item.completed_at = utc_now()
                item.attempt_history = [*item.attempt_history, {
                    "attempt": item.attempts, "status": "interrupted", "at": _iso(utc_now()),
                }]
                event = session.get(Event, item.event_id)
                if event is not None:
                    event.analysis_next_retry_at = None
        batch.status, batch.active_slot = "interrupted", None
        batch.error = "服务重启中断；可在剩余预算内恢复本批次"
        batch.completed_at = utc_now()
        _update_counts(session, batch)


def resume_analysis_recovery(session: Session, batch_id: int) -> AnalysisRecoveryBatch:
    batch = session.get(AnalysisRecoveryBatch, batch_id)
    if batch is None:
        raise LookupError("恢复批次不存在")
    if batch.status in {"queued", "pending_model", "running"}:
        return batch
    refresh_pending = bool((batch.counts or {}).get("refresh_pending"))
    if batch.status != "interrupted" and not refresh_pending:
        raise RecoveryConflictError("只有中断批次可以续跑；其他终态须重新预览")
    if session.scalar(select(AnalysisRecoveryBatch.id).where(
        AnalysisRecoveryBatch.active_slot == 1,
    )):
        raise RecoveryBusyError("已有活动恢复批次")
    for item in _items(session, batch.id):
        if (batch.status == "interrupted" and item.status == "failed"
                and item.retryable and item.attempts < batch.attempt_limit):
            item.status, item.completed_at = "queued", None
    if not any(item.status == "queued" for item in _items(session, batch.id)) and not (
        batch.counts or {}
    ).get("refresh_pending"):
        raise RecoveryConflictError("该批次没有剩余恢复预算")
    batch.status, batch.active_slot = "queued", 1
    batch.error, batch.completed_at = None, None
    _update_counts(session, batch)
    return batch


def _run_item(
    session: Session, analyzer: EventAnalyzer, batch: AnalysisRecoveryBatch,
    item: AnalysisRecoveryItem,
) -> None:
    while item.attempts < batch.attempt_limit:
        session.expire_all()
        event = session.get(Event, item.event_id)
        if event is None or event.evidence_version != item.expected_evidence_version:
            item.status, item.skip_reason = "skipped", "evidence_version_changed"
            break
        candidate, reason = _candidate(session, event, _utc(utc_now()),
                                       require_failure=item.attempts == 0,
                                       mode=_mode((batch.counts or {}).get("mode", "failed")))
        if not candidate:
            item.status, item.skip_reason = "skipped", reason
            break
        previous = (item.attempt_history or [{}])[-1]
        reuse_partial = previous.get("status") == "failed" and previous.get("retryable") is True
        saved_event_attempts = event.analysis_attempts
        saved_item_attempts = item.attempts
        saved_history = list(item.attempt_history)
        saved_started_at = item.started_at
        if not reuse_partial:
            event.analysis_attempts = 0
        event.analysis_next_retry_at = None
        item.attempts += 1
        item.status, item.started_at = "running", utc_now()
        item.attempt_history = [*item.attempt_history, {
            "attempt": item.attempts, "status": "started", "at": _iso(item.started_at),
        }]
        # Persist the refresh obligation before model analysis can commit any effects.
        batch.counts = {**batch.counts, "refresh_pending": True}
        _update_counts(session, batch)
        session.commit()
        retryable = False
        try:
            analyzer.analyze_event(session, event, retry=reuse_partial)
            retryable = bool(event.analysis_next_retry_at)
            error = event.error
        except LLMBudgetError as exc:
            session.rollback()
            session.refresh(event)
            if event.evidence_version == item.expected_evidence_version:
                event.analysis_attempts = saved_event_attempts
            item.attempts = saved_item_attempts
            item.attempt_history = saved_history
            item.status, item.started_at = "queued", saved_started_at
            item.completed_at = None
            item.last_error = str(exc)[:2000]
            _update_counts(session, batch)
            session.commit()
            raise
        except Exception as exc:
            session.rollback()
            error = f"{type(exc).__name__}: {exc}"[:2000]
            retryable = _transient_failure(exc)
        session.refresh(event)
        if event.evidence_version != item.expected_evidence_version:
            item.status, item.skip_reason = "skipped", "evidence_version_changed"
            retryable = False
        elif event.status == "complete" and not event.analysis_stale and (
            event.analyzed_evidence_version == item.expected_evidence_version
        ):
            item.status, error = "completed", None
            retryable = False
        elif event.status == "excluded":
            item.status, item.skip_reason = "skipped", "no_eligible_source"
            retryable = False
        else:
            item.status = "failed"
        item.last_error = error
        item.retryable = retryable and item.attempts < batch.attempt_limit
        item.attempt_history = [*item.attempt_history, {
            "attempt": item.attempts, "status": item.status, "at": _iso(utc_now()),
            "error": error, "model": event.model, "retryable": item.retryable,
            "analysis_attempts": event.analysis_attempts,
        }]
        # The batch owns this bounded retry budget; normal retries must not add attempts.
        if event.evidence_version == item.expected_evidence_version:
            event.analysis_next_retry_at = None
        _update_counts(session, batch)
        session.commit()
        if not item.retryable:
            break
        # All attempt writes have committed before yielding between model calls.
        _retry_backoff(item.attempts)
    item.completed_at = utc_now()
    _update_counts(session, batch)
    session.commit()


def _retry_backoff(attempts: int) -> None:
    time.sleep((1, 5)[min(max(attempts - 1, 0), 1)])


def run_analysis_recovery(
    session_factory: SessionFactory, analyzer: EventAnalyzer, batch_id: int,
    after_analysis: Callable[[Session], None] | None = None,
) -> None:
    with session_factory() as session:
        batch = session.get(AnalysisRecoveryBatch, batch_id)
        if batch is None or batch.status not in {"queued", "pending_model"}:
            return
        if recovery_requires_model(session, batch_id) and not analyzer_available(analyzer):
            batch.status = "pending_model"
            batch.error = (
                "模型调用已暂停，批次已保存" if not analyzer.settings.llm_enabled
                else "LLM 未配置，批次已保存，配置后可继续"
            )
            session.commit()
            return
        claimed = session.scalar(update(AnalysisRecoveryBatch).where(
            AnalysisRecoveryBatch.id == batch_id,
            AnalysisRecoveryBatch.status.in_(["queued", "pending_model"]),
        ).values(status="running", started_at=utc_now(), error=None).returning(
            AnalysisRecoveryBatch.id,
        ))
        session.commit()
        if claimed is None:
            return
        try:
            for item in _items(session, batch_id):
                if item.status == "queued":
                    _run_item(session, analyzer, batch, item)
            if after_analysis and (batch.counts or {}).get("refresh_pending"):
                after_analysis(session)
                batch.counts = {**batch.counts, "refresh_pending": False}
            batch.status = "failed" if any(item.status == "failed" for item in _items(
                session, batch_id,
            )) else "completed"
        except LLMBudgetError as exc:
            session.rollback()
            session.refresh(batch)
            batch.status, batch.error = "pending_model", str(exc)[:2000]
            _update_counts(session, batch)
            session.commit()
            return
        except Exception as exc:
            session.rollback()
            session.refresh(batch)
            batch.status = "interrupted"
            batch.error = f"{type(exc).__name__}: {exc}"[:2000]
            for item in _items(session, batch_id):
                if item.status == "running":
                    item.status, item.last_error = "failed", batch.error
                    item.retryable = item.attempts < batch.attempt_limit
        batch.active_slot, batch.completed_at = None, utc_now()
        _update_counts(session, batch)
        session.commit()
