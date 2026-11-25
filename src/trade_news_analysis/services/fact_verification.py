"""Local disclosure evidence, explicit confirmation, and narrowly scoped reuse."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import case, func, or_, select, update
from sqlalchemy.orm import Session, selectinload

from ..decision_models import EventTimingRevision
from ..models import Article, Event, EventArticle, EventSecurityImpact, Security, Watchlist
from ..research_data_models import ResearchDisclosure
from ..schemas import EventPayload
from .analysis_versions import invalidate_event_analysis
from .research_data import OFFICIAL_HOSTS

RULE_VERSION = "local-first-disclosure-v1"


class FactTimingConflict(ValueError):
    """The reviewed evidence no longer matches the current event."""


def _stored(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _iso(value: datetime | None) -> str | None:
    return _stored(value).isoformat() if value else None


def _datetime(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(UTC)


def _url(value: str) -> str:
    try:
        parsed = urlsplit(value.strip())
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        return urlunsplit(("https", parsed.netloc.lower(), parsed.path, parsed.query, ""))
    except ValueError:
        raise ValueError("请填写可追溯的 HTTPS 原始披露链接") from None


def _official(value: str) -> bool:
    try:
        return urlsplit(_url(value)).hostname in OFFICIAL_HOSTS
    except ValueError:
        return False


def _text(value: str) -> str:
    return " ".join(value.split())


def _fingerprint(event: Event) -> str:
    values = [{
        "id": link.article.id, "url": link.article.canonical_url,
        "original_source_url": link.article.original_source_url,
        "source": link.article.source, "title": link.article.title,
        "summary": link.article.summary, "published_at": _iso(link.article.published_at),
        "eligible": link.article.analysis_eligible, "raw_data": link.article.raw_data,
    } for link in sorted(event.article_links, key=lambda row: row.article_id)]
    return hashlib.sha256(json.dumps(
        values, ensure_ascii=False, sort_keys=True, default=str,
    ).encode()).hexdigest()


def _fact_identity(source_url: str, document_id: str, quote: str, period: str | None) -> str:
    return hashlib.sha256(json.dumps(
        [source_url, document_id, _text(quote), period], ensure_ascii=False,
    ).encode()).hexdigest()


def _discovery(raw: Any) -> EventPayload | None:
    if not isinstance(raw, str):
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return EventPayload.model_validate_json(raw[start:end + 1])
    except ValueError:
        return None


def _latest_revision(session: Session, event_id: int) -> EventTimingRevision | None:
    return session.scalar(select(EventTimingRevision).where(
        EventTimingRevision.event_id == event_id,
    ).order_by(EventTimingRevision.id.desc()).limit(1))


def _manual_revision_current(event: Event, revision: EventTimingRevision | None) -> bool:
    if revision is None or not event.fact_time_verified or not event.first_disclosed_at:
        return False
    payload = revision.payload
    # Legacy confirmations remain visible but lack a captured evidence identity for reuse.
    return (
        payload.get("actor") == "manual"
        and payload.get("input_fingerprint") == _fingerprint(event)
        and payload.get("evidence_version_after") == event.evidence_version
        and payload.get("fact_text") == _text(event.observed_demand)
        and payload.get("financial_period") == event.financial_period
        and payload.get("source_url") == event.fact_source_url
        and _datetime(payload.get("first_disclosed_at")) == _stored(event.first_disclosed_at)
        and event.status != "excluded" and event.demand_status != "narrative_only"
    )


def _article_candidate(article: Article) -> dict[str, Any]:
    raw = article.raw_data or {}
    source_url = article.original_source_url or article.canonical_url
    official = _official(article.canonical_url) and _official(source_url)
    period = str(raw.get("reportDate") or "").strip() or None
    document_id = str(raw.get("accessionNumber") or raw.get("id") or "").strip()
    published = _datetime(raw.get("acceptanceDateTime")) if official else None
    gaps = ["文档发布时间不等于事实首次披露；请核对原文是否重述旧事实"]
    basis = "document_publication_only" if official else "report_publication_only"
    if official and raw.get("reference_year") and raw.get("reference_month"):
        try:
            year, month = int(raw["reference_year"]), int(raw["reference_month"])
            if 1900 <= year <= 2200 and 1 <= month <= 12:
                period = f"{year:04d}-{month:02d}"
        except (TypeError, ValueError):
            pass
        published = None
        basis = "observation_time_only"
        gaps = ["BLS 序列采集时间不是首次发布时间；须核对该月份的原始发布与修订"]
    elif official and published is None and raw.get("published"):
        # RSS publication may prefill a document time, never prove a fact's first release.
        published = _stored(article.published_at) if article.published_at else None
    if not official:
        gaps = ["媒体或转述时间不能证明事实首次披露；请核对所引原文"]
    if published is None:
        gaps.append("缺少可辨识的原始文档发布时间")
    if not period:
        gaps.append("核对事实所属期间；非财务事件可注明不适用")
    return {
        "source_kind": "article", "source_id": article.id,
        "source_url": source_url, "source_quote": article.summary[:3000],
        "document_id": document_id[:160], "financial_period": period,
        "first_disclosed_at": _iso(published), "document_published_at": _iso(published),
        "reported_at": _iso(article.published_at), "available_at": _iso(article.fetched_at),
        "official": official, "can_auto_verify": False, "time_basis": basis,
        "gaps": gaps, "inherited_from_event_id": None, "inherited_revision_id": None,
    }


def _disclosure_candidates(
    session: Session, event: Event, candidates: list[dict[str, Any]], now: datetime,
) -> list[dict[str, Any]]:
    urls = {item["source_url"] for item in candidates}
    accessions = {item["document_id"] for item in candidates
                  if re.fullmatch(r"\d{10}-\d{2}-\d{6}", item["document_id"])}
    if not urls and not accessions:
        return []
    rows = session.scalars(select(ResearchDisclosure).where(
        or_(ResearchDisclosure.source_url.in_(urls), ResearchDisclosure.accession.in_(accessions)),
        ResearchDisclosure.observed_at <= now, ResearchDisclosure.available_at <= now,
    ).order_by(ResearchDisclosure.id.desc()).limit(12)).all()
    return [{
        "source_kind": "research_disclosure", "source_id": row.id,
        "source_url": row.source_url, "source_quote": row.excerpt[:3000],
        "document_id": row.accession, "financial_period": event.financial_period,
        "first_disclosed_at": _iso(row.published_at),
        "document_published_at": _iso(row.published_at), "reported_at": None,
        "available_at": _iso(row.available_at), "official": _official(row.source_url),
        "can_auto_verify": False, "time_basis": "document_publication_only",
        "gaps": ["附件或申报时间不证明其中经营事实首次披露，需核对原文与此前公告"],
        "inherited_from_event_id": None, "inherited_revision_id": None,
    } for row in rows]


def _inherited_candidates(
    session: Session, event: Event, candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    fact = _text(event.observed_demand)
    if not fact:
        return []
    urls = {item["source_url"] for item in candidates if item["official"]}
    if not urls:
        return []
    peers = session.scalars(select(Event).where(
        Event.id != event.id, Event.fact_time_verified.is_(True),
        Event.fact_source_url.in_(urls), Event.observed_demand == event.observed_demand,
    ).options(selectinload(Event.article_links).selectinload(EventArticle.article))).all()
    result = []
    for peer in peers:
        revision = _latest_revision(session, peer.id)
        if not _manual_revision_current(peer, revision) or revision is None:
            continue
        if event.financial_period != peer.financial_period:
            continue
        quote = str(revision.payload.get("source_quote") or "")
        matching = [item for item in candidates if item["source_url"] == peer.fact_source_url
                    and item["source_quote"] and _text(quote) in _text(item["source_quote"])]
        if not quote or not matching:
            continue
        result.append({
            **matching[0], "source_kind": "verified_event", "source_id": peer.id,
            "source_quote": quote, "document_id": revision.payload.get("document_id", ""),
            "financial_period": peer.financial_period,
            "first_disclosed_at": _iso(peer.first_disclosed_at), "can_auto_verify": True,
            "time_basis": "same_fact_manual_confirmation", "gaps": [],
            "inherited_from_event_id": peer.id, "inherited_revision_id": revision.id,
        })
    return result


def assess_event_timing(
    session: Session, event_id: int, *, now: datetime | None = None,
) -> dict[str, Any]:
    """Build a read-only review form from local source data; never fetch an URL."""
    current = _stored(now or datetime.now(UTC))
    event = session.get(Event, event_id)
    if event is None:
        raise LookupError("事件不存在")
    candidates = [_article_candidate(link.article) for link in event.article_links
                  if link.article.analysis_eligible]
    candidates.extend(_disclosure_candidates(session, event, candidates, current))
    candidates.sort(key=lambda row: (
        not row["official"], not bool(row["source_quote"]),
        row["document_published_at"] or "9999", row["source_id"],
    ))
    inherited = _inherited_candidates(session, event, candidates)
    conflicts: list[str] = []
    if len({row["first_disclosed_at"] for row in inherited}) > 1:
        conflicts.append("相同事实的人工核验时间存在冲突，请复核最早原始披露")
    periods = {row["financial_period"] for row in candidates if row["financial_period"]}
    if event.financial_period:
        periods.add(event.financial_period)
    latest = _latest_revision(session, event.id)
    if len(periods) > 1 and not _manual_revision_current(event, latest):
        conflicts.append("原始资料指向多个财务期间，请先确认当前事实所属期间")
    if event.fact_time_verified and latest and latest.payload.get("input_fingerprint"):
        payload = latest.payload
        if payload["input_fingerprint"] != _fingerprint(event):
            conflicts.append("核验后原始证据已变化，请重新核对首次披露依据")
        if payload.get("fact_text") != _text(event.observed_demand):
            conflicts.append("当前事实已不同于人工确认的事实，请核对原文摘录与事实归属")
        if payload.get("financial_period") != event.financial_period:
            conflicts.append("当前事实所属期间已变化，原核验不能直接支持新期间")
        if (payload.get("source_url") != event.fact_source_url
                or _datetime(payload.get("first_disclosed_at")) != (
                    _stored(event.first_disclosed_at) if event.first_disclosed_at else None)):
            conflicts.append("当前原始链接或首次时间与核验记录不一致")
        if payload.get("evidence_version_after") != event.evidence_version:
            conflicts.append("核验对应的证据版本已变化，请复核当前版本")
        if payload.get("actor") == "automatic":
            matched = any(row["inherited_revision_id"] == latest.payload.get(
                "inherited_revision_id") for row in inherited)
            if not matched:
                conflicts.append("被复用的人工核验依据已变化，自动核验需要重新确认")
    if event.first_disclosed_at:
        inherited = [row for row in inherited
                     if (stamp := _datetime(row["first_disclosed_at"])) is not None
                     and stamp <= _stored(event.first_disclosed_at)]
    candidates = [*inherited, *candidates]
    proposal = dict(candidates[0]) if candidates else None
    if proposal and event.first_disclosed_at and (
        (proposed := _datetime(proposal["first_disclosed_at"])) is not None
        and proposed > _stored(event.first_disclosed_at)
    ):
        proposal["first_disclosed_at"] = _iso(event.first_disclosed_at)
        proposal["gaps"] = [*proposal["gaps"], "保留已有最早时间，后续文档不能推迟首次披露"]
    if event.fact_time_verified:
        saved = latest.payload if latest else {}
        proposal = {
            "source_kind": "verified_event", "source_id": event.id,
            "source_url": event.fact_source_url or "",
            "source_quote": saved.get("source_quote", ""),
            "document_id": saved.get("document_id", ""), "financial_period": event.financial_period,
            "first_disclosed_at": _iso(event.first_disclosed_at), "document_published_at": None,
            "reported_at": _iso(event.occurred_at), "available_at": None,
            "official": _official(event.fact_source_url or ""), "can_auto_verify": False,
            "time_basis": "recorded_confirmation", "gaps": conflicts,
            "inherited_from_event_id": saved.get("inherited_from_event_id"),
            "inherited_revision_id": saved.get("inherited_revision_id"),
            "note": saved.get("note", ""),
        }
    status = ("conflict" if conflicts else "verified" if event.fact_time_verified
              else "auto_ready" if inherited else "review_required")
    active_ids = list(session.scalars(select(EventSecurityImpact.security_id).join(
        Watchlist, Watchlist.security_id == EventSecurityImpact.security_id,
    ).where(EventSecurityImpact.event_id == event.id, Watchlist.active.is_(True)).distinct()))
    return {
        "event_id": event.id, "title": event.title, "evidence_version": event.evidence_version,
        "status": status, "confirmed": bool(event.fact_time_verified and not conflicts),
        "first_disclosed_at": _iso(event.first_disclosed_at), "proposal": proposal,
        "candidates": candidates, "gaps": proposal["gaps"] if proposal else ["尚无本地原文资料"],
        "conflicts": conflicts, "watchlist_security_ids": active_ids,
        "rule_version": RULE_VERSION,
    }


def confirmed_fact_text(session: Session, event: Event) -> str | None:
    """Keep an unchanged, reviewed fact stable while the model rewrites its explanation.

    Call before applying discovery output. A different fact must be a new event or
    explicitly invalidate the existing confirmation, not inherit its release time.
    """
    revision = _latest_revision(session, event.id)
    if revision is None or not revision.payload.get("fact_identity"):
        return None
    assessment = assess_event_timing(session, event.id)
    if assessment["status"] != "verified":
        return None
    fact = str(revision.payload.get("fact_text") or "")
    return fact or None


def confirmed_discovery(session: Session, event: Event) -> str | None:
    """Return the complete reviewed discovery, never a mix of old and newly inferred facts."""
    revision = _latest_revision(session, event.id)
    if revision is None or assess_event_timing(session, event.id)["status"] != "verified":
        return None
    raw = revision.payload.get("discovery_response")
    discovery = _discovery(raw)
    if discovery is None or _text(discovery.observed_demand) != revision.payload.get("fact_text"):
        return None
    return raw if isinstance(raw, str) else None


def list_fact_verification_queue(
    session: Session, *, security_ids: list[int] | None = None, limit: int = 100,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Prioritize pending/conflicting current watchlist events before verified history."""
    query = select(Event.id).join(EventSecurityImpact).join(
        Security, Security.id == EventSecurityImpact.security_id,
    ).where(EventSecurityImpact.is_current.is_(True), EventSecurityImpact.status == "complete",
            Security.active.is_(True), Event.status.in_(["complete", "partial"]),
            Event.analysis_stale.is_(False))
    if security_ids is None:
        query = query.join(Watchlist, Watchlist.security_id == Security.id).where(
            Watchlist.active.is_(True),
        )
    else:
        query = query.where(Security.id.in_(security_ids))
    latest_id = select(func.max(EventTimingRevision.id)).where(
        EventTimingRevision.event_id == Event.id,
    ).correlate(Event).scalar_subquery()
    query = query.outerjoin(EventTimingRevision, EventTimingRevision.id == latest_id)
    revision = EventTimingRevision.payload
    priority = case(
        (Event.fact_time_verified.is_(False), 0),
        (or_(
            revision["evidence_version_after"].as_integer() != Event.evidence_version,
            revision["fact_text"].as_string() != Event.observed_demand,
            revision["financial_period"].as_string().is_distinct_from(Event.financial_period),
            revision["source_url"].as_string().is_distinct_from(Event.fact_source_url),
        ), 1),
        else_=2,
    )
    ids = session.scalars(query.distinct().order_by(
        priority, Event.occurred_at.desc(), Event.id.desc(),
    ).limit(max(1, min(limit, 500)))).all()
    return [assess_event_timing(session, event_id, now=now) for event_id in ids]


def confirm_event_timing(
    session: Session, event_id: int, *, first_disclosed_at: datetime, source_url: str,
    note: str, financial_period: str | None = None, source_quote: str = "",
    document_id: str = "", expected_evidence_version: int | None = None,
    actor: Literal["manual", "automatic"] = "manual", now: datetime | None = None,
) -> dict[str, Any]:
    """Confirm and invalidate in the caller's transaction; caller commits and queues analysis."""
    current = _stored(now or datetime.now(UTC))
    disclosed = _datetime(first_disclosed_at)
    if disclosed is None or disclosed > current + timedelta(minutes=5):
        raise ValueError("首次披露时间必须带时区且不能在未来")
    source_url = _url(source_url)
    note, source_quote, document_id = note.strip(), source_quote.strip(), document_id.strip()
    if not note or len(note) > 3000 or len(source_quote) > 4000 or len(document_id) > 160:
        raise ValueError("请填写核验说明，并检查摘录或文档编号长度")
    if financial_period is not None:
        financial_period = financial_period.strip() or None
    if financial_period and len(financial_period) > 80:
        raise ValueError("事实所属期间不能超过 80 字")
    event = session.get(Event, event_id)
    if event is None:
        raise LookupError("事件不存在")
    version = event.evidence_version
    if expected_evidence_version is not None and expected_evidence_version != version:
        raise FactTimingConflict("事件证据已变化，请刷新核验资料后重新确认")
    if event.first_disclosed_at and disclosed > _stored(event.first_disclosed_at):
        raise ValueError("不能用后续报道推迟首次披露时间；新增事实应单独记录事件")
    inherited: dict[str, Any] | None = None
    if actor == "automatic":
        if event.fact_time_verified:
            return {"event_id": event_id, "fact_time_verified": True, "changed": False,
                    "evidence_version": version, "invalidated_event_ids": [], "revision_id": None}
        assessment = assess_event_timing(session, event_id, now=current)
        inherited = assessment["proposal"]
        if assessment["status"] != "auto_ready" or not inherited or (
            _datetime(inherited["first_disclosed_at"]), inherited["source_url"],
            inherited["financial_period"], inherited["source_quote"], inherited["document_id"],
        ) != (disclosed, source_url, financial_period, source_quote, document_id):
            raise FactTimingConflict("没有可直接复用的同原文、同事实、同期间人工核验")
    changed = (event.fact_time_verified, _iso(event.first_disclosed_at),
               event.financial_period, event.fact_source_url) != (
                   True, disclosed.isoformat(), financial_period, source_url)
    discovery = _discovery(event.raw_response)
    discovery_response = (event.raw_response if discovery is not None
                          and _text(discovery.observed_demand) == _text(event.observed_demand)
                          else None)
    payload = {
        "first_disclosed_at": disclosed.isoformat(), "financial_period": financial_period,
        "source_url": source_url, "note": note, "source_quote": source_quote,
        "document_id": document_id, "actor": actor, "rule_version": RULE_VERSION,
        "fact_text": _text(event.observed_demand), "input_fingerprint": _fingerprint(event),
        "fact_identity": _fact_identity(source_url, document_id, source_quote, financial_period),
        "discovery_response": discovery_response,
        "evidence_version_before": version,
        "inherited_from_event_id": (inherited or {}).get("inherited_from_event_id"),
        "inherited_revision_id": (inherited or {}).get("inherited_revision_id"),
    }
    latest = _latest_revision(session, event_id)
    if not changed and latest and all(latest.payload.get(key) == value
                                     for key, value in payload.items()
                                     if key != "evidence_version_before"):
        return {"event_id": event_id, "fact_time_verified": True, "changed": False,
                "evidence_version": version, "invalidated_event_ids": [],
                "revision_id": latest.id}
    # Compare-and-swap also acquires SQLite's write lock before inspecting inherited evidence again.
    claimed = session.scalar(update(Event).where(
        Event.id == event_id, Event.evidence_version == version,
    ).values(evidence_version=version).returning(Event.id)
        .execution_options(synchronize_session=False))
    if claimed is None:
        raise FactTimingConflict("事件证据已变化，请刷新核验资料后重新确认")
    if actor == "automatic":
        session.expire_all()
        refreshed = assess_event_timing(session, event_id, now=current)
        if refreshed["status"] != "auto_ready" or refreshed["proposal"] != inherited:
            raise FactTimingConflict("原始人工核验在确认期间变化，请刷新后重试")
        event = session.get(Event, event_id)
        assert event is not None
    event.first_disclosed_at, event.fact_time_verified = disclosed, True
    event.financial_period, event.fact_source_url = financial_period, source_url
    # New quotes/identities also change the evidence used by the next analysis.
    invalidated = invalidate_event_analysis(session, [event_id], "首次披露依据已修订")
    payload["evidence_version_after"] = event.evidence_version
    revision = EventTimingRevision(event_id=event_id, payload=payload, recorded_at=current)
    session.add(revision)
    session.flush()
    return {"event_id": event_id, "fact_time_verified": True, "changed": True,
            "evidence_version": event.evidence_version, "invalidated_event_ids": invalidated,
            "revision_id": revision.id}


def revoke_conflicting_fact_timing(
    session: Session, event_id: int, *, expected_evidence_version: int | None = None,
    require_discovery: bool = False, now: datetime | None = None,
) -> bool:
    """Withdraw stale qualification, including for events outside the visible current queue."""
    event = session.get(Event, event_id)
    if event is None:
        raise LookupError("事件不存在")
    version = event.evidence_version
    if expected_evidence_version is not None and version != expected_evidence_version:
        raise FactTimingConflict("事件证据已变化，请刷新核验资料后重新确认")
    if not event.fact_time_verified:
        return False
    assessment = assess_event_timing(session, event_id, now=now)
    missing_discovery = require_discovery and confirmed_discovery(session, event) is None
    if assessment["status"] != "conflict" and not missing_discovery:
        return False
    claimed = session.scalar(update(Event).where(
        Event.id == event_id, Event.evidence_version == version, Event.fact_time_verified.is_(True),
    ).values(evidence_version=version).returning(Event.id)
        .execution_options(synchronize_session=False))
    if claimed is None:
        raise FactTimingConflict("事件证据已变化，请刷新核验资料后重新确认")
    session.refresh(event)
    latest = _latest_revision(session, event_id)
    fresh = assess_event_timing(session, event_id, now=now)
    missing_discovery = require_discovery and confirmed_discovery(session, event) is None
    if fresh["status"] != "conflict" and not missing_discovery:
        return False
    conflicts = list(fresh["conflicts"])
    if missing_discovery:
        conflicts.append("缺少与已核验事实一致的完整事件分析，需完成分析后重新核验")
    event.fact_time_verified = False
    invalidate_event_analysis(
        session, [event_id], "首次披露核验已不匹配当前事实或证据，等待人工复核",
    )
    session.add(EventTimingRevision(
        event_id=event_id, recorded_at=now or datetime.now(UTC), payload={
            "actor": "automatic", "action": "revoked", "rule_version": RULE_VERSION,
            "previous_revision_id": latest.id if latest else None,
            "previous_actor": latest.payload.get("actor") if latest else None,
            "conflicts": conflicts,
        },
    ))
    session.flush()
    return True


def auto_verify_event_timings(
    session: Session, security_ids: list[int] | None = None, *, now: datetime | None = None,
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {"verified_event_ids": [], "invalidated_event_ids": [],
                                 "review_required_event_ids": [], "conflict_event_ids": []}
    for assessment in list_fact_verification_queue(session, security_ids=security_ids, now=now):
        event_id, status = assessment["event_id"], assessment["status"]
        if status == "auto_ready":
            proposal = assessment["proposal"]
            disclosed = _datetime(proposal["first_disclosed_at"])
            assert disclosed is not None
            confirmation = confirm_event_timing(
                session, event_id, first_disclosed_at=disclosed,
                source_url=proposal["source_url"], source_quote=proposal["source_quote"],
                document_id=proposal["document_id"], financial_period=proposal["financial_period"],
                note="复用同一原始文档、同一事实与期间的有效人工核验",
                expected_evidence_version=assessment["evidence_version"],
                actor="automatic", now=now,
            )
            result["verified_event_ids"].append(event_id)
            result["invalidated_event_ids"].extend(confirmation["invalidated_event_ids"])
        elif status == "conflict":
            result["conflict_event_ids"].append(event_id)
            if revoke_conflicting_fact_timing(
                session, event_id,
                expected_evidence_version=assessment["evidence_version"], now=now,
            ):
                result["invalidated_event_ids"].append(event_id)
        elif status == "review_required":
            result["review_required_event_ids"].append(event_id)
    return result
