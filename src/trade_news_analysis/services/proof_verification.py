"""Explicit review of material event conditions, with immutable evidence-bound history."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, load_only, selectinload

from ..decision_models import EventProofRevision
from ..models import Event, EventArticle
from .fact_verification import _fingerprint

RULE_VERSION = "material-proof-v1"
STATUSES = {"pending", "supported", "refuted"}
CRITICALITIES = {"critical", "non_critical"}
REVIEW_FIELDS = ("status", "criticality", "source_url", "source_quote", "note", "reviewed_at")


class ProofReviewConflict(ValueError):
    """The event evidence or another review changed while this form was open."""


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _fingerprints(event: Event) -> tuple[str, str]:
    fact = _digest([_text(event.observed_demand), event.financial_period])
    return fact, _digest([fact, _fingerprint(event), event.evidence_version])


def _condition(text: str) -> dict[str, Any]:
    return {"condition_id": _digest(text)[:24], "text": text, "status": "pending",
            "criticality": "critical", "source_url": "", "source_quote": "", "note": "",
            "reviewed_at": None}


def _current_conditions(event: Event, revision: EventProofRevision | None) -> list[dict[str, Any]]:
    fact, fingerprint = _fingerprints(event)
    changed = revision is not None and (
        revision.fact_fingerprint != fact or revision.input_fingerprint != fingerprint
    )
    declared = {_text(text): _condition(_text(text)) for text in event.missing_proof or []
                if isinstance(text, str) and _text(text)}
    conditions: dict[str, dict[str, Any]] = {}
    # Retain conditions even if a later discovery omits them. A changed fact/source
    # requires review of their applicability instead of silently dropping a gate.
    for saved in (revision.payload.get("conditions") or []) if revision else []:
        if not isinstance(saved, Mapping) or not _text(saved.get("text")):
            continue
        text = _text(saved["text"])
        item = _condition(text)
        if not changed:
            item.update({key: saved.get(key, item[key]) for key in REVIEW_FIELDS})
        item.update(stale=bool(changed or saved.get("stale")),
                    carried_forward=text not in declared)
        conditions[text] = item
    for text, item in declared.items():
        if text not in conditions:
            conditions[text] = {**item, "stale": False, "carried_forward": False}
    return list(conditions.values())


def _result(event: Event, revision: EventProofRevision | None) -> dict[str, Any]:
    fact, fingerprint = _fingerprints(event)
    conditions = _current_conditions(event, revision)
    critical = [item for item in conditions if item["criticality"] == "critical"]
    pending = [item for item in critical if item["status"] == "pending"]
    refuted = [item for item in critical if item["status"] == "refuted"]
    blockers = [f"关键条件待核实：{item['text']}" for item in pending]
    blockers.extend(f"关键条件已被反驳：{item['text']}" for item in refuted)
    return {
        "event_id": event.id, "evidence_version": event.evidence_version,
        "revision": revision.id if revision else 0,
        "fact_fingerprint": fact, "input_fingerprint": fingerprint,
        "status": "refuted" if refuted else "pending" if pending else "clear",
        "conditions": conditions, "blockers": blockers,
        "critical_pending_count": len(pending), "critical_refuted_count": len(refuted),
        "rule_version": RULE_VERSION,
    }


def _load(
    session: Session, event_ids: Iterable[int],
) -> tuple[list[Event], dict[int, EventProofRevision]]:
    identifiers = list(dict.fromkeys(event_ids))
    if not identifiers:
        return [], {}
    events = list(session.scalars(select(Event).where(Event.id.in_(identifiers)).options(
        load_only(Event.id, Event.observed_demand, Event.financial_period,
                  Event.evidence_version, Event.missing_proof),
        selectinload(Event.article_links).selectinload(EventArticle.article),
    ).execution_options(populate_existing=True)))
    latest = select(func.max(EventProofRevision.id)).where(
        EventProofRevision.event_id.in_(identifiers),
    ).group_by(EventProofRevision.event_id)
    revisions = {row.event_id: row for row in session.scalars(select(EventProofRevision).where(
        EventProofRevision.id.in_(latest),
    ))}
    return events, revisions


def batch_event_proofs(session: Session, event_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
    """Read effective review state in a bounded number of queries, without creating history."""
    events, revisions = _load(session, event_ids)
    return {event.id: _result(event, revisions.get(event.id)) for event in events}


def get_event_proof(session: Session, event_id: int) -> dict[str, Any]:
    result = batch_event_proofs(session, [event_id]).get(event_id)
    if result is None:
        raise LookupError("事件不存在")
    return result


def get_event_proof_history(
    session: Session, event_id: int, *, limit: int = 20,
) -> list[dict[str, Any]]:
    """Read recent immutable reviews, including evidence reset in the effective state."""
    if not 1 <= limit <= 20:
        raise ValueError("核验历史每次读取 1 至 20 条")
    if session.get(Event, event_id) is None:
        raise LookupError("事件不存在")
    rows = session.scalars(select(EventProofRevision).where(
        EventProofRevision.event_id == event_id,
    ).order_by(EventProofRevision.id.desc()).limit(limit))
    return [{"revision": row.id, "event_id": row.event_id,
             "evidence_version": row.evidence_version,
             "fact_fingerprint": row.fact_fingerprint,
             "input_fingerprint": row.input_fingerprint,
             "recorded_at": row.recorded_at.isoformat(), **row.payload} for row in rows]


def _append(
    session: Session, event: Event, result: dict[str, Any], *, actor: str,
    condition_id: str | None = None, now: datetime | None = None,
) -> EventProofRevision:
    revision = EventProofRevision(
        event_id=event.id, evidence_version=event.evidence_version,
        fact_fingerprint=result["fact_fingerprint"], input_fingerprint=result["input_fingerprint"],
        payload={"rule_version": RULE_VERSION, "actor": actor, "condition_id": condition_id,
                 "conditions": result["conditions"]}, recorded_at=now or datetime.now(UTC),
    )
    session.add(revision)
    session.flush()
    return revision


def sync_event_proof_conditions(
    session: Session, event_ids: Iterable[int],
) -> dict[str, Any]:
    """Capture model conditions before/after discovery; caller controls the transaction."""
    events, revisions = _load(session, event_ids)
    changed: list[int] = []
    for event in events:
        previous = revisions.get(event.id)
        state = _result(event, previous)
        if not state["conditions"]:
            continue
        if previous and previous.input_fingerprint == state["input_fingerprint"] \
                and previous.payload.get("conditions") == state["conditions"]:
            continue
        claimed = session.scalar(update(Event).where(
            Event.id == event.id, Event.evidence_version == event.evidence_version,
        ).values(evidence_version=event.evidence_version).returning(Event.id)
            .execution_options(synchronize_session=False))
        if claimed is None:
            raise ProofReviewConflict("事件证据已变化，请重新生成条件核验状态")
        # Re-read after the event lock so a concurrent human review is never
        # replaced by the stale state loaded at the start of a background batch.
        state = get_event_proof(session, event.id)
        latest = session.get(EventProofRevision, state["revision"]) if state["revision"] else None
        if latest and latest.input_fingerprint == state["input_fingerprint"] \
                and latest.payload.get("conditions") == state["conditions"]:
            continue
        _append(session, event, state, actor="system")
        changed.append(event.id)
    return {"changed_event_ids": changed, "count": len(changed)}


def _source_url(value: str) -> str:
    try:
        parsed = urlsplit(value.strip())
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        return urlunsplit(("https", parsed.netloc.lower(), parsed.path, parsed.query, ""))
    except ValueError:
        raise ValueError("请填写可追溯的 HTTPS 原始来源链接") from None


def save_proof_review(
    session: Session, event_id: int, condition_id: str, *, status: str, criticality: str,
    source_url: str, source_quote: str, note: str,
    expected_evidence_version: int, expected_revision: int, now: datetime | None = None,
) -> dict[str, Any]:
    if status not in STATUSES or criticality not in CRITICALITIES:
        raise ValueError("未知的条件核验状态或关键性")
    note, source_quote = note.strip(), source_quote.strip()
    if not note:
        raise ValueError("请填写核验理由；非关键条件必须说明为何不影响当前判断")
    if status in {"supported", "refuted"} and (not source_url.strip() or not source_quote):
        raise ValueError("支持或反驳条件时必须提供原始来源链接、原文及核验理由")
    source_url = _source_url(source_url) if source_url.strip() else ""
    event = session.get(Event, event_id)
    if event is None:
        raise LookupError("事件不存在")
    # The no-op update takes the same event write lock as evidence edits. Checking
    # the latest append-only revision after it prevents two reviews overwriting each other.
    claimed = session.scalar(update(Event).where(
        Event.id == event_id, Event.evidence_version == expected_evidence_version,
    ).values(evidence_version=expected_evidence_version).returning(Event.id)
        .execution_options(synchronize_session=False))
    if claimed is None:
        raise ProofReviewConflict("事件证据已变化，请刷新条件和原文后重新核验")
    session.refresh(event)
    state = get_event_proof(session, event_id)
    if state["revision"] != expected_revision:
        raise ProofReviewConflict("条件核验已被修改，请刷新后重新提交")
    condition = next((row for row in state["conditions"]
                      if row["condition_id"] == condition_id), None)
    if condition is None:
        raise ProofReviewConflict("该条件已变化，请刷新当前事实和条件")
    values = {"status": status, "criticality": criticality, "source_url": source_url,
              "source_quote": source_quote, "note": note, "stale": False}
    if all(condition.get(key) == value for key, value in values.items()):
        return {**state, "changed": False}
    condition.update(values, reviewed_at=(now or datetime.now(UTC)).isoformat())
    revision = _append(session, event, state, actor="manual", condition_id=condition_id, now=now)
    return {**_result(event, revision), "changed": True}
