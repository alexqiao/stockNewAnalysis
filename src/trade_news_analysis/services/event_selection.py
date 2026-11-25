"""One evidence ordering for action summaries and their detailed verification tasks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from .market_research import quote_session_age
from .scoring import SIGNAL_TTL_MULTIPLIER, trading_sessions_since


def _timestamp(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def select_event_checks(
    signal: Mapping[str, Any] | None, checks: Sequence[Mapping[str, Any]], *,
    horizon: int, now: datetime, market_name: str | None = None,
    include_supplemental: bool = False,
) -> list[Mapping[str, Any]]:
    components = (signal or {}).get("components") or {}
    market_name = market_name or components.get("market")
    ids = set((signal or {}).get("evidence_event_ids") or [])
    component_events = components.get("events") or []
    contributions = {
        item.get("event_id"): item.get("contribution", 0)
        for item in component_events
        if isinstance(item, Mapping) and not item.get("expired")
    } if isinstance(component_events, list) else {}
    eligible = []
    seen: set[int] = set()
    for check in checks:
        event_id = check.get("event_id")
        stamp = _timestamp(check.get("first_disclosed_at") or check.get("occurred_at"))
        if (not isinstance(event_id, int) or isinstance(event_id, bool) or event_id <= 0
                or event_id in seen or stamp is None
                or check.get("status") not in {"complete", "partial"}
                or stamp > now + timedelta(minutes=5)
                or (event_id not in ids and not include_supplemental)):
            continue
        age = (quote_session_age(market_name, stamp, now) if market_name
               else trading_sessions_since(stamp, now))
        if age is None or age > horizon * SIGNAL_TTL_MULTIPLIER:
            continue
        contribution = contributions.get(event_id, 0)
        weight = abs(float(contribution)) if isinstance(contribution, int | float) else 0.0
        eligible.append((event_id in ids, weight, stamp, event_id, check))
        seen.add(event_id)
    eligible.sort(key=lambda item: item[:4], reverse=True)
    return [item[4] for item in eligible]
