"""Select forward observations before grouping by decisions or rule versions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from ..risk_models import ActionDecisionSnapshot, ActionEvaluationResult
from .normalization import ensure_aware

SAMPLE_UNIT_VERSION = "security-return-window-first-v1"
DEFAULT_MIN_TRADE_DATES = 10
ActionRecord = tuple[ActionDecisionSnapshot, ActionEvaluationResult | None]


@dataclass(frozen=True)
class WindowSamples:
    selected_ids: frozenset[int]
    duplicate_ids: frozenset[int]
    missing_window_ids: frozenset[int]
    entry_dates: dict[int, date]

    def trade_dates(self, snapshot_ids: Iterable[int]) -> int:
        return len({self.entry_dates[identifier] for identifier in snapshot_ids
                    if identifier in self.selected_ids})


def first_window_samples(records: Sequence[ActionRecord]) -> WindowSamples:
    """Keep the earliest recorded decision for each actual security return window.

    Direction, action, readiness and versions must not affect this selection: a later
    revision cannot reuse the same realized prices as another independent observation.
    """
    selected, duplicates, missing = set(), set(), set()
    seen: set[tuple[int, date, date]] = set()
    entry_dates = {}
    for snapshot, outcome in sorted(records, key=lambda row: (
        ensure_aware(row[0].as_of), row[0].id,
    )):
        if outcome is None:
            continue
        try:
            raw_entry = outcome.payload.get("entry_date")
            raw_exit = outcome.payload.get("exit_date")
            if not isinstance(raw_entry, str) or not isinstance(raw_exit, str):
                raise ValueError("missing actual trading dates")
            entry, exit_date = date.fromisoformat(raw_entry), date.fromisoformat(raw_exit)
            if (entry.isoformat() != raw_entry or exit_date.isoformat() != raw_exit
                    or exit_date < entry):
                raise ValueError("invalid actual trading dates")
        except ValueError:
            missing.add(snapshot.id)
            continue
        entry_dates[snapshot.id] = entry
        key = snapshot.security_id, entry, exit_date
        if key in seen:
            duplicates.add(snapshot.id)
        else:
            seen.add(key)
            selected.add(snapshot.id)
    return WindowSamples(
        frozenset(selected), frozenset(duplicates), frozenset(missing), entry_dates,
    )
