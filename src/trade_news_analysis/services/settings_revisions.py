"""Claim the editor's version in the same SQLite transaction as its changes."""

from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from ..models import PEAnalysisProfile, WatchlistRevision
from ..risk_models import PortfolioRiskProfile, SecurityRiskProfile


class SettingsConflict(ValueError):
    def __init__(self, revision: int):
        self.revision = revision
        super().__init__(f"保存冲突，服务器当前版本为 {revision}")

    def detail(self, latest: dict[str, Any]) -> dict[str, Any]:
        return {"message": str(self), "current_revision": self.revision,
                "latest": {**latest, "revision": self.revision}}


def claim_settings[Profile: (PEAnalysisProfile, PortfolioRiskProfile, SecurityRiskProfile,
                             WatchlistRevision)](
    session: Session, model: type[Profile], identity: dict[str, int], expected: int | None,
) -> Profile:
    # An absent resource reads as version zero, including a watchlist with no entries.
    session.execute(insert(model).values(**identity).on_conflict_do_nothing(
        index_elements=list(identity)))
    claim = update(model).filter_by(**identity)
    if expected is not None:
        claim = claim.where(model.revision == expected)
    row = session.scalar(claim.values(revision=model.revision).returning(model)
                         .execution_options(populate_existing=True, synchronize_session=False))
    if row is None:
        current = session.scalar(select(model.revision).filter_by(**identity))
        raise SettingsConflict(current or 0)
    return row


def watchlist_revision(session: Session) -> int:
    return session.scalar(select(WatchlistRevision.revision).where(WatchlistRevision.id == 1)) or 0
