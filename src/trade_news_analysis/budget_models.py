"""Durable reservations and accounting for every outbound model attempt."""

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from .models import Base, utc_now


class LLMBudgetReservation(Base):
    __tablename__ = "llm_budget_reservations"
    __table_args__ = (
        CheckConstraint("reserved_micro_usd >= 0", name="ck_llm_budget_reserved_nonnegative"),
        CheckConstraint("actual_micro_usd IS NULL OR actual_micro_usd >= 0",
                        name="ck_llm_budget_actual_nonnegative"),
        CheckConstraint("prompt_tokens IS NULL OR prompt_tokens >= 0",
                        name="ck_llm_budget_prompt_tokens_nonnegative"),
        CheckConstraint("completion_tokens IS NULL OR completion_tokens >= 0",
                        name="ck_llm_budget_completion_tokens_nonnegative"),
        CheckConstraint("status IN ('reserved', 'settled', 'uncertain', 'overrun')",
                        name="ck_llm_budget_status"),
        CheckConstraint(
            "status NOT IN ('settled', 'overrun') OR "
            "(actual_micro_usd IS NOT NULL AND settlement_day IS NOT NULL "
            "AND settled_at IS NOT NULL)",
            name="ck_llm_budget_settlement_complete",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    reservation_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    model: Mapped[str] = mapped_column(String(120))
    purpose: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="reserved", index=True)
    request_day: Mapped[str] = mapped_column(String(10), index=True)
    settlement_day: Mapped[str | None] = mapped_column(String(10), index=True)
    reserved_micro_usd: Mapped[int] = mapped_column(Integer)
    actual_micro_usd: Mapped[int | None] = mapped_column(Integer)
    provider_request_id: Mapped[str | None] = mapped_column(String(160))
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
