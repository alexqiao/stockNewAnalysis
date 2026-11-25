"""Fail-closed SQLite accounting; no model request is made by this module."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation, localcontext
from functools import lru_cache
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import Connection, Engine, and_, case, func, insert, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from ..budget_models import LLMBudgetReservation
from ..config import Settings
from ..db import build_engine
from ..models import utc_now

MICROS_PER_DOLLAR = 1_000_000
MAX_SQLITE_INTEGER = (1 << 63) - 1
BUDGET_TIMEZONE = ZoneInfo("Asia/Shanghai")


class LLMBudgetError(RuntimeError):
    """A model attempt must not proceed."""


class LLMBudgetExceeded(LLMBudgetError):
    """There is insufficient unreserved daily budget."""


class LLMBudgetUnavailable(LLMBudgetError):
    """Accounting cannot prove that another model attempt is safe."""


def dollars_to_micros(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, str | int | float | Decimal):
        raise ValueError("费用必须是非负有限数值")
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0:
            raise ValueError("费用必须是非负有限数值")
        if amount > Decimal(MAX_SQLITE_INTEGER) / MICROS_PER_DOLLAR:
            raise ValueError("费用超出账本整数范围")
        if 0 < amount < Decimal("0.000001"):
            return 1
        with localcontext() as context:
            context.prec = max(28, len(amount.as_tuple().digits) + 8)
            micros = (amount * MICROS_PER_DOLLAR).to_integral_value(rounding=ROUND_CEILING)
        if micros > MAX_SQLITE_INTEGER:
            raise ValueError("费用超出账本整数范围")
        return int(micros)
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError("费用必须是非负有限数值") from exc


def _micro_amount(value: int) -> int:
    if type(value) is not int or not 0 <= value <= MAX_SQLITE_INTEGER:
        raise LLMBudgetUnavailable("预算金额必须是有效的非负整数 microUSD")
    return value


def _day(now: datetime) -> str:
    return now.astimezone(BUDGET_TIMEZONE).date().isoformat()


@lru_cache(maxsize=16)
def _shared_engine(database_url: str) -> Engine:
    return build_engine(database_url)


class LLMBudget:
    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        try:
            self.limit_micro_usd = dollars_to_micros(settings.llm_daily_budget_usd)
            if self.limit_micro_usd > MICROS_PER_DOLLAR:
                raise ValueError("每日硬预算不能超过 1 美元")
            self.engine = engine if engine is not None else _shared_engine(settings.database_url)
        except (ValueError, SQLAlchemyError, OSError) as exc:
            raise LLMBudgetUnavailable("预算账本无法初始化，模型调用已停止") from exc
        if self.engine.dialect.name != "sqlite" or not self.engine.url.database or (
            ":memory:" in self.engine.url.database
            or self.engine.url.query.get("mode") == "memory"
        ):
            raise LLMBudgetUnavailable("硬预算需要持久化 SQLite 数据库")

    @contextmanager
    def _transaction(self) -> Iterator[Connection]:
        try:
            with self.engine.connect() as connection:
                # Acquire the cross-process write lock before reading the remaining budget.
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                try:
                    yield connection
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
        except SQLAlchemyError as exc:
            raise LLMBudgetUnavailable("预算账本不可用，模型调用已停止") from exc

    def _snapshot(self, connection: Connection, today: str) -> dict[str, Any]:
        entry = LLMBudgetReservation
        charged_today = and_(
            entry.actual_micro_usd.is_not(None),
            or_(entry.request_day == today, entry.settlement_day == today),
        )
        totals = connection.execute(select(
            func.coalesce(func.sum(case((charged_today, entry.actual_micro_usd), else_=0)), 0),
            func.coalesce(func.sum(case((entry.status.in_(["reserved", "uncertain"]),
                                         entry.reserved_micro_usd), else_=0)), 0),
            func.count(case((entry.status.in_(["reserved", "uncertain"]), 1))),
            func.count(case((entry.status == "uncertain", 1))),
            func.count(case((entry.status == "overrun", 1))),
        )).one()
        spent, reserved, pending, uncertain, overruns = map(int, totals)
        remaining = max(0, self.limit_micro_usd - spent - reserved)
        reason = "uncertain" if uncertain else "overrun" if overruns else (
            "daily_limit" if remaining == 0 else None
        )
        return {
            "budget_day": today, "timezone": BUDGET_TIMEZONE.key,
            "limit_micro_usd": self.limit_micro_usd, "spent_micro_usd": spent,
            "reserved_micro_usd": reserved, "remaining_micro_usd": remaining,
            "pending_requests": pending, "uncertain_requests": uncertain,
            "overrun_requests": overruns, "blocked": reason is not None,
            "block_reason": reason,
        }

    def snapshot(self) -> dict[str, Any]:
        try:
            with self.engine.connect() as connection:
                return self._snapshot(connection, _day(utc_now()))
        except SQLAlchemyError as exc:
            raise LLMBudgetUnavailable("预算账本不可用，模型调用已停止") from exc

    def reserve(self, amount_micro_usd: int, model: str, purpose: str) -> str:
        amount = _micro_amount(amount_micro_usd)
        if (
            not isinstance(model, str) or not model.strip() or len(model) > 120
            or not isinstance(purpose, str) or not purpose.strip() or len(purpose) > 64
        ):
            raise LLMBudgetUnavailable("预算请求缺少有效模型或用途")
        identity = uuid4().hex
        with self._transaction() as connection:
            now = utc_now()
            today = _day(now)
            totals = self._snapshot(connection, today)
            if totals["uncertain_requests"] or totals["overrun_requests"]:
                raise LLMBudgetUnavailable("存在未核清或超出预留的模型账单，已停止后续调用")
            if amount > totals["remaining_micro_usd"]:
                raise LLMBudgetExceeded("今日模型预算不足，已保留未决请求费用并停止调用")
            connection.execute(insert(LLMBudgetReservation).values(
                reservation_id=identity, model=model, purpose=purpose, status="reserved",
                request_day=today, reserved_micro_usd=amount, created_at=now, updated_at=now,
            ))
        return identity

    def settle(
        self, reservation_id: str, cost_micro_usd: int,
        provider_request_id: str | None = None, prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        try:
            cost = _micro_amount(cost_micro_usd)
            for count in (prompt_tokens, completion_tokens):
                if count is not None:
                    _micro_amount(count)
            if provider_request_id is not None and (
                not isinstance(provider_request_id, str) or len(provider_request_id) > 160
            ):
                raise LLMBudgetUnavailable("模型账单标识无效")
        except LLMBudgetUnavailable:
            self.mark_uncertain(reservation_id)
            raise
        failure = None
        with self._transaction() as connection:
            row = connection.execute(select(LLMBudgetReservation.__table__).where(
                LLMBudgetReservation.reservation_id == reservation_id,
            )).mappings().one_or_none()
            if row is None:
                raise LLMBudgetUnavailable("找不到模型费用预留，禁止继续调用")
            now = utc_now()
            receipt_conflict = bool(
                provider_request_id and row["provider_request_id"]
                and provider_request_id != row["provider_request_id"]
            )
            cost_conflict = row["actual_micro_usd"] is not None and row["actual_micro_usd"] != cost
            if receipt_conflict or cost_conflict:
                if row["status"] != "overrun":
                    connection.execute(update(LLMBudgetReservation).where(
                        LLMBudgetReservation.reservation_id == reservation_id,
                    ).values(status="uncertain", updated_at=now))
                failure = "重复结算内容冲突，保留原费用并停止后续调用"
            elif row["actual_micro_usd"] is not None:
                pass
            else:
                overrun = cost > row["reserved_micro_usd"]
                connection.execute(update(LLMBudgetReservation).where(
                    LLMBudgetReservation.reservation_id == reservation_id,
                ).values(
                    status="overrun" if overrun else "settled", actual_micro_usd=cost,
                    settlement_day=_day(now), settled_at=now, updated_at=now,
                    provider_request_id=provider_request_id or row["provider_request_id"],
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                ))
                if overrun:
                    failure = "模型实际费用超过预留，已记录真实费用并停止后续调用"
        # The durable circuit breaker must commit even though the caller receives an error.
        if failure:
            raise LLMBudgetUnavailable(failure)

    def mark_uncertain(
        self, reservation_id: str, provider_request_id: str | None = None,
    ) -> None:
        with self._transaction() as connection:
            row = connection.execute(select(
                LLMBudgetReservation.status, LLMBudgetReservation.provider_request_id,
            ).where(
                LLMBudgetReservation.reservation_id == reservation_id,
            )).one_or_none()
            if row is None:
                raise LLMBudgetUnavailable("找不到模型费用预留，禁止继续调用")
            if row.status in {"reserved", "uncertain"}:
                receipt = row.provider_request_id
                if not receipt and isinstance(provider_request_id, str) and (
                    0 < len(provider_request_id) <= 160
                ):
                    receipt = provider_request_id
                connection.execute(update(LLMBudgetReservation).where(
                    LLMBudgetReservation.reservation_id == reservation_id,
                ).values(status="uncertain", updated_at=utc_now(), provider_request_id=receipt))
