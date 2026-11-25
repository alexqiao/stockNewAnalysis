"""Review deadlines without inventing exchange sessions beyond calendar coverage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from .market_research import CALENDAR_NAMES, calendar_for_market, utc


@dataclass(frozen=True)
class ReviewDeadline:
    due_at: datetime | None
    status: str = "ready"
    note: str = ""


def exchange_deadline(start: datetime, sessions: int, market: str) -> ReviewDeadline:
    if sessions < 1:
        raise ValueError("复核交易日数必须为正整数")
    if market not in CALENDAR_NAMES:
        return ReviewDeadline(None, "calendar_unavailable", f"{market} 市场交易日历未配置")
    calendar = calendar_for_market(market)
    next_day = pd.Timestamp(utc(start).astimezone(calendar.tz).date() + timedelta(days=1))
    if next_day < calendar.first_session or next_day > calendar.last_session:
        return ReviewDeadline(None, "calendar_unavailable", f"{market} 复核起点超出交易日历范围")
    eligible = calendar.sessions[calendar.sessions >= next_day]
    if len(eligible) < sessions:
        return ReviewDeadline(
            None, "calendar_unavailable",
            f"{market} 交易日历仅覆盖至 {calendar.last_session.date()}，"
            f"不足以确定 {sessions} 个交易日后的期限",
        )
    return ReviewDeadline(utc(calendar.session_close(eligible[sessions - 1]).to_pydatetime()))


def claim_deadline(start: datetime, sessions: int, markets: set[str]) -> ReviewDeadline:
    if not markets:
        return ReviewDeadline(utc(start) + timedelta(days=sessions))
    results = [exchange_deadline(start, sessions, market) for market in sorted(markets)]
    unavailable = [result for result in results if result.due_at is None]
    if unavailable:
        return ReviewDeadline(None, "calendar_unavailable", "；".join(
            result.note for result in unavailable
        ))
    return ReviewDeadline(min(result.due_at for result in results if result.due_at is not None))
