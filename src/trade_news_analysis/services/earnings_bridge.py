"""Deterministic interval arithmetic; scenarios never certify facts or market pricing."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date
from itertools import product
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..earnings_models import EventEarningsRevision
from ..models import Event, EventSecurityImpact, Security
from .proof_verification import get_event_proof

RULE_VERSION = "order-earnings-interval-v1"
INPUT_LABELS = {
    "contract_amount": "合同总额（原币金额，不是万元或亿元）",
    "company_share": "归属该公司的份额（0–1）",
    "recognition_share": "本期间收入确认比例（0–1）",
    "net_margin": "归母净利率（-1–1，允许亏损）",
    "diluted_shares": "本期间稀释加权平均股数（股）",
    "incremental_share": "相对既有基线的新增比例（0–1）",
}
SCOPE_NOTE = (
    "这是订单贡献情景，不是公司整体盈利预测。已披露数值由人工标记并附原文，系统不自动核真；"
    "假设不自动成为事实、未定价证据或交易信号。新增比例需解释既有收入基线，不能代替市场预期差。"
)


class InputRange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    low: float | None = None
    high: float | None = None
    basis: Literal["reported", "assumed", "unknown"] = "unknown"
    source_url: str = Field(default="", max_length=2048)
    source_quote: str = Field(default="", max_length=4000)
    note: str = Field(default="", max_length=3000)

    @model_validator(mode="after")
    def provenance(self) -> InputRange:
        if self.source_url:
            try:
                parsed = urlsplit(self.source_url)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username \
                        or parsed.password:
                    raise ValueError
            except ValueError:
                raise ValueError("来源必须是无账户信息的 HTTPS 链接") from None
        if self.basis == "unknown":
            if self.low is not None or self.high is not None:
                raise ValueError("未知输入不能填写数值；请先明确来源或假设")
        else:
            if self.low is None or self.high is None or self.low > self.high:
                raise ValueError("请填写完整且由小到大的数值区间")
            if not self.note:
                raise ValueError("每个已填写区间必须解释依据或假设")
            if self.basis == "reported" and (not self.source_url or not self.source_quote):
                raise ValueError("已披露数值必须附原始链接和对应原文")
        return self


class EarningsScenario(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    financial_period: str = Field(default="", max_length=80)
    period_start: date | None = None
    period_end: date | None = None
    period_note: str = Field(default="", max_length=1000)
    contract_currency: str = Field(default="", pattern=r"^([A-Z]{3})?$")
    reporting_currency: str = Field(default="", pattern=r"^([A-Z]{3})?$")
    contract_amount: InputRange = Field(default_factory=InputRange)
    company_share: InputRange = Field(default_factory=InputRange)
    recognition_share: InputRange = Field(default_factory=InputRange)
    net_margin: InputRange = Field(default_factory=InputRange)
    diluted_shares: InputRange = Field(default_factory=InputRange)
    incremental_share: InputRange = Field(default_factory=InputRange)

    @model_validator(mode="after")
    def valid_ranges(self) -> EarningsScenario:
        if self.period_start and self.period_end and self.period_start > self.period_end:
            raise ValueError("财务期间起始日不能晚于截止日")
        if (self.period_start or self.period_end) and not self.period_note:
            raise ValueError("请说明本次财务期间的依据或假设")
        for key in INPUT_LABELS:
            value = getattr(self, key)
            if value.low is None:
                continue
            if key in {"company_share", "recognition_share", "incremental_share"}:
                valid = 0 <= value.low <= value.high <= 1
            elif key == "net_margin":
                valid = -1 <= value.low <= value.high <= 1
            elif key == "diluted_shares":
                valid = 1 <= value.low <= value.high <= 1e18
            else:
                valid = 0 <= value.low <= value.high <= 1e18
            if not valid:
                raise ValueError(f"{INPUT_LABELS[key]}超出允许范围")
        return self


class EarningsConflict(ValueError):
    """The evidence or scenario changed since the editor was loaded."""


def _multiply(*ranges: tuple[float, float]) -> tuple[float, float]:
    values = [math.prod(items) for items in product(*ranges)]
    return min(values), max(values)


def calculate_scenario(scenario: EarningsScenario) -> dict[str, Any]:
    blockers: list[str] = []
    if not scenario.financial_period or not scenario.period_start or not scenario.period_end:
        blockers.append("需明确收入确认的财务期间及起止日")
    if not scenario.contract_currency or not scenario.reporting_currency:
        blockers.append("合同币种或财报币种未知")
    elif scenario.contract_currency != scenario.reporting_currency:
        blockers.append("合同与财报币种不同，未提供核验汇率，暂不换算")
    ranges: dict[str, tuple[float, float]] = {}
    for key, label in INPUT_LABELS.items():
        item = getattr(scenario, key)
        if item.low is None or item.high is None:
            blockers.append(f"{label}未知")
        else:
            ranges[key] = (item.low, item.high)
    outputs: dict[str, Any] = {key: None for key in (
        "revenue", "net_profit", "eps", "incremental_revenue", "incremental_net_profit",
        "incremental_eps",
    )}
    can_compute = (scenario.financial_period and scenario.period_start and scenario.period_end
                   and scenario.contract_currency
                   and scenario.contract_currency == scenario.reporting_currency)
    if can_compute and all(key in ranges for key in (
        "contract_amount", "company_share", "recognition_share",
    )):
        outputs["revenue"] = _multiply(*(ranges[key] for key in (
            "contract_amount", "company_share", "recognition_share",
        )))
        if "net_margin" in ranges:
            outputs["net_profit"] = _multiply(outputs["revenue"], ranges["net_margin"])
            if "diluted_shares" in ranges:
                low, high = ranges["diluted_shares"]
                outputs["eps"] = _multiply(outputs["net_profit"], (1 / high, 1 / low))
        if "incremental_share" in ranges:
            for key in ("revenue", "net_profit", "eps"):
                if outputs[key] is not None:
                    outputs[f"incremental_{key}"] = _multiply(
                        outputs[key], ranges["incremental_share"],
                    )
    return {
        "rule_version": RULE_VERSION,
        "status": "complete" if not blockers else "partial" if outputs["revenue"] is not None
        else "incomplete",
        "outputs": outputs, "currency": scenario.reporting_currency,
        "blockers": blockers,
        "assumptions": [INPUT_LABELS[key] for key in INPUT_LABELS
                        if getattr(scenario, key).basis == "assumed"],
        "formulas": ["期间收入 = 合同总额 × 公司份额 × 期间确认比例",
                     "归母净利润 = 期间收入 × 归母净利率",
                     "EPS = 归母净利润 ÷ 期间稀释加权平均股数",
                     "新增贡献 = 订单贡献 × 相对既有基线的新增比例"],
        "scope_note": SCOPE_NOTE,
    }


def _state(
    event_id: int, security_id: int, row: EventEarningsRevision | None,
    proof: Mapping[str, Any],
) -> dict[str, Any]:
    scenario = EarningsScenario.model_validate(row.payload["scenario"]) if row \
        else EarningsScenario()
    result = calculate_scenario(scenario)
    stale = bool(row and row.input_fingerprint != proof["input_fingerprint"])
    if stale:
        result.update(status="stale", outputs={key: None for key in result["outputs"]})
        result["blockers"].insert(0, "事件事实或来源已变化，请重新核对情景输入；原测算保留在历史中")
    return {**result, "event_id": event_id, "security_id": security_id,
            "revision": row.id if row else 0,
            "input_fingerprint": proof["input_fingerprint"],
            "evidence_version": proof["evidence_version"],
            "scenario": scenario.model_dump(mode="json"), "stale": stale}


def _linked_security(session: Session, event_id: int, security_id: int) -> Security:
    security = session.scalar(select(Security).where(
        Security.id == security_id,
        Security.id.in_(select(EventSecurityImpact.security_id).where(
            EventSecurityImpact.event_id == event_id,
        )),
    ))
    if security is None:
        raise LookupError("未找到此事件关联的证券")
    return security


def get_earnings_scenario(session: Session, event_id: int, security_id: int) -> dict[str, Any]:
    security = _linked_security(session, event_id, security_id)
    proof = get_event_proof(session, event_id)
    rows = list(session.scalars(select(EventEarningsRevision).where(
        EventEarningsRevision.event_id == event_id,
        EventEarningsRevision.security_id == security_id,
    ).order_by(EventEarningsRevision.id.desc()).limit(20)))
    return {**_state(event_id, security_id, rows[0] if rows else None, proof),
            "symbol": security.symbol, "name": security.name,
            "history": [{"revision": row.id, "recorded_at": row.recorded_at.isoformat(),
                         "evidence_version": row.evidence_version, **row.payload} for row in rows]}


def batch_earnings_scenarios(
    session: Session, current_events: Mapping[int, set[int]], *,
    proofs: Mapping[int, dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    if not current_events or not proofs:
        return {}
    latest = select(func.max(EventEarningsRevision.id)).where(
        EventEarningsRevision.security_id.in_(current_events),
        EventEarningsRevision.event_id.in_(proofs),
    ).group_by(EventEarningsRevision.event_id, EventEarningsRevision.security_id)
    result: dict[int, list[dict[str, Any]]] = {}
    for row in session.scalars(select(EventEarningsRevision).where(
        EventEarningsRevision.id.in_(latest),
    ).order_by(EventEarningsRevision.event_id, EventEarningsRevision.security_id)):
        if row.event_id not in current_events.get(row.security_id, set()):
            continue
        result.setdefault(row.security_id, []).append(_state(
            row.event_id, row.security_id, row, proofs[row.event_id],
        ))
    return result


def save_earnings_scenario(
    session: Session, event_id: int, security_id: int, *, scenario: EarningsScenario,
    expected_revision: int, expected_evidence_version: int, expected_input_fingerprint: str,
) -> dict[str, Any]:
    _linked_security(session, event_id, security_id)
    claimed = session.scalar(update(Event).where(
        Event.id == event_id, Event.evidence_version == expected_evidence_version,
    ).values(evidence_version=expected_evidence_version).returning(Event.id)
        .execution_options(synchronize_session=False))
    state = get_earnings_scenario(session, event_id, security_id)
    if claimed is None or state["revision"] != expected_revision \
            or state["input_fingerprint"] != expected_input_fingerprint:
        raise EarningsConflict("事件依据或测算已被更新，请重新核对；当前草稿已保留")
    payload = {"scenario": scenario.model_dump(mode="json"),
               "calculation": calculate_scenario(scenario), "actor": "manual"}
    payload = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    latest = session.get(EventEarningsRevision, state["revision"]) if state["revision"] else None
    if latest is None or latest.input_fingerprint != state["input_fingerprint"] \
            or latest.payload != payload:
        session.add(EventEarningsRevision(
            event_id=event_id, security_id=security_id,
            evidence_version=expected_evidence_version,
            input_fingerprint=state["input_fingerprint"], payload=payload,
        ))
        session.flush()
    return get_earnings_scenario(session, event_id, security_id)
