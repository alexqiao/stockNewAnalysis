"""Deterministic interval arithmetic; scenarios never certify facts or market pricing."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from itertools import product
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from ..earnings_models import EventEarningsRevision
from ..models import Event, EventSecurityImpact, Security
from ..research_data_models import ResearchDisclosure, ResearchFinancialFact
from .company_financials import MONEY_UNITS, metric_key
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
    "这是订单贡献情景，不是公司整体盈利预测。已披露数值附原文或同期间财报事实，保存前请核对出处。"
    "假设不自动成为事实、未定价证据或交易信号。新增比例需解释既有收入基线，不能代替市场预期差。"
)


def _valid_source_url(value: str) -> bool:
    try:
        url = urlsplit(value)
        return bool(len(value) <= 2048 and url.scheme == "https" and url.hostname
                    and not url.username and not url.password)
    except ValueError:
        return False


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
        if self.source_url and not _valid_source_url(self.source_url):
            raise ValueError("来源必须是无账户信息的 HTTPS 链接")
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
    contract = ranges.get("contract_amount") if scenario.contract_currency else None
    attributed = (_multiply(contract, ranges["company_share"])
                  if contract and "company_share" in ranges else None)
    return {
        "rule_version": RULE_VERSION,
        "status": "complete" if not blockers else "partial" if outputs["revenue"] is not None
        else "incomplete",
        "outputs": outputs, "currency": scenario.reporting_currency,
        "contract_stages": {"contract_amount": contract, "attributable_amount": attributed,
                            "currency": scenario.contract_currency},
        "blockers": blockers,
        "assumptions": [INPUT_LABELS[key] for key in INPUT_LABELS
                        if getattr(scenario, key).basis == "assumed"],
        "formulas": ["期间收入 = 合同总额 × 公司份额 × 期间确认比例",
                     "归母净利润 = 期间收入 × 归母净利率",
                     "EPS = 归母净利润 ÷ 期间稀释加权平均股数",
                     "新增贡献 = 订单贡献 × 相对既有基线的新增比例"],
        "scope_note": SCOPE_NOTE,
    }


def _contract_value(value: str) -> tuple[str, float] | None:
    currencies = {"人民币": "CNY", "人民幣": "CNY", "港元": "HKD", "美元": "USD"}
    for label, code in currencies.items():
        value = value.replace(label, code)
    amount = re.fullmatch(
        r"(?:(?P<prefix>[A-Z]{3})\s*)?(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"\s*(?P<scale>万|萬|亿|億|million|billion)?\s*(?P<suffix>[A-Z]{3})?元?", value)
    if not amount:
        return None
    prefix, digits, scale, suffix = amount.groups()
    currency = prefix or suffix
    if currency not in MONEY_UNITS or (prefix and suffix and prefix != suffix):
        return None
    units = {None: 1, "万": 1e4, "萬": 1e4, "亿": 1e8, "億": 1e8, "million": 1e6, "billion": 1e9}
    value_in_units = float(digits.replace(",", "")) * units[scale]
    return (currency, value_in_units) if value_in_units <= 1e18 else None


def _disclosed_inputs(text: str, url: str) -> dict[str, Any]:
    """Read explicitly labelled single values, retaining the exact disclosure excerpt."""
    fields: dict[str, Any] = {}
    amount_labels = {"合同金额", "合同总额", "合約金額", "contract amount", "contract value"}
    ratios = {"本公司份额": "company_share", "本期间收入确认比例": "recognition_share",
              "合同归母净利率": "net_margin", "相对既有基线的新增比例": "incremental_share",
              "company share": "company_share", "recognition share": "recognition_share"}
    for line in re.split(r"[；;。\n]", text):
        label, sep, value = line.strip().replace("：", ":", 1).partition(":")
        if not sep or len(line) > 4000:
            continue
        label = label.strip().casefold()
        value = value.strip()
        updates: dict[str, Any] = {}
        if label in amount_labels:
            parsed = _contract_value(value)
            if parsed is None:
                continue
            updates["contract_currency"], number = parsed
            updates["contract_amount"] = InputRange(
                low=number, high=number, basis="reported", source_url=url,
                source_quote=line.strip(), note="按原文金额、币种及单位预填")
        elif label in ratios and re.fullmatch(r"-?\d+(?:\.\d+)?[%％]", value):
            key, number = ratios[label], float(value[:-1]) / 100
            if not (-1 if key == "net_margin" else 0) <= number <= 1:
                continue
            updates[key] = InputRange(
                low=number, high=number, basis="reported", source_url=url,
                source_quote=line.strip(), note="按归属公告中的明确比例预填")
        elif label in {"财报币种", "reporting currency"} and value in MONEY_UNITS:
            updates["reporting_currency"] = value
        elif label in {"收入确认期间", "recognition period"} and (period := re.fullmatch(
            r"(\d{4}-\d\d-\d\d)\s*(?:至|到|/|to)\s*(\d{4}-\d\d-\d\d)", value,
        )):
            try:
                start, end = (date.fromisoformat(part) for part in period.groups())
            except ValueError:
                continue
            if start <= end:
                updates.update(period_start=start, period_end=end, financial_period=value,
                               period_note=f"公告载明的收入确认期间：{start} 至 {end}")
        else:
            continue
        for field, entry in updates.items():
            if field in fields and fields[field] != entry:
                return {}  # Conflicting orders cannot seed a single scenario.
            fields[field] = entry
    return fields


def _initial_scenario(session: Session, event: Event, security: Security) -> EarningsScenario:
    now = datetime.now(UTC)
    urls = {url for link in event.article_links for url in (
        link.article.canonical_url, link.article.original_source_url) if url}
    if event.fact_source_url:
        urls.add(event.fact_source_url)
    filings = session.scalars(select(ResearchDisclosure).where(
        ResearchDisclosure.security_id == security.id, ResearchDisclosure.source_url.in_(urls),
        ResearchDisclosure.available_at <= now, ResearchDisclosure.observed_at <= now,
    ).order_by(ResearchDisclosure.observed_at.desc(), ResearchDisclosure.id.desc()))
    texts: dict[str, str] = {}
    accessions = set()
    for filing in filings:
        if filing.accession:
            accessions.add(filing.accession)
        if filing.excerpt and _valid_source_url(filing.source_url):
            texts.setdefault(filing.source_url, filing.excerpt)
    for link in event.article_links:
        article, raw = link.article, link.article.raw_data or {}
        if (article.source == "SEC EDGAR" and raw.get("document_loaded")
                and _valid_source_url(article.canonical_url)
                and any(isinstance(hint, dict) and hint.get("basis") == "sec_filer"
                        and hint.get("symbol") == security.symbol
                        and hint.get("market") == security.market
                        for hint in raw.get("issuer_hints", []))):
            texts.setdefault(article.canonical_url, article.summary)
            if raw.get("accessionNumber"):
                accessions.add(raw["accessionNumber"])
    url = event.fact_source_url if event.fact_source_url in texts else (
        next(iter(texts)) if len(texts) == 1 else None)
    fields = _disclosed_inputs(texts[url], url) if url else {}
    if event.financial_period:
        fields.setdefault("financial_period", event.financial_period)
    fact = ResearchFinancialFact
    scope = [fact.source_url.in_(urls), fact.accession.in_(accessions)]
    if fields.get("period_start"):
        scope.append((fact.period_start == fields["period_start"])
                     & (fact.period_end == fields["period_end"]))
    facts = list(session.scalars(select(fact).where(
        fact.security_id == security.id, or_(*scope), fact.available_at <= now,
        fact.observed_at <= now, fact.period_end <= now.date(),
    ).order_by(fact.available_at.desc(), fact.observed_at.desc(), fact.id.desc())))
    currencies = {row.unit for row in facts if row.unit in MONEY_UNITS and metric_key(row.concept)}
    if len(currencies) == 1:
        fields.setdefault("reporting_currency", currencies.pop())
    if event.financial_period and not fields.get("period_start"):
        candidates = {(row.period_start, row.period_end) for row in facts if row.period_start
                      and event.financial_period in {row.period_end.isoformat(),
                                                     f"{row.period_start}/{row.period_end}"}}
        if len(candidates) == 1:
            start, end = candidates.pop()
            fields.update(period_start=start, period_end=end,
                          period_note="已归属财报和事件所列期间一致，请核对收入确认安排")
    shares = [row for row in facts if metric_key(row.concept) == "diluted_shares"
              and row.unit == "shares" and 1 <= row.value <= 1e18
              and _valid_source_url(row.source_url)
              and row.period_start and row.period_start == fields.get("period_start")
              and row.period_end == fields.get("period_end")]
    if shares and len({row.value for row in shares}) == 1:
        row = shares[0]
        quote = f"{row.concept} = {row.value:g} {row.unit} ({row.period_start} 至 {row.period_end})"
        fields["diluted_shares"] = InputRange(low=row.value, high=row.value, basis="reported",
                                              source_url=row.source_url, source_quote=quote,
                                              note=f"同期间财报事实 #{row.id}")
    return EarningsScenario.model_validate(fields)


def _state(
    event_id: int, security_id: int, row: EventEarningsRevision | None,
    proof: Mapping[str, Any], initial: EarningsScenario | None = None,
) -> dict[str, Any]:
    scenario = EarningsScenario.model_validate(row.payload["scenario"]) if row \
        else initial or EarningsScenario()
    result = calculate_scenario(scenario)
    stale = bool(row and row.input_fingerprint != proof["input_fingerprint"])
    if stale:
        result.update(status="stale", outputs={key: None for key in result["outputs"]})
        result["contract_stages"] = {}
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
    event = session.get(Event, event_id)
    assert event is not None
    initial = None if rows else _initial_scenario(session, event, security)
    return {**_state(event_id, security_id, rows[0] if rows else None, proof, initial),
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
