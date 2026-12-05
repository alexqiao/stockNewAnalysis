"""Validated API and two-stage LLM data contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Direction = Literal["bullish", "neutral", "bearish"]
Market = Literal["A", "HK", "US"]
XAccountType = Literal["commentator", "company", "regulator", "media"]
XPostDecisionValue = Literal["promote", "context", "ignore"]


class FinancialAnchors(BaseModel):
    affected_line_item: str | None = Field(default=None, max_length=300)
    exposure_basis: str | None = Field(default=None, max_length=500)
    applicable_period: str | None = Field(default=None, max_length=160)
    falsification_trigger: str | None = Field(default=None, max_length=500)
    missing_key_variable: str | None = Field(default=None, max_length=300)


class HorizonImpact(FinancialAnchors):
    direction: Direction
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=1000)


class CandidateCompany(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    symbol: str | None = Field(default=None, max_length=24)
    market: Market | None = None
    supply_chain_role: str = Field(min_length=1, max_length=300)
    chain_level: int = Field(default=1, ge=1, le=3)
    themes: list[str] = Field(min_length=1, max_length=3)


class TrackingGate(BaseModel):
    is_new_information: bool = False
    new_fact: str = Field(default="", max_length=500)
    financial_path: str = Field(default="", max_length=500)
    verification_signal: str = Field(default="", max_length=500)
    reason: str = Field(default="", max_length=300)


class EventPayload(BaseModel):
    canonical_title: str = Field(min_length=1, max_length=500)
    event_type: str = Field(default="screening", min_length=1, max_length=80)
    observed_demand: str = Field(default="", max_length=2000)
    demand_status: Literal["observed", "inferred", "narrative_only"] = "inferred"
    themes: list[str] = Field(default_factory=list, max_length=8)
    candidates: list[CandidateCompany] = Field(default_factory=list, max_length=30)
    evidence: list[str] = Field(default_factory=list, max_length=12)
    missing_proof: list[str] = Field(default_factory=list, max_length=8)
    tracking_gate: TrackingGate | None = None

    @model_validator(mode="after")
    def candidate_themes_must_belong_to_event(self) -> Self:
        event_themes = set(self.themes)
        for candidate in self.candidates:
            unknown = set(candidate.themes) - event_themes
            if unknown:
                raise ValueError(
                    f"候选 {candidate.name} 引用了事件外主题：{sorted(unknown)}"
                )
        return self


class XPostScreeningPayload(BaseModel):
    classification: Literal[
        "fact", "opinion", "prediction", "rumor", "promotion", "irrelevant"
    ]
    claim_summary: str = Field(min_length=1, max_length=500)
    themes: list[str] = Field(default_factory=list, max_length=8)
    entities: list[str] = Field(default_factory=list, max_length=20)
    stance: Literal["bullish", "bearish", "neutral", "mixed"]
    horizon: Literal["intraday", "1d", "1w", "1m", "long_term", "unspecified"]
    market_relevance: int = Field(ge=0, le=5)
    specificity: int = Field(ge=0, le=5)
    incrementality: int = Field(ge=0, le=5)
    factual_claims: list[str] = Field(default_factory=list, max_length=8)
    verification_needs: list[str] = Field(default_factory=list, max_length=8)
    rationale: str = Field(min_length=1, max_length=1000)


class XAccountInput(BaseModel):
    handle: str = Field(pattern=r"^@?[A-Za-z0-9_]{1,15}$")
    display_name: str = Field(default="", max_length=160)
    account_type: XAccountType = "commentator"
    tags: list[str] = Field(default_factory=list, max_length=20)
    priority: int = Field(default=0, ge=0, le=10_000)
    active: bool = True

    @field_validator("handle")
    @classmethod
    def normalize_handle(cls, value: str) -> str:
        return value.strip().removeprefix("@")


class XAccountUpdate(BaseModel):
    display_name: str | None = Field(default=None, max_length=160)
    account_type: XAccountType | None = None
    tags: list[str] | None = Field(default=None, max_length=20)
    priority: int | None = Field(default=None, ge=0, le=10_000)
    active: bool | None = None


class XPostDecision(BaseModel):
    decision: XPostDecisionValue
    event_id: int | None = Field(default=None, gt=0)


class ImpactPayload(FinancialAnchors):
    impacts: dict[Literal["1", "5", "20"], HorizonImpact]
    demand_certainty: float = Field(ge=0, le=5)
    transmission_clarity: float = Field(ge=0, le=5)
    business_purity: float = Field(ge=0, le=5)
    scale_elasticity: float = Field(ge=0, le=5)
    market_neglect: float = Field(ge=0, le=5)
    novelty_unpriced: float = Field(ge=0, le=5)
    verification_speed: float = Field(ge=0, le=5)
    risk_penalty: float = Field(ge=0, le=20)
    financial_channels: list[str] = Field(max_length=8)
    thesis: str = Field(min_length=1, max_length=3000)
    catalysts: list[str] = Field(max_length=8)
    risks: list[str] = Field(max_length=8)
    falsifiers: list[str] = Field(max_length=8)
    evidence: list[str] = Field(max_length=8)

    @field_validator("impacts")
    @classmethod
    def require_all_horizons(
        cls, value: dict[Literal["1", "5", "20"], HorizonImpact]
    ) -> dict[Literal["1", "5", "20"], HorizonImpact]:
        if set(value) != {"1", "5", "20"}:
            raise ValueError("impacts must contain exactly 1, 5, and 20")
        return value


class SecurityInput(BaseModel):
    market: Market
    exchange: str = Field(min_length=1, max_length=20)
    symbol: str = Field(pattern=r"^[A-Za-z0-9.^-]{1,24}$")
    name: str = Field(min_length=1, max_length=160)
    aliases: list[str] = Field(default_factory=list, max_length=20)
    industry: str = Field(default="", max_length=160)
    business_summary: str = Field(default="", max_length=10000)

    @field_validator("symbol")
    @classmethod
    def uppercase_symbol(cls, value: str) -> str:
        return value.upper()


class WatchlistInput(BaseModel):
    security_id: int | None = Field(default=None, gt=0)
    query: str | None = Field(default=None, max_length=160)
    market: Market | None = None
    active: bool = True
    holding_status: Literal["unknown", "flat", "long", "short"] = "unknown"

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str | None) -> str | None:
        value = value.strip() if value else None
        return value or None

    @model_validator(mode="after")
    def require_security_reference(self) -> Self:
        if self.security_id is None and self.query is None:
            raise ValueError("security_id 和 query 至少提供一个")
        return self


class WatchlistReplace(BaseModel):
    expected_revision: int | None = Field(default=None, ge=0)
    items: list[WatchlistInput] = Field(max_length=500)


class HKFinancialReport(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    period_start: date
    period_end: date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    revenue: float | None = None
    net_income: float | None = None
    operating_cash_flow: float | None = None
    diluted_shares: float | None = Field(default=None, gt=0)


class PEForecastAssumption(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    year_offset: int = Field(ge=1, le=4)
    revenue_growth: float | None = Field(default=None, gt=-1)
    net_income_growth: float | None = Field(default=None, gt=-1)
    pe_low: float = Field(gt=0)
    pe_high: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_pe_range(self) -> Self:
        if self.pe_low > self.pe_high:
            raise ValueError("PE Low 不能高于 PE High")
        return self


class PEAnalysisOverrides(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    fiscal_year: int | None = Field(default=None, ge=1900, le=2200)
    price: float | None = Field(default=None, gt=0)
    shares_outstanding: float | None = Field(default=None, gt=0)
    revenue: float | None = Field(default=None, gt=0)
    net_income: float | None = None


@dataclass(kw_only=True, slots=True)
class PEValuationBasis:
    reporting_currency: str | None = None
    quote_currency: str | None = None
    amount_unit: str | None = None
    net_income_basis: str | None = None
    financial_period_end: str | None = None
    share_count_type: str | None = None
    share_count_unit: str | None = None
    share_count_as_of: str | None = None
    quote_share_unit: str | None = None
    adr_ratio: float | None = None  # Ordinary shares represented by one ADR.
    fx_rate: float | None = None  # Quote currency per unit of reporting currency.
    fx_date: str | None = None
    fx_source: str | None = None
    basis_note: str | None = None


class PEAnalysisUpdate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    expected_revision: int | None = Field(default=None, ge=0)
    overrides: PEAnalysisOverrides = Field(default_factory=PEAnalysisOverrides)
    override_basis: PEValuationBasis | None = None
    basis_scope: Literal["manual_inputs", "all_inputs"] | None = None
    assumptions: list[PEForecastAssumption] = Field(min_length=4, max_length=4)

    @field_validator("assumptions")
    @classmethod
    def require_four_ordered_years(
        cls, value: list[PEForecastAssumption]
    ) -> list[PEForecastAssumption]:
        if [item.year_offset for item in value] != [1, 2, 3, 4]:
            raise ValueError("assumptions 必须按顺序包含 1、2、3、4 年")
        return value


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RunResponse(ORMModel):
    id: int
    trigger: str
    status: str
    started_at: datetime
    completed_at: datetime | None
    articles_seen: int
    articles_new: int
    analyses_created: int
    errors: list[str]
    phase: str
    is_terminal: bool
    summary: dict[str, Any]
