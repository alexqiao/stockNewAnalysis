"""Auditable PE valuation calculations derived from the reference workbook."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from typing import Any

from sqlalchemy.orm import Session

from ..models import PEAnalysisProfile, Security, utc_now
from ..schemas import PEAnalysisUpdate
from .market_research import number, parse_time, quote_session_age, utc
from .providers import FundamentalSnapshot
from .settings_revisions import claim_settings

FORECAST_YEARS = 4
SOURCE_TTL = timedelta(hours=24)


def default_assumptions() -> list[dict[str, Any]]:
    return [
        {
            "year_offset": year_offset,
            "revenue_growth": None,
            "net_income_growth": None,
            "pe_low": 15.0,
            "pe_high": 20.0,
        }
        for year_offset in range(1, FORECAST_YEARS + 1)
    ]


def get_or_create_profile(
    session: Session, security: Security, expected_revision: int | None = None,
) -> PEAnalysisProfile:
    profile = claim_settings(
        session, PEAnalysisProfile, {"security_id": security.id}, expected_revision)
    if not profile.assumptions:
        profile.assumptions = default_assumptions()
    return profile


def apply_update(profile: PEAnalysisProfile, payload: PEAnalysisUpdate) -> None:
    overrides = payload.overrides
    now = utc_now()
    if "overrides" in payload.model_fields_set or "override_basis" not in payload.model_fields_set:
        profile.fiscal_year_override = overrides.fiscal_year
        if overrides.price != profile.price_override or profile.manual_price_updated_at is None:
            profile.manual_price_updated_at = now if overrides.price is not None else None
        profile.price_override = overrides.price
        profile.shares_outstanding_override = overrides.shares_outstanding
        profile.revenue_override = overrides.revenue
        profile.net_income_override = overrides.net_income
    basis_only = all(value is None for value in (
        overrides.revenue, overrides.net_income, overrides.shares_outstanding,
    ))
    if "override_basis" in payload.model_fields_set:
        manual = asdict(payload.override_basis) if payload.override_basis else {}
        if any(manual.values()) and (payload.basis_scope == "all_inputs" or
                                    (basis_only and payload.basis_scope is None)):
            manual["basis_scope"] = "all_inputs"
        profile.override_basis = manual or None
    elif basis_only and (profile.override_basis or {}).get("basis_scope") != "all_inputs":
        profile.override_basis = None
    profile.assumptions = [item.model_dump() for item in payload.assumptions]
    profile.revision = (profile.revision or 0) + 1
    profile.updated_at = now


def apply_snapshot(
    profile: PEAnalysisProfile,
    snapshot: FundamentalSnapshot,
    attempted_at: datetime | None = None,
) -> None:
    now = attempted_at or utc_now()
    basis = dict(profile.source_basis or {})
    incoming = {key: value for key, value in snapshot.valuation_basis().items()
                if value is not None and value != ""}
    # Revenue and profit share one period, currency and scale. A partial new
    # statement cannot re-label the amount retained from the previous statement.
    financial_keys = ("financial_period_end", "reporting_currency", "amount_unit",
                      "net_income_basis")
    share_keys = ("share_count_type", "share_count_unit", "share_count_as_of")
    fx_keys = ("fx_rate", "fx_date", "fx_source")
    unconfirmed = set(basis.pop("unconfirmed_fields", []))
    new_source = bool(profile.source_name and snapshot.source != profile.source_name)
    changed_period = (snapshot.fiscal_year is not None and profile.source_fiscal_year is not None
                      and snapshot.fiscal_year != profile.source_fiscal_year) or any(
        key in incoming and basis.get(key) is not None and incoming[key] != basis[key]
        for key in financial_keys
    )
    retain_statement = changed_period and (
        (snapshot.revenue is None and profile.source_revenue is not None)
        or (snapshot.net_income is None and profile.source_net_income is not None)
    )
    if retain_statement:
        for key in financial_keys:
            incoming.pop(key, None)
    else:
        if new_source or changed_period:
            unconfirmed.update((basis.keys() & financial_keys) - incoming.keys())
        for field in ("fiscal_year", "revenue", "net_income"):
            value = getattr(snapshot, field)
            if value is not None:
                setattr(profile, f"source_{field}", value)
    if snapshot.shares_outstanding is not None:
        if new_source or incoming.get("quote_share_unit", basis.get("quote_share_unit")) != (
            basis.get("quote_share_unit")
        ):
            unconfirmed.update(key for key in share_keys if key in basis and key not in incoming)
        profile.source_shares_outstanding = snapshot.shares_outstanding
    elif profile.source_shares_outstanding is not None:
        for key in share_keys:
            incoming.pop(key, None)
    if snapshot.price is not None:
        if new_source:
            unconfirmed.update(key for key in ("quote_currency", "quote_share_unit", "adr_ratio")
                               if key in basis and key not in incoming)
        profile.source_price = snapshot.price
        profile.source_fetched_at = now
        profile.source_name = snapshot.source
    elif profile.source_price is not None:
        incoming.pop("quote_currency", None)
    if snapshot.market_cap is not None:
        profile.source_market_cap = snapshot.market_cap
    # A cached conversion rate belongs to one specific currency pair.
    pair_changed = any(key in incoming and basis.get(key) != incoming[key]
                       for key in ("reporting_currency", "quote_currency"))
    if pair_changed and basis.get("fx_rate") is not None:
        unconfirmed.update(key for key in fx_keys if key in basis)
    unconfirmed.difference_update(incoming)
    basis.update(incoming)
    if unconfirmed:
        basis["unconfirmed_fields"] = sorted(unconfirmed)
    profile.source_basis = basis
    profile.source_attempted_at = now
    missing = _missing_base_fields(snapshot.fiscal_year, snapshot.price, snapshot.revenue,
                                   snapshot.net_income, snapshot.shares_outstanding)
    _, _, basis_reason = _eps_scale(_confirmed_source_basis(basis),
                                    profile.source_fiscal_year, now.date())
    notes = []
    if missing:
        notes.append(f"本次缺少自动数据：{'、'.join(missing)}。已有值保留原口径。")
    if retain_statement:
        notes.append("新报表口径与已保存金额不同，等待同口径的完整营收和净利润。")
    if unconfirmed:
        notes.append("已保留旧口径。新来源、币种或期间尚未确认的字段需重新核对。")
    if basis_reason:
        notes.append(basis_reason)
    profile.source_error = " ".join(notes) or None
    profile.source_status = "partial" if profile.source_error else "ready"
    profile.updated_at = now


def record_refresh_error(
    profile: PEAnalysisProfile, error: Exception, attempted_at: datetime | None = None
) -> None:
    now = attempted_at or utc_now()
    profile.source_status = "error"
    profile.source_error = str(error)[:2000]
    profile.source_attempted_at = now
    profile.updated_at = now


def is_refresh_recommended(
    profile: PEAnalysisProfile | None, now: datetime | None = None
) -> bool:
    if profile is None or profile.source_attempted_at is None:
        return True
    current = now or utc_now()
    attempted = profile.source_attempted_at
    if attempted.tzinfo is None:
        attempted = attempted.replace(tzinfo=UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return current - attempted >= SOURCE_TTL


def _eps_scale(
    basis: Mapping[str, Any], fiscal_year: int | None, as_of: date,
) -> tuple[float | None, str, str]:
    """Convert reported profit per denominator share into quote currency per traded unit."""
    report, quote = basis.get("reporting_currency"), basis.get("quote_currency")
    unknown = "basis_unknown"
    if not all(isinstance(code, str) and len(code) == 3 and code.isascii()
               and code.isalpha() and code.isupper() and code not in {"XXX", "UNK"}
               for code in (report, quote)):
        return None, unknown, "口径未知，缺少明确的财报币种或报价币种。"
    if basis.get("listing_currency") and quote != basis["listing_currency"]:
        return None, "currency_mismatch", "币种不一致，比较价币种与证券的交易币种不符。"
    fx = 1.0
    if report != quote:
        rate = number(basis.get("fx_rate"))
        try:
            rate_date = date.fromisoformat(str(basis.get("fx_date")))
        except ValueError:
            rate_date = None
        if (rate is None or rate <= 0 or not rate_date or rate_date > as_of
                or not str(basis.get("fx_source") or "").strip()):
            reason = f"币种不一致，缺少有日期和来源的 {report}/{quote} 汇率。"
            return None, "currency_mismatch", reason
        fx = rate
    amounts = {"units": 1, "thousands": 1000, "millions": 1_000_000}
    unit_scale = amounts.get(str(basis.get("amount_unit")))
    if unit_scale is None or basis.get("net_income_basis") != "common_stockholders":
        return None, unknown, "口径未知，需核实财报金额单位和归属普通股股东的净利润。"
    for key in ("financial_period_end", "share_count_as_of"):
        if basis.get(key):
            try:
                stamp = date.fromisoformat(str(basis[key]))
            except ValueError:
                return None, unknown, "口径未知，财报期间或股数日期无效。"
            if stamp > as_of or (key == "financial_period_end" and stamp.year != fiscal_year):
                return None, unknown, "口径未知，财报期间或股数日期与估值基准不符。"
    if basis.get("share_count_type") != "current_outstanding":
        return None, unknown, "口径未知，预测需要当前发行在外股数，历史加权平均股数不能替代。"
    shares, traded = basis.get("share_count_unit"), basis.get("quote_share_unit")
    if (shares, traded) in {("ordinary", "ordinary"), ("adr_equivalent", "adr")}:
        return unit_scale * fx, "ready", ""
    if shares == "ordinary" and traded == "adr":
        ratio = number(basis.get("adr_ratio"))
        if ratio is not None and ratio > 0 and isfinite(ratio * fx * unit_scale):
            return unit_scale * fx * ratio, "ready", ""
    return None, unknown, "口径未知，需核实发行股数单位、报价股份类型及每份 ADR 代表的普通股数。"


def calculate_forecast(
    *,
    fiscal_year: int | None,
    current_price: float | None,
    revenue: float | None,
    net_income: float | None,
    shares_outstanding: float | None,
    assumptions: list[dict[str, Any]],
    basis: Mapping[str, Any] | None = None,
    as_of: datetime | None = None,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    valuation_date = (as_of or utc_now()).date()
    warnings: list[str] = []
    missing = _missing_base_fields(
        fiscal_year, current_price, revenue, net_income, shares_outstanding
    )
    if missing:
        warnings.append(f"缺少有效基础数据：{'、'.join(missing)}")
    scale, basis_status, basis_reason = _eps_scale(basis or {}, fiscal_year, valuation_date)
    if basis_reason:
        warnings.append(basis_reason)
    stale_base = fiscal_year is not None and fiscal_year < valuation_date.year - 1
    future_base = fiscal_year is not None and fiscal_year > valuation_date.year
    if stale_base:
        warnings.append("基准财年过旧，请刷新或补齐最近年度财报；历史情景不用于当前估值判断")
    if future_base:
        warnings.append("基准财年晚于当前年度，请核对财报期间")
    warnings.append("缺少各年度的明确目标日期，暂不计算 CAGR；年度序号不等于剩余持有年数")

    rows: list[dict[str, Any]] = []
    previous_revenue = revenue if revenue is not None and revenue > 0 else None
    previous_net_income = net_income
    assumptions_complete = True
    positive_eps_count = 0

    for item in assumptions:
        year_offset = int(item["year_offset"])
        revenue_growth = item.get("revenue_growth")
        net_income_growth = item.get("net_income_growth")
        if revenue_growth is None or net_income_growth is None:
            assumptions_complete = False

        projected_revenue = (
            previous_revenue * (1 + float(revenue_growth))
            if previous_revenue is not None and revenue_growth is not None
            else None
        )
        projected_net_income = (
            previous_net_income * (1 + float(net_income_growth))
            if previous_net_income is not None and net_income_growth is not None
            else None
        )
        net_margin = (
            projected_net_income / projected_revenue
            if projected_net_income is not None
            and projected_revenue is not None
            and projected_revenue != 0 and (basis or {}).get("amount_unit")
            else None
        )
        eps = (
            projected_net_income / shares_outstanding * scale
            if projected_net_income is not None and scale is not None
            and shares_outstanding is not None
            and shares_outstanding > 0
            else None
        )
        if eps is not None and eps > 0:
            positive_eps_count += 1
        price_low = eps * float(item["pe_low"]) if eps is not None and eps > 0 else None
        price_high = eps * float(item["pe_high"]) if eps is not None and eps > 0 else None
        year = fiscal_year + year_offset if fiscal_year is not None else None
        historical = year is not None and year < valuation_date.year
        valuation = _valuation_comparison(
            year=year,
            current_price=current_price,
            eps=eps,
            pe_low=float(item["pe_low"]),
            pe_high=float(item["pe_high"]),
            price_low=price_low,
            price_high=price_high,
        )
        if scale is None and not missing:
            valuation.update(valuation_status=basis_status, valuation_reason=basis_reason,
                             valuation_label="币种不一致" if basis_status == "currency_mismatch"
                             else "口径未知")
        elif stale_base or future_base or historical:
            valuation = {**valuation, "valuation_status": "unavailable",
                         "valuation_label": "年度情景，暂不判断当前估值",
                         "valuation_reason": "需补齐有效基准财年后再判断当前估值。"}
        rows.append(
            {
                "year_offset": year_offset,
                "year": year,
                "as_of": valuation_date.isoformat(),
                "target_date": None,
                "time_basis": "missing_target_date",
                "historical": historical,
                "revenue_growth": revenue_growth,
                "revenue": projected_revenue,
                "net_income_growth": net_income_growth,
                "net_income": projected_net_income,
                "net_margin": net_margin,
                "eps": eps,
                "pe_low": item["pe_low"],
                "pe_high": item["pe_high"],
                "price_low": price_low,
                "price_high": price_high,
                "cagr_low": None,
                "cagr_high": None,
                **valuation,
            }
        )
        previous_revenue = projected_revenue
        previous_net_income = projected_net_income

    if not assumptions_complete:
        warnings.append("请填写四个年度的营收增速和净利润增速")
    if (not missing and scale is not None and assumptions_complete
            and positive_eps_count < FORECAST_YEARS):
        warnings.append("预测 EPS 非正的年度不适用 PE 目标价与 CAGR")

    if missing:
        status = "needs_data"
    elif scale is None:
        status = basis_status
    elif stale_base or future_base:
        status = "needs_data"
    elif not assumptions_complete:
        status = "needs_input"
    elif positive_eps_count == 0:
        status = "not_applicable"
    else:
        status = "ready"
    return status, rows, warnings


def _confirmed_source_basis(source: Mapping[str, Any]) -> dict[str, Any]:
    unconfirmed = source.get("unconfirmed_fields", [])
    return {key: value for key, value in source.items()
            if key != "unconfirmed_fields" and key not in unconfirmed}


def _effective_basis(
    source: Mapping[str, Any], manual: Mapping[str, Any], overrides: Mapping[str, Any],
    quote_currency: str | None, listing_currency: str,
) -> dict[str, Any]:
    confirmed = ({**source, **{k: v for k, v in manual.items() if v is not None}}
                 if manual.get("basis_scope") == "all_inputs" else None)
    income = manual if overrides["net_income"] is not None else source
    revenue = manual if overrides["revenue"] is not None else source
    shares = manual if overrides["shares_outstanding"] is not None else source
    if confirmed is not None:
        income = revenue = shares = confirmed
    result = dict(income)
    result.pop("basis_scope", None)
    if any(revenue.get(key) != income.get(key)
           for key in ("amount_unit", "reporting_currency", "financial_period_end")):
        result["amount_unit"] = None
    result.update({key: shares.get(key) for key in
                   ("share_count_type", "share_count_unit", "share_count_as_of")})
    listing = confirmed or source
    result.update(
        quote_currency=quote_currency, listing_currency=listing_currency,
        quote_share_unit=listing.get("quote_share_unit") or manual.get("quote_share_unit"),
        adr_ratio=listing.get("adr_ratio") or manual.get("adr_ratio"),
    )
    # A replacement price may be denominated in a different currency from the source price.
    manual_fx = dict(manual)
    if confirmed is not None:
        manual_fx.update(reporting_currency=confirmed.get("reporting_currency"),
                         quote_currency=confirmed.get("quote_currency"))
    fx = next((basis for basis in (manual_fx, source) if basis.get("fx_rate") is not None
               and basis.get("reporting_currency") == income.get("reporting_currency")
               and basis.get("quote_currency") == quote_currency), {})
    result.update({key: fx.get(key) for key in ("fx_rate", "fx_date", "fx_source")})
    return result


def analysis_response(
    security: Security,
    profile: PEAnalysisProfile | None,
    *,
    now: datetime | None = None,
    market_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    assumptions = profile.assumptions if profile and profile.assumptions else default_assumptions()
    overrides = {
        "fiscal_year": profile.fiscal_year_override if profile else None,
        "price": profile.price_override if profile else None,
        "shares_outstanding": profile.shares_outstanding_override if profile else None,
        "revenue": profile.revenue_override if profile else None,
        "net_income": profile.net_income_override if profile else None,
    }
    source_data = {
        "fiscal_year": profile.source_fiscal_year if profile else None,
        "price": profile.source_price if profile else None,
        "market_cap": profile.source_market_cap if profile else None,
        "shares_outstanding": profile.source_shares_outstanding if profile else None,
        "revenue": profile.source_revenue if profile else None,
        "net_income": profile.source_net_income if profile else None,
    }
    source_basis = (profile.source_basis or {}) if profile else {}
    confirmed_source = _confirmed_source_basis(source_basis)
    manual_basis = (profile.override_basis or {}) if profile else {}
    effective_inputs: dict[str, dict[str, Any]] = {}
    for field in ("fiscal_year", "price", "shares_outstanding", "revenue", "net_income"):
        override = overrides[field]
        effective_inputs[field] = {
            "value": override if override is not None else source_data[field],
            "provenance": "manual" if override is not None else "auto",
        }
    price_as_of = (
        profile.manual_price_updated_at if profile and overrides["price"] is not None
        else profile.source_fetched_at if profile else None
    )
    price_source = (
        "人工覆盖" if overrides["price"] is not None
        else profile.source_name if profile else None
    )
    original_price = {**effective_inputs["price"], "as_of": price_as_of, "source": price_source}
    comparison_quote = _current_comparison_quote(security, market_data, now=now)
    previous_stamp = parse_time(price_as_of)
    if comparison_quote and (
        previous_stamp is None or previous_stamp > utc(now or utc_now())
        or comparison_quote["as_of"] >= previous_stamp
        or number(effective_inputs["price"]["value"]) is None
        or effective_inputs["price"]["value"] <= 0
    ):
        effective_inputs["price"] = {"value": comparison_quote["price"], "provenance": "market"}
        price_as_of = comparison_quote["as_of"]
        price_source = comparison_quote["source"]
    auto_currency = confirmed_source.get("quote_currency")
    if manual_basis.get("basis_scope") == "all_inputs":
        auto_currency = manual_basis.get("quote_currency") or auto_currency
    quote_currency = {
        "auto": auto_currency,
        "manual": manual_basis.get("quote_currency") or security.currency,
        "market": security.currency,
    }[effective_inputs["price"]["provenance"]]
    basis = _effective_basis(
        confirmed_source, manual_basis, overrides, quote_currency, security.currency,
    )
    status, forecast, warnings = calculate_forecast(
        fiscal_year=effective_inputs["fiscal_year"]["value"],
        current_price=effective_inputs["price"]["value"],
        revenue=effective_inputs["revenue"]["value"],
        net_income=effective_inputs["net_income"]["value"],
        shares_outstanding=effective_inputs["shares_outstanding"]["value"],
        assumptions=assumptions,
        basis=basis,
        as_of=now,
    )
    if profile and profile.source_error and profile.source_error not in warnings:
        warnings.insert(0, profile.source_error)
    last_row = forecast[-1] if forecast else None
    valuation = _current_valuation(forecast, effective_inputs["price"]["value"])
    summary = {
        "status": status,
        "year": last_row["year"] if last_row else None,
        "price_low": last_row["price_low"] if last_row else None,
        "price_high": last_row["price_high"] if last_row else None,
        "cagr_low": last_row["cagr_low"] if last_row else None,
        "cagr_high": last_row["cagr_high"] if last_row else None,
        "valuation_status": valuation["status"],
        "valuation_label": valuation["label"],
        "valuation_year": valuation["year"],
        "current_price": valuation["current_price"],
        "price_as_of": price_as_of,
        "price_source": price_source,
        "original_price": original_price,
        "price_provenance": effective_inputs["price"]["provenance"],
        "source_status": profile.source_status if profile else "uninitialized",
        "forward_eps": valuation["eps"],
        "pe_low": valuation["pe_low"],
        "pe_high": valuation["pe_high"],
        "valuation_price_low": valuation["price_low"],
        "valuation_price_high": valuation["price_high"],
        "current_implied_pe": valuation["current_implied_pe"],
        "price_change_low": valuation["price_change_low"],
        "price_change_high": valuation["price_change_high"],
        "updated_at": profile.updated_at if profile else None,
    }
    return {
        "security": {
            "id": security.id,
            "market": security.market,
            "symbol": security.symbol,
            "name": security.name,
            "currency": security.currency,
        },
        "revision": (profile.revision or 0) if profile else 0,
        "status": status,
        "source": {
            "name": profile.source_name if profile else "investormate/yfinance",
            "status": profile.source_status if profile else "uninitialized",
            "error": profile.source_error if profile else None,
            "attempted_at": profile.source_attempted_at if profile else None,
            "fetched_at": profile.source_fetched_at if profile else None,
        },
        "source_data": source_data,
        "source_basis": source_basis,
        "confirmed_source_basis": confirmed_source,
        "override_basis": {k: v for k, v in manual_basis.items() if k != "basis_scope"},
        "basis_scope": manual_basis.get("basis_scope", "manual_inputs"),
        "valuation_basis": basis,
        "overrides": overrides,
        "effective_inputs": effective_inputs,
        "comparison_price": {**effective_inputs["price"], "as_of": price_as_of,
                             "source": price_source, "original_price": original_price},
        "assumptions": assumptions,
        "forecast": forecast,
        "valuation": valuation,
        "warnings": warnings,
        "summary": summary,
        "refresh_recommended": is_refresh_recommended(profile, now),
        "model_notes": [
            "市值仅展示，不参与估值计算。",
            "当前估值判断使用未过期年度情景的 EPS；基准财年过旧时暂停判断。",
            "年度情景没有明确目标日期，不代表未来固定一年至四年的持有期，因此不输出 CAGR。",
            "“偏高/偏低”仅表示相对你填写的盈利与 PE 区间假设，不代表绝对价值判断。",
            "预测期内总股本保持不变，不包含分红、回购、稀释或汇率收益。",
            "15x/20x 是参考表默认假设，不构成投资建议。",
        ],
    }


def _current_comparison_quote(
    security: Security, market: Mapping[str, Any] | None, *, now: datetime | None,
) -> dict[str, Any] | None:
    quote = (market or {}).get("quote") or {}
    price, stamp = number(quote.get("price")), parse_time(quote.get("as_of"))
    current = utc(now or utc_now())
    if ((market or {}).get("status") != "ready" or not quote.get("valid")
            or price is None or price <= 0 or stamp is None or stamp > current
            or quote.get("currency") != security.currency or quote.get("price_basis") != "raw"
            or not quote.get("source")):
        return None
    age = quote_session_age(security.market, stamp, current)
    if age is None or age > 1:
        return None
    return {"price": price, "as_of": stamp, "source": quote["source"]}


def _missing_base_fields(
    fiscal_year: int | None,
    price: float | None,
    revenue: float | None,
    net_income: float | None,
    shares_outstanding: float | None,
) -> list[str]:
    missing = []
    if fiscal_year is None:
        missing.append("基准财年")
    if price is None or price <= 0:
        missing.append("当前价")
    if revenue is None or revenue <= 0:
        missing.append("营收")
    if net_income is None:
        missing.append("净利润")
    if shares_outstanding is None or shares_outstanding <= 0:
        missing.append("总股本")
    return missing


def _valuation_comparison(
    *,
    year: int | None,
    current_price: float | None,
    eps: float | None,
    pe_low: float,
    pe_high: float,
    price_low: float | None,
    price_high: float | None,
) -> dict[str, Any]:
    unavailable = {
        "current_implied_pe": None,
        "price_change_low": None,
        "price_change_high": None,
        "valuation_status": "unavailable",
        "valuation_label": "暂无法判断",
        "valuation_reason": "缺少有效当前价或正的预测 EPS，暂不能比较当前估值。",
    }
    if (
        current_price is None
        or current_price <= 0
        or eps is None
        or eps <= 0
        or price_low is None
        or price_high is None
    ):
        return unavailable

    implied_pe = current_price / eps
    price_change_low = price_low / current_price - 1
    price_change_high = price_high / current_price - 1
    year_label = str(year) if year is not None else "该年度"
    basis = (
        f"当前价 {current_price:.2f} ÷ {year_label} 年预测 EPS {eps:.2f} "
        f"= {implied_pe:.2f}x 隐含 PE"
    )
    assumption_range = f"你设定的 {pe_low:.2f}x–{pe_high:.2f}x PE 区间"

    if current_price < price_low:
        return {
            "current_implied_pe": implied_pe,
            "price_change_low": price_change_low,
            "price_change_high": price_change_high,
            "valuation_status": "below_range",
            "valuation_label": "当前价偏低",
            "valuation_reason": f"{basis}，低于{assumption_range}。",
        }
    if current_price > price_high:
        return {
            "current_implied_pe": implied_pe,
            "price_change_low": price_change_low,
            "price_change_high": price_change_high,
            "valuation_status": "above_range",
            "valuation_label": "当前价偏高",
            "valuation_reason": f"{basis}，高于{assumption_range}。",
        }
    return {
        "current_implied_pe": implied_pe,
        "price_change_low": price_change_low,
        "price_change_high": price_change_high,
        "valuation_status": "within_range",
        "valuation_label": "当前价位于合理区间",
        "valuation_reason": f"{basis}，位于{assumption_range}内。",
    }


def _current_valuation(
    forecast: list[dict[str, Any]], current_price: float | None
) -> dict[str, Any]:
    row = next((item for item in forecast if item["valuation_status"] in {
        "basis_unknown", "currency_mismatch"
    } or (not item.get("historical") and item["valuation_status"] != "unavailable")), None)
    if row is None:
        return {
            "basis": "current_or_future_annual_scenario",
            "year": None,
            "current_price": current_price,
            "eps": None,
            "pe_low": None,
            "pe_high": None,
            "price_low": None,
            "price_high": None,
            "current_implied_pe": None,
            "price_change_low": None,
            "price_change_high": None,
            "status": "unavailable",
            "label": "暂无法判断",
            "reason": "缺少有效基准财年、当前价或正的年度预测 EPS，暂不能判断当前估值。",
        }
    return {
        "basis": "current_or_future_annual_scenario",
        "year": row["year"],
        "current_price": current_price,
        "eps": row["eps"],
        "pe_low": row["pe_low"],
        "pe_high": row["pe_high"],
        "price_low": row["price_low"],
        "price_high": row["price_high"],
        "current_implied_pe": row["current_implied_pe"],
        "price_change_low": row["price_change_low"],
        "price_change_high": row["price_change_high"],
        "status": row["valuation_status"],
        "label": row["valuation_label"],
        "reason": row["valuation_reason"],
    }
