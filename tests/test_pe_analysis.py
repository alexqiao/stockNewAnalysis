from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from trade_news_analysis.models import PEAnalysisProfile, Security
from trade_news_analysis.schemas import PEAnalysisUpdate
from trade_news_analysis.services.pe_analysis import (
    analysis_response,
    apply_snapshot,
    apply_update,
    calculate_forecast,
    default_assumptions,
    is_refresh_recommended,
    record_refresh_error,
)
from trade_news_analysis.services.providers import FundamentalSnapshot

USD_COMMON = {
    "reporting_currency": "USD", "quote_currency": "USD", "amount_unit": "units",
    "net_income_basis": "common_stockholders", "share_count_type": "current_outstanding",
    "share_count_unit": "ordinary", "quote_share_unit": "ordinary",
}


def test_refresh_failure_does_not_renew_confirmed_price() -> None:
    old = datetime(2026, 9, 1, tzinfo=UTC)
    profile = PEAnalysisProfile(
        source_price=100, source_fetched_at=old, assumptions=default_assumptions(),
    )
    security = Security(market="US", symbol="TEST", name="Test", currency="USD")
    record_refresh_error(profile, RuntimeError("unavailable"), old + timedelta(days=7))
    assert analysis_response(security, profile)["summary"]["price_as_of"] == old

    payload = PEAnalysisUpdate.model_validate({
        "overrides": {"price": 120}, "assumptions": default_assumptions(),
    })
    apply_update(profile, payload)
    confirmed = profile.manual_price_updated_at
    assert confirmed is not None
    record_refresh_error(profile, RuntimeError("unavailable"), confirmed + timedelta(days=7))
    summary = analysis_response(security, profile)["summary"]
    assert summary["price_as_of"] == confirmed
    assert summary["price_provenance"] == "manual"

    apply_update(profile, PEAnalysisUpdate.model_validate({
        "overrides": {}, "assumptions": default_assumptions(),
    }))
    assert profile.manual_price_updated_at is None
    assert analysis_response(security, profile)["summary"]["price_as_of"] == old


def amd_assumptions() -> list[dict[str, float | int | None]]:
    return [
        {
            "year_offset": offset,
            "revenue_growth": 0.27,
            "net_income_growth": growth,
            "pe_low": 15.0,
            "pe_high": 20.0,
        }
        for offset, growth in enumerate([1.13, 0.3, 0.3, 0.3], 1)
    ]


def test_calculate_forecast_ties_to_amd_reference_workbook() -> None:
    status, rows, warnings = calculate_forecast(
        fiscal_year=2024,
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
        current_price=150.77,
        revenue=25_796_000_000,
        net_income=3_910_465_642,
        shares_outstanding=1_616_000_000,
        assumptions=amd_assumptions(),
        basis=USD_COMMON,
    )

    assert status == "ready"
    assert any("目标日期" in warning for warning in warnings)
    assert rows[0]["cagr_low"] is None
    assert rows[0]["current_implied_pe"] == pytest.approx(
        150.77 / (3_910_465_642 * 2.13 / 1_616_000_000)
    )
    assert rows[0]["valuation_status"] == "above_range"
    assert rows[0]["valuation_label"] == "当前价偏高"
    assert rows[-1]["revenue"] == pytest.approx(67_106_911_592.36)
    assert rows[-1]["eps"] == pytest.approx(11.32391963054432)
    assert rows[-1]["price_low"] == pytest.approx(169.85879445816482)
    assert rows[-1]["price_high"] == pytest.approx(226.47839261088643)
    assert rows[-1]["cagr_low"] is None
    assert rows[-1]["cagr_high"] is None


def test_analysis_response_prefers_manual_overrides() -> None:
    security = Security(
        id=1,
        market="US",
        exchange="NASDAQ",
        symbol="AMD",
        name="Advanced Micro Devices",
        currency="USD",
    )
    profile = PEAnalysisProfile(
        security_id=1,
        source_fiscal_year=2024,
        source_price=100,
        source_revenue=1_000,
        source_net_income=100,
        source_shares_outstanding=100,
        price_override=80,
        source_basis=USD_COMMON,
        assumptions=[
            {**item, "revenue_growth": 0.1, "net_income_growth": 0.1}
            for item in default_assumptions()
        ],
    )

    result = analysis_response(security, profile, now=datetime(2025, 1, 1, tzinfo=UTC))

    assert result["effective_inputs"]["price"] == {
        "value": 80,
        "provenance": "manual",
    }
    assert result["effective_inputs"]["revenue"]["provenance"] == "auto"
    assert result["forecast"][0]["year"] == 2025
    assert result["valuation"]["basis"] == "current_or_future_annual_scenario"
    assert result["valuation"]["year"] == 2025
    assert result["summary"]["valuation_label"] == result["valuation"]["label"]


@pytest.mark.parametrize(
    ("current_price", "expected_status", "expected_label"),
    [
        (10, "below_range", "当前价偏低"),
        (17, "within_range", "当前价位于合理区间"),
        (25, "above_range", "当前价偏高"),
    ],
)
def test_current_price_is_compared_with_forward_pe_range(
    current_price: float, expected_status: str, expected_label: str
) -> None:
    complete = [
        {**item, "revenue_growth": 0.0, "net_income_growth": 0.0}
        for item in default_assumptions()
    ]

    status, rows, warnings = calculate_forecast(
        fiscal_year=2024,
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
        current_price=current_price,
        revenue=1_000,
        net_income=100,
        shares_outstanding=100,
        assumptions=complete,
        basis=USD_COMMON,
    )

    assert status == "ready"
    assert any("目标日期" in warning for warning in warnings)
    assert rows[0]["current_implied_pe"] == pytest.approx(current_price)
    assert rows[0]["price_change_low"] == pytest.approx(15 / current_price - 1)
    assert rows[0]["price_change_high"] == pytest.approx(20 / current_price - 1)
    assert rows[0]["valuation_status"] == expected_status
    assert rows[0]["valuation_label"] == expected_label
    assert "隐含 PE" in rows[0]["valuation_reason"]


def test_negative_earnings_and_missing_inputs_are_guarded() -> None:
    complete = [
        {**item, "revenue_growth": 0.1, "net_income_growth": 0.1}
        for item in default_assumptions()
    ]
    status, rows, warnings = calculate_forecast(
        fiscal_year=2024,
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
        current_price=100,
        revenue=1_000,
        net_income=-100,
        shares_outstanding=100,
        assumptions=complete,
        basis=USD_COMMON,
    )
    assert status == "not_applicable"
    assert all(row["eps"] < 0 for row in rows)
    assert all(row["price_low"] is None and row["cagr_low"] is None for row in rows)
    assert all(row["valuation_status"] == "unavailable" for row in rows)
    assert any("EPS 非正" in warning for warning in warnings)

    missing_status, _, missing_warnings = calculate_forecast(
        fiscal_year=2024,
        as_of=datetime(2025, 1, 1, tzinfo=UTC),
        current_price=0,
        revenue=0,
        net_income=10,
        shares_outstanding=0,
        assumptions=complete,
        basis=USD_COMMON,
    )
    assert missing_status == "needs_data"
    assert any("当前价" in warning and "营收" in warning for warning in missing_warnings)


def test_refresh_recommendation_uses_24_hour_ttl() -> None:
    now = datetime(2026, 8, 23, 12, tzinfo=UTC)
    profile = PEAnalysisProfile(
        security_id=1,
        assumptions=default_assumptions(),
        source_attempted_at=now - timedelta(hours=23),
    )
    assert not is_refresh_recommended(profile, now)
    profile.source_attempted_at = now - timedelta(hours=24)
    assert is_refresh_recommended(profile, now)


@pytest.mark.parametrize("base_year", [2024, 2027])
def test_old_or_future_base_year_cannot_claim_current_valuation(base_year: int) -> None:
    security = Security(id=1, market="US", symbol="TEST", name="Test", currency="USD")
    profile = PEAnalysisProfile(
        security_id=1, source_fiscal_year=base_year, source_price=10,
        source_basis=USD_COMMON,
        source_revenue=1000, source_net_income=100, source_shares_outstanding=100,
        assumptions=[{**item, "revenue_growth": 0.1, "net_income_growth": 0.1}
                     for item in default_assumptions()],
    )
    result = analysis_response(security, profile, now=datetime(2026, 10, 22, tzinfo=UTC))
    assert result["status"] == "needs_data"
    assert result["valuation"]["status"] == "unavailable"
    assert result["summary"]["valuation_status"] == "unavailable"
    assert all(row["price_low"] is not None for row in result["forecast"])
    assert all(row["valuation_status"] == "unavailable" for row in result["forecast"])
    assert all(row["cagr_low"] is None for row in result["forecast"])
    assert any("基准财年" in warning for warning in result["warnings"])


def test_annual_offsets_do_not_invent_remaining_holding_periods() -> None:
    complete = [{**item, "revenue_growth": 0.1, "net_income_growth": 0.1}
                for item in default_assumptions()]
    status, rows, warnings = calculate_forecast(
        fiscal_year=2025, current_price=10, revenue=1000, net_income=100,
        shares_outstanding=100, assumptions=complete,
        basis=USD_COMMON,
        as_of=datetime(2026, 12, 30, tzinfo=UTC),
    )
    assert status == "ready"
    assert rows[0]["year"] == 2026
    assert rows[0]["price_low"] == pytest.approx(16.5)
    assert all(row["target_date"] is None for row in rows)
    assert all(row["time_basis"] == "missing_target_date" for row in rows)
    assert all(row["cagr_low"] is None and row["cagr_high"] is None for row in rows)
    assert any("年度序号不等于剩余持有年数" in warning for warning in warnings)


def _market_quote(**changes: Any) -> dict[str, Any]:
    return {"status": "ready", "quote": {
        "price": 18, "as_of": "2026-09-16T20:00:00+00:00", "valid": True,
        "currency": "USD", "price_basis": "raw", "source": "fixture daily close", **changes,
    }}


def _comparison_profile(**changes: Any) -> PEAnalysisProfile:
    return PEAnalysisProfile(**{
        "source_fiscal_year": 2025, "source_price": 100,
        "source_basis": USD_COMMON,
        "source_fetched_at": datetime(2026, 8, 1, tzinfo=UTC), "source_name": "old fundamentals",
        "source_revenue": 1000, "source_net_income": 100, "source_shares_outstanding": 100,
        "source_status": "ready", "assumptions": [
            {**item, "revenue_growth": 0, "net_income_growth": 0}
            for item in default_assumptions()], **changes,
    })


def test_current_market_price_replaces_older_comparison_but_keeps_provenance() -> None:
    security = Security(market="US", symbol="TEST", currency="USD")
    profile = _comparison_profile()
    result = analysis_response(security, profile, market_data=_market_quote(),
                               now=datetime(2026, 9, 16, 22, tzinfo=UTC))
    assert result["effective_inputs"]["price"] == {"value": 18, "provenance": "market"}
    assert result["summary"]["valuation_status"] == "within_range"
    assert result["summary"]["price_as_of"] == datetime(2026, 9, 16, 20, tzinfo=UTC)
    assert result["summary"]["price_source"] == "fixture daily close"
    assert result["comparison_price"]["original_price"]["value"] == 100
    assert result["source_data"]["price"] == profile.source_price == 100


@pytest.mark.parametrize("quote_changes", [
    {"currency": "HKD"}, {"price_basis": "split_adjusted"}, {"valid": False},
    {"as_of": "2026-09-18T20:00:00+00:00"}, {"as_of": "2026-09-10T20:00:00+00:00"},
    {"as_of": None}, {"price": 0}, {"price": float("nan")}, {"source": ""},
])
def test_invalid_market_quote_cannot_replace_original_valuation_price(
    quote_changes: dict[str, Any],
) -> None:
    result = analysis_response(Security(market="US", symbol="TEST", currency="USD"),
        _comparison_profile(), market_data=_market_quote(**quote_changes),
        now=datetime(2026, 9, 16, 22, tzinfo=UTC))
    assert result["effective_inputs"]["price"] == {"value": 100, "provenance": "auto"}


@pytest.mark.parametrize("confirmed,expected", [
    (datetime(2026, 9, 15, 20, tzinfo=UTC), 18),
    (datetime(2026, 9, 16, 21, tzinfo=UTC), 120),
])
def test_price_comparison_respects_newer_manual_confirmation(
    confirmed: datetime, expected: int,
) -> None:
    result = analysis_response(Security(market="US", symbol="TEST", currency="USD"),
        _comparison_profile(price_override=120, manual_price_updated_at=confirmed),
        market_data=_market_quote(), now=datetime(2026, 9, 16, 22, tzinfo=UTC))
    assert result["summary"]["current_price"] == expected
    assert result["overrides"]["price"] == 120
    assert result["comparison_price"]["original_price"]["value"] == 120


def test_available_price_does_not_claim_missing_financials_are_ready() -> None:
    result = analysis_response(Security(market="US", symbol="TEST", currency="USD"),
        None, market_data=_market_quote(), now=datetime(2026, 9, 16, 22, tzinfo=UTC))
    assert result["status"] == "needs_data"
    assert result["summary"]["current_price"] == 18
    assert result["summary"]["valuation_status"] == "unavailable"
    assert result["summary"]["price_provenance"] == "market"


@pytest.mark.parametrize(("basis", "status", "eps"), [
    ({"reporting_currency": "CNY", "quote_currency": "HKD"}, "currency_mismatch", None),
    ({"reporting_currency": "CNY", "quote_currency": "HKD", "fx_rate": 1.1},
     "currency_mismatch", None),
    ({"reporting_currency": "CNY", "quote_currency": "HKD", "fx_rate": 1.1,
      "fx_date": "2026-08-01", "fx_source": "dated fixing"}, "ready", 1.1),
    ({"quote_share_unit": "adr", "adr_ratio": 8}, "ready", 8),
    ({"quote_share_unit": "adr", "adr_ratio": 8, "share_count_unit": "adr_equivalent"},
     "ready", 1),
    ({"quote_share_unit": "adr"}, "basis_unknown", None),
    ({"quote_share_unit": "adr", "adr_ratio": 8, "share_count_unit": None}, "basis_unknown", None),
    ({"share_count_type": "weighted_average_diluted"}, "basis_unknown", None),
    ({"amount_unit": "thousands"}, "ready", 1000),
    ({"amount_unit": None}, "basis_unknown", None),
    ({"net_income_basis": None}, "basis_unknown", None),
])
def test_pe_snapshot_uses_comparable_profit_and_quoted_shares(
    basis: dict[str, Any], status: str, eps: float | None,
) -> None:
    metadata = {**USD_COMMON, **basis}
    security = Security(market="HK", symbol="EXAMPLE", currency=metadata["quote_currency"])
    now = datetime(2026, 9, 1, tzinfo=UTC)
    profile = _comparison_profile()
    snapshot = FundamentalSnapshot(2025, 18, 1800, 100, 1000, 100, **metadata)
    apply_snapshot(profile, snapshot, now)
    result = analysis_response(security, profile, now=now)
    assert result["status"] == status
    assert result["source_basis"]["reporting_currency"] == snapshot.reporting_currency
    if eps is None:
        assert result["valuation"]["status"] == result["summary"]["valuation_status"] == status
        assert result["valuation"]["label"] in {"币种不一致", "口径未知"}
        for row in result["forecast"]:
            assert row["eps"] is row["price_low"] is row["price_high"] is None
            assert row["price_change_low"] is row["current_implied_pe"] is None
    else:
        assert result["valuation"]["eps"] == pytest.approx(eps)
        assert result["valuation"]["price_low"] == pytest.approx(eps * 15)
        assert result["valuation"]["current_implied_pe"] == pytest.approx(18 / eps)


def test_legacy_assumptions_and_unconfirmed_manual_amounts_remain_readable() -> None:
    security = Security(market="US", symbol="TEST", currency="USD")
    now = datetime(2026, 9, 1, tzinfo=UTC)
    profile = _comparison_profile(source_basis=None)
    legacy = analysis_response(security, profile, now=now)
    assert legacy["assumptions"] == profile.assumptions
    assert legacy["source_data"]["net_income"] == 100
    assert legacy["status"] == "basis_unknown" and legacy["summary"]["price_low"] is None
    profile.source_basis = USD_COMMON
    update = {"overrides": {"net_income": 110}, "assumptions": profile.assumptions}
    apply_update(profile, PEAnalysisUpdate.model_validate(update))
    assert analysis_response(security, profile, now=now)["status"] == "basis_unknown"
    apply_update(profile, PEAnalysisUpdate.model_validate({**update, "override_basis": USD_COMMON}))
    result = analysis_response(security, profile, now=now)
    assert result["valuation"]["eps"] == pytest.approx(1.1)
    profile.price_override = 18
    profile.override_basis = {**USD_COMMON, "quote_currency": "HKD"}
    assert analysis_response(security, profile, now=now)["status"] == "currency_mismatch"


def test_partial_refresh_retains_original_price_and_statement_dates() -> None:
    security = Security(market="US", symbol="TEST", currency="USD")
    now = datetime(2026, 9, 1, tzinfo=UTC)
    profile = _comparison_profile()
    initial = FundamentalSnapshot(2025, 18, 1800, 100, 1000, 100, **USD_COMMON,
                                  financial_period_end="2025-12-31", share_count_as_of="2026-08-01")
    apply_snapshot(profile, initial, now)
    partial = FundamentalSnapshot(None, None, 1810, None, None, 110)
    apply_snapshot(profile, partial, now + timedelta(days=2))
    result = analysis_response(security, profile, now=now + timedelta(days=2))
    assert result["source_data"] == {"fiscal_year": 2025, "price": 18, "market_cap": 1810,
                                     "shares_outstanding": 100, "revenue": 1000, "net_income": 110}
    assert result["source_basis"]["share_count_as_of"] == "2026-08-01"
    assert result["source_basis"]["financial_period_end"] == "2025-12-31"
    assert result["comparison_price"]["as_of"] == now
    assert result["source"]["attempted_at"] == now + timedelta(days=2)
    assert result["source"]["status"] == "partial"
    assert result["status"] == "ready"

    partial = FundamentalSnapshot(2026, 20, None, None, 1300, None,
                                  financial_period_end="2026-06-30")
    apply_snapshot(profile, partial, now + timedelta(days=3))
    assert profile.source_fiscal_year == 2025 and profile.source_revenue == 1000
    assert profile.source_basis["financial_period_end"] == "2025-12-31"
    assert profile.source_price == 20 and "完整营收和净利润" in profile.source_error
