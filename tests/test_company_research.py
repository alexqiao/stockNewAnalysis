from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from trade_news_analysis.company_research_models import (
    CompanyProfileRevision,
    CompanyResearchProfile,
    CompanyResearchSnapshot,
)
from trade_news_analysis.models import Security
from trade_news_analysis.research_data_models import ResearchFinancialFact
from trade_news_analysis.services.company_financials import METRICS, build_fundamentals
from trade_news_analysis.services.company_research import (
    CompanyProfileConflict,
    CompanyProfileInput,
    capture_company_payload,
    capture_company_research,
    read_company_research,
    read_company_research_batch,
    save_company_profile,
)

from .test_research_batch import select_statements

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)


def company(session: Session, symbol: str = "ISRG", *, name: str | None = None) -> Security:
    row = Security(symbol=symbol, market="US", exchange="NASDAQ", name=name or symbol,
                   currency="USD")
    session.add(row)
    session.flush()
    return row


def add_fact(
    session: Session, security: Security, key: str, start: str, end: str, value: float, *,
    unit: str | None = None, available: datetime | None = None, observed: datetime | None = None,
    source: str = "sec_companyfacts", concept: str | None = None,
) -> ResearchFinancialFact:
    identity = uuid4().hex
    row = ResearchFinancialFact(
        fingerprint=identity, security_id=security.id, source=source,
        source_url=f"https://example.test/filing/{identity}",
        concept=concept or "us-gaap:" + METRICS[key][1][0], value=value,
        unit=unit or ("shares" if key == "diluted_shares" else "USD"),
        period_start=date.fromisoformat(start), period_end=date.fromisoformat(end),
        available_at=available or NOW - timedelta(days=10),
        observed_at=observed or NOW - timedelta(days=9), accession=identity,
    )
    session.add(row)
    session.flush()
    return row


def add_comparable_facts(session: Session, security: Security) -> None:
    for key in METRICS:
        for start, end, value in [
            ("2025-07-01", "2025-09-30", 100),
            ("2026-04-01", "2026-06-30", 110),
            ("2026-07-01", "2026-09-30", 120 if key != "diluted_shares" else 90),
            ("2024-01-01", "2024-12-31", 400),
            ("2025-01-01", "2025-12-31", 450 if key != "diluted_shares" else 390),
        ]:
            add_fact(session, security, key, start, end, value)


def metric(state: dict[str, Any], key: str) -> dict[str, Any]:
    return next(row for row in state["fundamentals"]["metrics"] if row["key"] == key)


@pytest.mark.parametrize("symbol", ["ISRG", "NVDA", "RKLB"])
def test_company_observations_use_comparable_periods_without_inventing_holding_reason(
    session: Session, symbol: str,
) -> None:
    security = company(session, symbol)
    add_comparable_facts(session, security)
    state = read_company_research(session, security, now=NOW)
    revenue = metric(state, "revenue")
    assert revenue["quarter"]["yoy"]["change_pct"] == pytest.approx(20)
    assert revenue["quarter"]["previous"]["change_pct"] == pytest.approx(100 / 11)
    assert revenue["annual"]["yoy"]["change_pct"] == pytest.approx(12.5)
    assert revenue["quarter"]["latest"]["period_start"] == "2026-07-01"
    assert revenue["quarter"]["latest"]["source_url"].startswith("https://example.test/")
    assert state["fundamentals"]["status"] == "supporting"
    assert "同比 +20.0%" in state["fundamentals"]["summary"]
    assert len(state["fundamentals"]["review_questions"]) == 3
    assert state["profile"]["payload"]["holding_reason"] == ""
    assert state["thesis"]["status"] == "not_recorded"
    assert session.scalar(select(func.count()).select_from(CompanyResearchProfile)) == 0
    assert session.scalar(select(func.count()).select_from(CompanyResearchSnapshot)) == 0


@pytest.mark.parametrize("current,signal", [
    (-10, "supporting"), (-30, "weakening"), (5, "supporting"),
])
def test_loss_comparison_reports_amount_changes_without_misleading_growth(
    session: Session, current: float, signal: str,
) -> None:
    security = company(session, "RKLB")
    add_fact(session, security, "net_income", "2025-07-01", "2025-09-30", -20)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", current)
    state = read_company_research(session, security, now=NOW, pe={"status": "ready"})
    comparison = metric(state, "net_income")["quarter"]["yoy"]
    assert comparison["change_pct"] is None
    assert comparison["change"] == current + 20
    assert comparison["signal"] == signal
    assert "基期非正" in state["fundamentals"]["summary"]
    if current <= 0:
        assert state["valuation"]["status"] == "not_applicable"
        assert state["valuation"]["pe"] is None


def test_partial_or_conflicting_operating_signals_do_not_claim_complete_support(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", 80,
             available=NOW - timedelta(days=1), observed=NOW)
    state = read_company_research(session, security, now=NOW)
    assert state["fundamentals"]["status"] == "mixed"
    assert any("净利润走弱" in item for item in state["fundamentals"]["review_questions"])
    empty = read_company_research(session, company(session, "EMPTY"), now=NOW)
    assert empty["fundamentals"]["status"] == "insufficient_data"
    assert len(empty["fundamentals"]["review_questions"]) == 3


def test_ytd_and_instant_share_counts_cannot_masquerade_as_quarterly_metrics(
    session: Session,
) -> None:
    security = company(session)
    add_fact(session, security, "operating_cash_flow", "2026-01-01", "2026-09-30", 900)
    add_fact(session, security, "diluted_shares", "2026-07-01", "2026-09-30", 100,
             concept="us-gaap:CommonStockSharesOutstanding")
    state = read_company_research(session, security, now=NOW)
    assert metric(state, "operating_cash_flow")["quarter"]["latest"] is None
    assert metric(state, "diluted_shares")["quarter"]["latest"] is None


@pytest.mark.parametrize("difference", ["unit", "source", "concept", "gap"])
def test_comparisons_never_cross_units_sources_concepts_or_missing_quarters(
    session: Session, difference: str,
) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120)
    extra: dict[str, Any] = {}
    if difference == "unit":
        extra["unit"] = "CNY"
    elif difference == "source":
        extra["source"] = "other"
    elif difference == "concept":
        extra["concept"] = "us-gaap:Revenues"
    prior_start, prior_end = ("2025-07-01", "2025-09-30") if difference != "gap" else (
        "2026-01-01", "2026-03-31"
    )
    add_fact(session, security, "revenue", prior_start, prior_end, 100, **extra)
    period = metric(read_company_research(session, security, now=NOW), "revenue")["quarter"]
    assert period["yoy"]["status"] == "unknown"
    assert period["previous"]["status"] == "unknown"


def test_multiple_current_currency_values_are_explicitly_ambiguous(session: Session) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 850, unit="CNY")
    period = metric(read_company_research(session, security, now=NOW), "revenue")["quarter"]
    assert period["status"] == "insufficient_data"
    assert period["yoy"]["status"] == "unknown" and period["alternatives"]
    assert "需确认口径" in period["yoy"]["note"]
    assert "需确认口径" in period["previous"]["note"]


def test_future_publication_observation_and_financial_period_are_never_visible(
    session: Session,
) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 999,
             available=NOW + timedelta(days=1))
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 888,
             observed=NOW + timedelta(days=1))
    add_fact(session, security, "revenue", "2026-10-01", "2026-12-31", 777)
    period = metric(read_company_research(session, security, now=NOW), "revenue")["quarter"]
    assert period["latest"]["value"] == 120
    assert len(period["history"]) == 1


def test_restatement_is_point_in_time_and_replaces_only_same_period(session: Session) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    old = read_company_research(session, security, now=NOW)
    revised = add_fact(session, security, "revenue", "2025-07-01", "2025-09-30", 110,
                       available=NOW + timedelta(days=1), observed=NOW + timedelta(days=1))
    assert read_company_research(session, security, now=NOW)["input_hash"] == old["input_hash"]
    state = read_company_research(session, security, now=NOW + timedelta(days=2))
    comparison = metric(state, "revenue")["quarter"]["yoy"]
    assert comparison["change_pct"] == pytest.approx(100 / 11)
    assert comparison["baseline"]["fact_id"] == revised.id
    assert comparison["baseline"]["revisions_count"] == 2


def test_profile_cas_history_idempotency_and_caller_transaction(session: Session) -> None:
    security = company(session)
    session.commit()
    profile = CompanyProfileInput(
        holding_reason="手术量增长与经常性收入", key_assumptions=["需求持续"],
    )
    saved = save_company_profile(session, security, profile, 0, now=NOW)
    assert saved["revision"] == 1 and saved["status"] == "recorded"
    assert save_company_profile(session, security, profile, 1, now=NOW)["revision"] == 1
    with pytest.raises(CompanyProfileConflict):
        save_company_profile(session, security, CompanyProfileInput(holding_reason="overwrite"), 0)
    assert session.scalar(select(func.count()).select_from(CompanyProfileRevision)) == 1
    assert read_company_research(session, security, now=NOW - timedelta(seconds=1))[
        "profile"]["status"] == "unfilled"
    session.rollback()
    assert session.scalar(select(func.count()).select_from(CompanyResearchProfile)) == 0


@pytest.mark.parametrize("threshold,status", [(10, "conditions_met"), (30, "review_required")])
def test_explicit_checkpoint_is_evaluated_against_actual_period(
    session: Session, threshold: float, status: str,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    save_company_profile(session, security, CompanyProfileInput.model_validate({
        "holding_reason": "增长持续", "checkpoints": [{"metric": "revenue", "period": "quarter",
        "measure": "yoy_pct", "operator": "gte", "threshold": threshold, "rationale": "用户条件"}],
    }), 0, now=NOW)
    state = read_company_research(session, security, now=NOW)
    assert state["thesis"]["status"] == status
    check = state["thesis"]["checkpoints"][0]
    assert check["actual"] == pytest.approx(20)
    assert check["period_end"] == "2026-09-30"
    assert check["evidence"]["source_url"]
    if status == "conditions_met":
        assert "在所列已披露期间" in state["thesis"]["note"]


def test_value_threshold_requires_matching_units_and_missing_facts_are_unknown(
    session: Session,
) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120)
    save_company_profile(session, security, CompanyProfileInput.model_validate({"checkpoints": [
        {"metric": "revenue", "period": "quarter", "measure": "value", "operator": "gte",
         "threshold": 100, "unit": "CNY"},
        {"metric": "revenue", "period": "quarter", "measure": "value", "operator": "gte",
         "threshold": 100, "unit": "USD"},
        {"metric": "operating_cash_flow", "period": "quarter", "measure": "yoy_pct",
         "operator": "gte", "threshold": 0},
    ]}), 0, now=NOW)
    thesis = read_company_research(session, security, now=NOW)["thesis"]
    assert thesis["status"] == "insufficient_data"
    assert [row["status"] for row in thesis["checkpoints"]] == ["unknown", "met", "unknown"]
    with pytest.raises(ValidationError):
        CompanyProfileInput.model_validate({"checkpoints": [{"metric": "revenue",
            "period": "quarter", "measure": "value", "operator": "gte",
            "threshold": float("nan")}]})


@pytest.mark.parametrize("kind", ["name", "metadata", "profile", "research_asset"])
def test_funds_never_receive_company_operating_or_pe_verdicts(session: Session, kind: str) -> None:
    security = company(session, "FUND", name="Example ETF" if kind == "name" else "Example")
    if kind == "metadata":
        security.provider_data = {"quoteType": "ETF"}
    elif kind == "profile":
        save_company_profile(session, security, CompanyProfileInput(asset_kind="fund"), 0, now=NOW)
    elif kind == "research_asset":
        security.provider_data = {"research_asset": True}
    add_comparable_facts(session, security)
    state = read_company_research(session, security, now=NOW, pe={"status": "ready"})
    assert state["fundamentals"]["status"] == "not_applicable"
    assert state["valuation"]["status"] == "not_applicable"
    assert state["valuation"]["pe"] is None


def test_snapshot_ignores_quote_time_and_age_but_preserves_material_revisions(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    pe: dict[str, Any] = {"status": "ready", "effective_inputs": {"price": {"value": 100},
          "net_income": {"value": 450}}, "assumptions": [{"net_income_growth": .1}],
          "summary": {"price_as_of": NOW}}
    first = capture_company_research(session, security, now=NOW, pe=pe)
    session.commit()
    unchanged = read_company_research(session, security, now=NOW + timedelta(days=100), pe={
        **pe, "effective_inputs": {**pe["effective_inputs"], "price": {"value": 140}},
        "summary": {"price_as_of": NOW + timedelta(days=100)},
    })
    assert unchanged["changes"]["status"] == "unchanged"
    assert capture_company_payload(session, security, unchanged).id == first.id
    save_company_profile(session, security, CompanyProfileInput(holding_reason="新增人工理由"),
                         0, now=NOW + timedelta(days=1))
    second = capture_company_research(session, security, now=NOW + timedelta(days=2), pe=pe)
    assert second.id != first.id
    assert first.payload["profile"]["payload"]["holding_reason"] == ""
    assert second.payload["changes"]["items"] == ["用户持有逻辑或量化条件已修订"]
    session.rollback()
    assert session.scalar(select(func.count()).select_from(CompanyResearchSnapshot)) == 1


def test_valuation_uses_existing_assumptions_without_inventing_non_pe_values(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    pe = {"status": "ready", "summary": {"valuation_price_low": 90,
          "valuation_price_high": 120, "price_as_of": NOW}}
    state = read_company_research(session, security, now=NOW, pe=pe)
    assert state["valuation"]["pe"] == pe
    assert state["valuation"]["method_source"] == "existing_pe_profile"
    save_company_profile(session, security, CompanyProfileInput(valuation_method="dcf",
                         valuation_assumptions="用户需要检验现金流持续性"), 0, now=NOW)
    state = read_company_research(session, security, now=NOW, pe=pe)
    assert state["valuation"]["status"] == "scenario_only"
    assert state["valuation"]["pe"] is None


def test_batch_uses_three_query_groups_for_one_twenty_and_hundred_companies(
    session: Session,
) -> None:
    securities = [company(session, f"BATCH{i}") for i in range(100)]
    session.commit()
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    counts = []
    for size in (1, 20, 100):
        with select_statements(engine) as statements:
            result = read_company_research_batch(session, securities[:size], now=NOW)
        assert len(result) == size
        counts.append(len(statements))
    assert counts == [3, 3, 3]


def test_partial_observations_preserve_known_improvement_with_explicit_coverage(
    session: Session,
) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2025-07-01", "2025-09-30", 100)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120)
    state = read_company_research(session, security, now=NOW)
    financial = state["fundamentals"]
    assert financial["status"] == "partial"
    assert financial["operating_signal"] == "supporting"
    assert financial["coverage"] == {"comparable": 1, "total": 4}
    assert "收入同比 +20.0%" in financial["summary"] and "1/4" in financial["summary"]
    assert len(financial["gaps"]) == 3


def test_more_recent_annual_period_takes_precedence_over_old_quarter(session: Session) -> None:
    security = company(session)
    add_fact(session, security, "net_income", "2024-07-01", "2024-09-30", -20)
    add_fact(session, security, "net_income", "2024-01-01", "2024-12-31", 50)
    add_fact(session, security, "net_income", "2025-01-01", "2025-12-31", 100)
    state = read_company_research(session, security, now=NOW, pe={"status": "ready"})
    assert "2025-12-31 的年度净利润同比 +100.0%" in state["fundamentals"]["summary"]
    assert state["valuation"]["status"] == "ready"


def test_full_coverage_marks_cross_period_and_shows_denominator(session: Session) -> None:
    security = company(session)
    for key in ("revenue", "net_income", "diluted_shares", "operating_cash_flow"):
        start, end = ("01-01", "03-31") if key == "operating_cash_flow" else ("07-01", "09-30")
        for year, value in [(2025, 1), (2026, 100)]:
            add_fact(session, security, key, f"{year}-{start}", f"{year}-{end}", value)
    result = read_company_research(session, security, now=NOW)["fundamentals"]
    assert result["period_alignment"]["cross_period"]
    for text in ("4/4，跨期", "经营现金流 2026-03-31", "收入 2026-09-30", "+9900.0%",
                 "本期 100.00 USD", "基数 1.00 USD", "小基数"):
        assert text in result["summary"]


def test_snapshot_captures_restatement_and_same_latest_inputs_are_idempotent(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    original = capture_company_research(session, security, now=NOW)
    session.commit()
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 130,
             available=NOW + timedelta(days=1), observed=NOW + timedelta(days=1))
    revised = capture_company_research(session, security, now=NOW + timedelta(days=2))
    assert revised.id != original.id
    assert revised.payload["changes"]["items"] == ["收入的事实、期间或比较依据已变化"]
    repeated = capture_company_research(session, security, now=NOW + timedelta(days=3))
    assert repeated.id == revised.id
    assert metric(original.payload, "revenue")["quarter"]["latest"]["value"] == 120
    state = read_company_research(session, security, now=NOW + timedelta(days=3))
    assert len(state["history"]) == 2
    assert state["latest_snapshot"]["changes"] == revised.payload["changes"]["items"]
    assert state["latest_snapshot"]["summary"] == revised.payload["fundamentals"]["summary"]


@pytest.mark.parametrize("comparison", ["yoy", "previous"])
@pytest.mark.parametrize("difference", ["concept", "source", "unit"])
def test_baseline_conflicts_block_changes_and_never_certify_a_growth_checkpoint(
    session: Session, comparison: str, difference: str,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    extra: dict[str, Any] = {}
    if difference == "concept":
        extra["concept"] = "us-gaap:SalesRevenueNet"
    elif difference == "source":
        extra["source"] = "conflicting_source"
    else:
        extra["unit"] = "CNY"
    start, end = ("2025-07-01", "2025-09-30") if comparison == "yoy" else (
        "2026-04-01", "2026-06-30"
    )
    add_fact(session, security, "revenue", start, end, 200, **extra)
    save_company_profile(session, security, CompanyProfileInput.model_validate({"checkpoints": [{
        "metric": "revenue", "period": "quarter", "measure": "yoy_pct", "operator": "gte",
        "threshold": 10,
    }]}), 0, now=NOW)
    state = read_company_research(session, security, now=NOW)
    period = metric(state, "revenue")["quarter"]
    assert period[comparison]["status"] == "unknown"
    assert period[comparison]["change_pct"] is None
    assert period[comparison]["alternatives"]
    if comparison == "yoy":
        assert state["thesis"]["checkpoints"][0]["status"] == "unknown"
        assert state["thesis"]["status"] == "insufficient_data"


@pytest.mark.parametrize("unit", ["USD/shares", "shares", "USD millions", "percent", "XXX"])
def test_money_metrics_reject_per_share_and_unsupported_units(session: Session, unit: str) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2025-07-01", "2025-09-30", 100, unit=unit)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120, unit=unit)
    state = read_company_research(session, security, now=NOW)
    period = metric(state, "revenue")["quarter"]
    assert period["status"] == "insufficient_data"
    assert period["latest"] is None and period["yoy"] is None
    assert any("不支持的货币单位" in gap for gap in period["gaps"])


def test_source_order_cannot_change_baseline_conflict_or_company_result(session: Session) -> None:
    security = company(session)
    facts = []
    for source, baseline in (("source-a", 100), ("source-b", 110)):
        facts.append(add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120,
                              source=source))
        facts.append(add_fact(session, security, "revenue", "2025-07-01", "2025-09-30", baseline,
                              source=source))
    forward = build_fundamentals(facts, fund=False)
    reverse = build_fundamentals(list(reversed(facts)), fund=False)
    assert forward == reverse
    assert forward["metrics"][0]["quarter"]["yoy"]["status"] == "unknown"


def test_pe_note_explains_actual_scenario_and_its_limits(session: Session) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    pe = {"status": "ready", "security": {"currency": "USD"}, "valuation": {
        "status": "above_range", "year": 2027, "price_low": 90, "price_high": 120,
        "current_price": 150, "label": "当前价偏高",
    }}
    state = read_company_research(session, security, now=NOW, pe=pe)
    note = state["valuation"]["note"]
    assert "2027" in note and "90.00–120.00 USD" in note and "150.00 USD" in note
    assert "当前价偏高" in note and "仅相对所填增长与倍数假设" in note
    missing = read_company_research(session, security, now=NOW, pe={
        "status": "needs_input",
    })
    assert "增长假设尚未填写完整" in missing["valuation"]["note"]


def test_available_prior_quarter_is_useful_without_manufacturing_yoy(session: Session) -> None:
    security = company(session)
    add_fact(session, security, "revenue", "2026-04-01", "2026-06-30", 100)
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 120)
    state = read_company_research(session, security, now=NOW)
    assert state["fundamentals"]["status"] == "partial"
    assert "较前期 +20.0%" in state["fundamentals"]["summary"]
    quarter = metric(state, "revenue")["quarter"]
    assert quarter["yoy"]["status"] == "unknown"
    assert quarter["comparison_basis"] == "previous"


@pytest.mark.parametrize("primary,alternative", [(10, -5), (-10, 5), (522800000, 524400000)])
def test_conflicting_current_profit_definitions_cannot_determine_pe_eligibility(
    session: Session, primary: float, alternative: float,
) -> None:
    security = company(session)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", primary)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", alternative,
             concept="us-gaap:ProfitLoss")
    state = read_company_research(session, security, now=NOW, pe={"status": "ready"})
    assert metric(state, "net_income")["quarter"]["alternatives"]
    assert state["valuation"]["status"] == "needs_data"
    assert state["valuation"]["pe"] is None
    assert "不据其中一个数值推断盈亏方向" in state["valuation"]["note"]
    assert "净利润非正" not in state["valuation"]["note"]
    assert any("核对净利润同一期间的不同定义" in question
               for question in state["fundamentals"]["review_questions"])


def test_non_pe_scenario_retains_profit_definition_conflict_warning(session: Session) -> None:
    security = company(session)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", -10)
    add_fact(session, security, "net_income", "2026-07-01", "2026-09-30", 5,
             concept="us-gaap:ProfitLoss")
    save_company_profile(session, security, CompanyProfileInput(valuation_method="dcf"), 0, now=NOW)
    state = read_company_research(session, security, now=NOW, pe={"status": "ready"})
    assert state["valuation"]["status"] == "scenario_only"
    assert state["valuation"]["pe"] is None
    assert "需确认归属与定义" in state["valuation"]["note"]


def test_late_payload_cannot_append_an_older_profile_revision_across_sessions(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    session.commit()
    old_payload = read_company_research(session, security, now=NOW)
    with Session(session.get_bind(), expire_on_commit=False) as writer:
        fresh_security = writer.get(Security, security.id)
        assert fresh_security is not None
        save_company_profile(writer, fresh_security, CompanyProfileInput(holding_reason="新理由"),
                             0, now=NOW + timedelta(minutes=1))
        current = capture_company_research(writer, fresh_security,
                                           now=NOW + timedelta(minutes=1))
        writer.commit()
        current_id = current.id
    late = capture_company_payload(session, security, old_payload, now=NOW + timedelta(minutes=2))
    session.commit()
    assert late.id == current_id
    assert list(session.scalars(select(CompanyResearchSnapshot.profile_revision))) == [1]


def test_same_revision_late_observation_cannot_undo_newer_financial_evidence(
    session: Session,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    session.commit()
    old_payload = read_company_research(session, security, now=NOW)
    with Session(session.get_bind(), expire_on_commit=False) as writer:
        fresh_security = writer.get(Security, security.id)
        assert fresh_security is not None
        add_fact(writer, fresh_security, "revenue", "2026-07-01", "2026-09-30", 130,
                 available=NOW + timedelta(days=1), observed=NOW + timedelta(days=1))
        current = capture_company_research(writer, fresh_security, now=NOW + timedelta(days=2))
        writer.commit()
        current_id = current.id
    late = capture_company_payload(session, security, old_payload, now=NOW + timedelta(days=3))
    session.commit()
    assert late.id == current_id
    assert metric(late.payload, "revenue")["quarter"]["latest"]["value"] == 130
    add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 140,
             available=NOW + timedelta(days=4), observed=NOW + timedelta(days=4))
    newer = capture_company_research(session, security, now=NOW + timedelta(days=5))
    assert newer.id != current_id
    assert metric(newer.payload, "revenue")["quarter"]["latest"]["value"] == 140
    assert session.scalar(select(func.count()).select_from(CompanyResearchSnapshot)) == 2


@pytest.mark.parametrize("initial_snapshot", [False, True])
def test_changed_profile_head_without_current_snapshot_rejects_stale_capture(
    session: Session, initial_snapshot: bool,
) -> None:
    security = company(session)
    add_comparable_facts(session, security)
    if initial_snapshot:
        capture_company_research(session, security, now=NOW)
    session.commit()
    old_payload = read_company_research(session, security, now=NOW)
    with Session(session.get_bind()) as writer:
        fresh_security = writer.get(Security, security.id)
        assert fresh_security is not None
        save_company_profile(writer, fresh_security, CompanyProfileInput(holding_reason="新理由"),
                             0, now=NOW + timedelta(minutes=1))
        writer.commit()
    with pytest.raises(CompanyProfileConflict, match="公司档案已更新"):
        capture_company_payload(session, security, old_payload, now=NOW + timedelta(minutes=2))
    session.rollback()
    assert session.scalar(select(func.count()).select_from(CompanyResearchSnapshot)) == (
        int(initial_snapshot)
    )
    assert session.scalar(select(CompanyResearchProfile.revision).where(
        CompanyResearchProfile.security_id == security.id,
    )) == 1
