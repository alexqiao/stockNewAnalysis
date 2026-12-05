from __future__ import annotations

from copy import deepcopy
from datetime import UTC, date, datetime
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.earnings_models import EventEarningsRevision
from trade_news_analysis.models import Event, EventSecurityImpact, Security
from trade_news_analysis.research_data_models import ResearchDisclosure, ResearchFinancialFact
from trade_news_analysis.services.earnings_bridge import (
    EarningsConflict,
    EarningsScenario,
    InputRange,
    batch_earnings_scenarios,
    calculate_scenario,
    get_earnings_scenario,
    save_earnings_scenario,
)


def scenario_input() -> dict[str, Any]:
    def assumed(low: float, high: float) -> dict[str, Any]:
        return {"basis": "assumed", "low": low, "high": high, "note": "仅用于明确区间的情景假设"}

    return {
        "financial_period": "FY2027", "period_start": "2026-10-01",
        "period_end": "2027-09-30", "period_note": "按本次交付假设确定的期间",
        "contract_currency": "USD", "reporting_currency": "USD",
        "contract_amount": {"basis": "reported", "low": 1000, "high": 2000,
                            "source_url": "https://example.test/order",
                            "source_quote": "订单总额在 1000 至 2000 美元之间",
                            "note": "披露金额为总合同额，不是归属本公司的本期收入"},
        "company_share": assumed(0.5, 0.8), "recognition_share": assumed(0.5, 1),
        "net_margin": assumed(-0.1, 0.2), "diluted_shares": assumed(100, 200),
        "incremental_share": assumed(0.2, 0.4),
    }


def save_payload(state: dict[str, Any], scenario: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"expected_revision": state["revision"],
            "expected_evidence_version": state["evidence_version"],
            "expected_input_fingerprint": state["input_fingerprint"],
            "scenario": scenario or scenario_input()}


@pytest.fixture
def earnings_pair(session: Session) -> tuple[int, int]:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security
    event = Event(event_key="earnings-bridge", title="订单", observed_demand="新增合同",
                  status="complete")
    session.add(event)
    session.flush()
    session.add(EventSecurityImpact(event_id=event.id, security_id=security.id, status="complete"))
    session.commit()
    return event.id, security.id


def test_attributed_disclosure_prefills_only_supported_layers(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    eid, sid = earnings_pair
    event = session.get(Event, eid)
    assert event
    event.fact_source_url = url = "https://www.sec.gov/Archives/contract"
    stamp = datetime(2025, 8, 1, tzinfo=UTC)
    disclosure = ResearchDisclosure(
        fingerprint="order-filing", security_id=sid, source="manual_official", source_url=url,
        title="合同", published_at=stamp, available_at=stamp, observed_at=stamp,
        excerpt="合同总额：USD 1,000；本公司份额：50%",
    )
    session.add(disclosure)
    session.flush()
    initial = get_earnings_scenario(session, eid, sid)
    assert initial["revision"] == 0
    assert initial["scenario"]["contract_amount"]["source_url"] == url
    assert initial["contract_stages"]["attributable_amount"] == (500, 500)
    assert initial["outputs"]["revenue"] is None
    disclosure.excerpt += (
        "；本期间收入确认比例：20%；收入确认期间：2025-01-01 至 2025-06-30；合同归母净利率：15%"
    )
    facts = [("Revenue", "USD", 2000), ("AdjustedWeightedAverageShares", "shares", 100)]
    for concept, unit, value in facts:
        session.add(ResearchFinancialFact(fingerprint=concept, security_id=sid, source_url=url,
                    source="sec_companyfacts", concept=concept, unit=unit, value=value,
                    period_start=date(2025, 1, 1), period_end=date(2025, 6, 30),
                    available_at=stamp, observed_at=stamp))
    session.flush()
    result = get_earnings_scenario(session, eid, sid)
    assert result["status"] == "partial" and result["revision"] == 0
    assert result["outputs"]["net_profit"] == (15, 15)
    assert result["outputs"]["eps"] == pytest.approx((0.15, 0.15))
    assert result["outputs"]["incremental_eps"] is None
    assert result["scenario"]["diluted_shares"]["source_url"] == url
    assert session.scalar(select(func.count(EventEarningsRevision.id))) == 0


def test_financial_filing_prefill_uses_only_the_linked_issuer_and_period(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    eid, sid = earnings_pair
    event = session.get(Event, eid)
    assert event
    url = "https://www.sec.gov/Archives/example/report.htm"
    event.fact_source_url, event.financial_period = url, "2025-06-30"
    other = Security(market="US", exchange="NYSE", symbol="OTHER", name="Other issuer")
    session.add(other)
    session.flush()
    stamp = datetime(2025, 8, 1, tzinfo=UTC)
    for security_id, end, value in [(sid, 2024, 80), (sid, 2025, 100), (other.id, 2025, 200)]:
        session.add(ResearchFinancialFact(
            fingerprint=f"{security_id}-{end}", source="sec_companyfacts", security_id=security_id,
            source_url=url, concept="AdjustedWeightedAverageShares", value=value, unit="shares",
            period_start=date(end, 1, 1), period_end=date(end, 6, 30),
            available_at=stamp, observed_at=stamp,
        ))
    result = get_earnings_scenario(session, eid, sid)
    assert result["scenario"]["period_start"] == "2025-01-01"
    assert result["scenario"]["diluted_shares"]["low"] == 100
    assert result["scenario"]["contract_amount"]["basis"] == "unknown"
    assert result["outputs"]["eps"] is None


def test_intervals_include_losses_and_variable_share_denominators() -> None:
    result = calculate_scenario(EarningsScenario.model_validate(scenario_input()))
    assert result["status"] == "complete"
    assert result["outputs"] == {
        "revenue": (250, 1600), "net_profit": (-160, 320), "eps": (-1.6, 3.2),
        "incremental_revenue": (50, 640), "incremental_net_profit": (-64, 128),
        "incremental_eps": pytest.approx((-0.64, 1.28)),
    }
    assert len(result["assumptions"]) == 5


@pytest.mark.parametrize("field", ["contract_amount", "company_share", "recognition_share"])
def test_missing_revenue_drivers_never_become_zero(field: str) -> None:
    data = scenario_input()
    data[field] = {"basis": "unknown"}
    result = calculate_scenario(EarningsScenario.model_validate(data))
    assert result["status"] == "incomplete"
    assert all(value is None for value in result["outputs"].values())


def test_contribution_is_not_incremental_without_explicit_baseline() -> None:
    data = scenario_input()
    data["incremental_share"] = {"basis": "unknown"}
    result = calculate_scenario(EarningsScenario.model_validate(data))
    assert result["status"] == "partial"
    assert result["outputs"]["eps"] is not None
    assert result["outputs"]["incremental_eps"] is None


@pytest.mark.parametrize("changes", [
    {"reporting_currency": "CNY"}, {"contract_currency": ""}, {"period_start": None},
    {"period_end": None}, {"financial_period": ""},
])
def test_missing_time_basis_or_currency_never_produces_precise_outputs(
    changes: dict[str, Any],
) -> None:
    result = calculate_scenario(EarningsScenario.model_validate({**scenario_input(), **changes}))
    assert result["status"] == "incomplete"
    assert all(value is None for value in result["outputs"].values())


@pytest.mark.parametrize("changes", [
    {"source_quote": ""}, {"source_url": "javascript:alert(1)"}, {"note": " "},
    {"source_url": "https://user:secret@example.test/a"}, {"low": float("nan")},
    {"high": float("inf")}, {"low": 3000}, {"basis": "unknown"},
])
def test_numeric_inputs_require_explicit_provenance(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        InputRange.model_validate({**scenario_input()["contract_amount"], **changes})


@pytest.mark.parametrize("key,low,high", [
    ("company_share", -0.1, 0.2), ("recognition_share", 0, 1.1),
    ("incremental_share", 0, 2), ("net_margin", -1.1, 0),
    ("diluted_shares", 0, 100), ("contract_amount", -1, 100),
])
def test_invalid_units_or_ranges_rejected(key: str, low: float, high: float) -> None:
    data = scenario_input()
    data[key] = {**data[key], "low": low, "high": high}
    with pytest.raises(ValidationError):
        EarningsScenario.model_validate(data)


def test_save_is_append_only_idempotent_and_compare_and_swap(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    state = get_earnings_scenario(session, *earnings_pair)
    assert state["revision"] == 0
    assert session.scalar(select(func.count()).select_from(EventEarningsRevision)) == 0
    payload = save_payload(state)
    payload["scenario"] = EarningsScenario.model_validate(payload["scenario"])
    first = save_earnings_scenario(session, *earnings_pair, **payload)
    session.commit()
    original = deepcopy(first["history"][0])
    payload["expected_revision"] = first["revision"]
    same = save_earnings_scenario(session, *earnings_pair, **payload)
    assert same["revision"] == first["revision"]
    data = scenario_input()
    data["contract_amount"]["high"] = 3000
    payload["scenario"] = EarningsScenario.model_validate(data)
    second = save_earnings_scenario(session, *earnings_pair, **payload)
    session.commit()
    assert second["revision"] > first["revision"]
    assert second["history"][1] == original
    with pytest.raises(EarningsConflict):
        save_earnings_scenario(session, *earnings_pair, **payload)
    session.rollback()
    assert session.scalar(select(func.count()).select_from(EventEarningsRevision)) == 2


def test_changed_fact_invalidates_current_outputs_and_preserves_old_calculation(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    state = get_earnings_scenario(session, *earnings_pair)
    payload = save_payload(state)
    payload["scenario"] = EarningsScenario.model_validate(payload["scenario"])
    saved = save_earnings_scenario(session, *earnings_pair, **payload)
    session.commit()
    event = session.get(Event, earnings_pair[0])
    assert event
    event.observed_demand = "合同条款已修改"
    session.commit()
    current = get_earnings_scenario(session, *earnings_pair)
    assert current["status"] == "stale"
    assert all(value is None for value in current["outputs"].values())
    assert current["history"] == saved["history"]
    assert current["history"][0]["calculation"]["outputs"]["revenue"] == [250, 1600]
    payload["expected_revision"] = saved["revision"]
    with pytest.raises(EarningsConflict):
        save_earnings_scenario(session, *earnings_pair, **payload)


def test_unlinked_security_cannot_receive_scenario(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    with pytest.raises(LookupError):
        get_earnings_scenario(session, earnings_pair[0], 999999)


def test_old_security_association_does_not_leak_scenario_into_current_decision(
    session: Session, earnings_pair: tuple[int, int],
) -> None:
    from trade_news_analysis.services.proof_verification import batch_event_proofs

    event_id, security_id = earnings_pair
    state = get_earnings_scenario(session, event_id, security_id)
    payload = save_payload(state)
    payload["scenario"] = EarningsScenario.model_validate(payload["scenario"])
    save_earnings_scenario(session, event_id, security_id, **payload)
    session.commit()
    # The same event remains current for a different company; its presence in
    # the global proof map does not make the original company association current.
    current = {security_id: set(), 999: {event_id}}
    assert batch_earnings_scenarios(
        session, current, proofs=batch_event_proofs(session, [event_id]),
    ) == {}
    assert get_earnings_scenario(session, *earnings_pair)["revision"] > 0
