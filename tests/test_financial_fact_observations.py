from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.models import EventSecurityImpact, Security
from trade_news_analysis.research_data_models import ResearchDisclosure, ResearchFinancialFact
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.analysis_context import build_analysis_context
from trade_news_analysis.services.analysis_versions import reconcile_research_inputs
from trade_news_analysis.services.financial_research import get_financial_research
from trade_news_analysis.services.research_refresh import _save_sec_rows, _save_tushare, _sec_facts

from .test_analysis import VALID_EVENT_PAYLOAD, VALID_IMPACT_PAYLOAD, add_pending_event

NOW = datetime(2026, 9, 16, 12, tzinfo=UTC)
ACCESSION = "0000320193-26-000012"


def sec_payload(values: list[float]) -> dict[str, Any]:
    return {"cik": 320193, "facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"start": "2026-01-01", "end": "2026-03-31", "filed": "2026-04-10",
         "accn": ACCESSION, "form": "10-Q", "val": value}
        for value in values
    ]}}}}}


def observe(
    session: Session, security: Security, source: str, values: list[float], now: datetime,
) -> int:
    if source == "sec":
        return _sec_facts(security, 320193, lambda _url: sec_payload(values), now)(session)
    return _save_tushare(session, security, [
        {"ann_date": "20260410", "end_date": "20260331", "eps": value}
        for value in values
    ], now, "fina_indicator")


@pytest.mark.parametrize("source", ["sec", "tushare"])
def test_fact_reversions_preserve_history_and_invalidate_material_analysis(
    session: Session, settings: Settings, source: str,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    if source == "tushare":
        security = Security(market="A", exchange="SSE", symbol="600000.SH", name="浦发银行",
                            currency="CNY")
        session.add(security)
        session.commit()
    event = add_pending_event(session)

    def completion(_system: str, prompt: str) -> str:
        payload = {
            **VALID_EVENT_PAYLOAD,
            "candidates": [{**VALID_EVENT_PAYLOAD["candidates"][0],
                            "symbol": security.symbol, "market": security.market,
                            "name": security.name}],
        } if "canonical_title" in prompt else VALID_IMPACT_PAYLOAD
        return json.dumps(payload)

    hashes = []
    for index, value in enumerate([100, 110, 100]):
        observed_at = NOW + timedelta(days=index)
        assert observe(session, security, source, [value], observed_at) == 1
        session.commit()
        if index:
            assert reconcile_research_inputs(session, [security.id]) == [event.id]
            assert event.status == "stale"
            session.commit()
        EventAnalyzer(settings, completion=completion).analyze_event(session, event)
        assert event.status == "complete"
        hashes.append(build_analysis_context(session, security.id)["material_hash"])
        assert observe(session, security, source, [value], observed_at + timedelta(minutes=10)) == 0
        assert reconcile_research_inputs(session, [security.id]) == []
        session.commit()
    facts = list(session.scalars(select(ResearchFinancialFact).where(
        ResearchFinancialFact.security_id == security.id,
    ).order_by(ResearchFinancialFact.id)))
    assert [fact.value for fact in facts] == [100, 110, 100]
    assert len({fact.fingerprint for fact in facts}) == 3
    assert hashes[0] == hashes[2] and hashes[0] != hashes[1]
    for index, value in enumerate([100, 110, 100]):
        historical = get_financial_research(
            session, security.id, NOW + timedelta(days=index, hours=1),
        )
        assert historical["metrics"][0]["latest"]["value"] == value
    impacts = list(session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.event_id == event.id,
    ).order_by(EventSecurityImpact.id)))
    assert [impact.research_inputs["financial"]["metrics"][0]["latest"]["value"]
            for impact in impacts] == [100, 110, 100]
    assert [impact.is_current for impact in impacts] == [False, False, True]


def test_sec_conflicting_values_in_same_response_are_preserved_and_idempotent(
    session: Session,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    assert observe(session, security, "sec", [100, 110], NOW) == 2
    session.commit()
    assert observe(session, security, "sec", [110, 100], NOW + timedelta(days=1)) == 0
    session.commit()
    rows = list(session.scalars(select(ResearchFinancialFact)))
    assert len(rows) == 2 and {row.value for row in rows} == {100, 110}
    assert {row.observed_at for row in rows} == {NOW.replace(tzinfo=None)}


def test_sec_distinct_filing_versions_do_not_toggle_on_full_response_refresh(
    session: Session,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    payload = sec_payload([100, 110])
    payload["facts"]["us-gaap"]["Revenues"]["units"]["USD"][1]["accn"] = (
        "0000320193-26-000013"
    )
    assert _sec_facts(security, 320193, lambda _url: payload, NOW)(session) == 2
    session.commit()
    assert _sec_facts(security, 320193, lambda _url: payload, NOW + timedelta(days=1))(session) == 0
    assert len(list(session.scalars(select(ResearchFinancialFact)))) == 2


def test_disclosure_dedup_does_not_append_financial_observation_versions(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    values = {"fingerprint": "unchanged-disclosure", "source": "sec_submissions",
              "source_url": "https://www.sec.gov/Archives/report.htm", "title": "Quarter report",
              "available_at": NOW, "observed_at": NOW}
    assert _save_sec_rows(session, security.id, 320193, ResearchDisclosure, [values]) == 1
    session.commit()
    assert _save_sec_rows(session, security.id, 320193, ResearchDisclosure, [
        {**values, "observed_at": NOW + timedelta(days=1)},
    ]) == 0
    assert len(list(session.scalars(select(ResearchDisclosure)))) == 1
