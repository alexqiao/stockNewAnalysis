from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.decision_models import EventTimingRevision
from trade_news_analysis.models import Event, EventSecurityImpact, Security
from trade_news_analysis.schemas import EventPayload
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.fact_verification import confirmed_discovery

from .test_analysis import VALID_EVENT_PAYLOAD, VALID_IMPACT_PAYLOAD, add_pending_event
from .test_fact_verification import confirm, discovery_response, event_with_article


def candidate(symbol: str, level: int = 1) -> dict[str, Any]:
    return {
        "name": {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation"}.get(symbol, symbol),
        "symbol": symbol,
        "market": "US",
        "supply_chain_role": "输入中可核实的服务供应关系",
        "chain_level": level,
        "themes": ["企业软件"],
    }


def discovery(*candidates: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(VALID_EVENT_PAYLOAD)
    payload["candidates"] = list(candidates) or [candidate("AAPL")]
    return payload


def current_impacts(session: Session, event: Event) -> list[EventSecurityImpact]:
    return list(session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.event_id == event.id, EventSecurityImpact.is_current.is_(True),
    )))


def impact_symbol(prompt: str) -> str:
    match = re.search(r"证券：[^\n]+ / ([^\n]+)", prompt)
    assert match is not None, prompt
    return match[1]


def add_third_security(session: Session) -> None:
    session.add(Security(market="US", exchange="NASDAQ", symbol="NVDA", name="NVDA"))
    session.commit()


def test_short_rejection_needs_one_discovery_without_repair_or_impacts(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    payload = {
        "canonical_title": "行业观点没有新增事实",
        "demand_status": "narrative_only",
        "tracking_gate": {"is_new_information": False, "reason": "仅为评论"},
    }
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload)

    result = EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 1 and "canonical_title" in calls[0]
    assert result.status == "complete" and result.error is None
    assert result.analysis_next_retry_at is None
    assert not current_impacts(session, event)
    assert not result.unresolved_candidates
    assert not result.missing_proof
    assert "仅为评论" in result.summary


@pytest.mark.parametrize("missing", [
    "tracking_gate", "is_new_information", "new_fact", "financial_path",
    "verification_signal", "evidence", "blank_evidence",
])
def test_incomplete_gate_preserves_leads_without_deep_analysis(
    session: Session, settings: Settings, missing: str,
) -> None:
    event = add_pending_event(session)
    payload = discovery()
    payload["demand_status"] = "inferred"
    if missing == "tracking_gate":
        payload.pop("tracking_gate")
    elif missing == "evidence":
        payload.pop("evidence")
    elif missing == "blank_evidence":
        payload["evidence"] = [" \t "]
    elif missing == "is_new_information":
        payload["tracking_gate"][missing] = False
    else:
        payload["tracking_gate"][missing] = " \n\t "
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload)

    result = EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 1
    assert result.status == "complete" and result.error is None
    assert result.demand_status == "inferred"
    assert result.observed_demand == payload["observed_demand"]
    assert result.missing_proof == payload["missing_proof"]
    assert result.analysis_next_retry_at is None
    assert not current_impacts(session, event)
    assert result.unresolved_candidates[0]["symbol"] == "AAPL"
    assert result.unresolved_candidates[0]["research_status"] == "tracking_gate"
    assert result.unresolved_candidates[0]["research_reason"]


@pytest.mark.parametrize(("demand_status", "direction"), [
    ("inferred", "bullish"), ("observed", "bearish"),
])
def test_specific_early_leads_and_negative_changes_can_pass(
    session: Session, settings: Settings, demand_status: str, direction: str,
) -> None:
    event = add_pending_event(session)
    payload, impact_payload = discovery(), deepcopy(VALID_IMPACT_PAYLOAD)
    payload["demand_status"] = demand_status
    if direction == "bearish":
        payload.update(
            canonical_title="企业客户取消服务合同",
            observed_demand="企业客户已取消服务合同。",
            evidence=["客户已取消服务合同"],
        )
        payload["tracking_gate"].update(
            new_fact="客户已取消服务合同",
            financial_path="合同取消可能减少下季度服务收入",
            verification_signal="下一季度服务收入及客户留存率",
        )
        for value in impact_payload["impacts"].values():
            value["direction"] = "bearish"
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload if "canonical_title" in prompt else impact_payload)

    result = EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 2
    assert result.status == "complete" and result.demand_status == demand_status
    assert not result.fact_time_verified
    impacts = current_impacts(session, event)
    assert len(impacts) == 1 and impacts[0].security.symbol == "AAPL"
    assert impacts[0].impacts["1"]["direction"] == direction


def test_two_candidate_cap_favors_direct_matches_without_counting_unknowns_or_duplicates(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    add_third_security(session)
    payload = discovery(
        candidate("NVDA", 3), candidate("UNKNOWN"), candidate("AAPL", 2),
        candidate("MSFT"), candidate("MSFT"),
    )
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        if "canonical_title" in prompt:
            calls.append("discovery")
            return json.dumps(payload)
        calls.append(impact_symbol(prompt))
        return json.dumps(VALID_IMPACT_PAYLOAD)

    result = EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert settings.analysis_max_candidates == 2
    assert result.status == "complete"
    assert calls == ["discovery", "MSFT", "AAPL"]
    assert {row.security.symbol for row in current_impacts(session, event)} == {"MSFT", "AAPL"}
    unresolved = {item["symbol"]: item for item in result.unresolved_candidates}
    assert set(unresolved) == {"UNKNOWN", "NVDA"}
    assert unresolved["NVDA"]["research_status"] == "candidate_limit"


def test_retry_counts_successful_candidates_toward_cap_and_does_not_add_third_company(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    add_third_security(session)
    payload = discovery(candidate("AAPL"), candidate("MSFT", 2), candidate("NVDA", 3))
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        if "canonical_title" in prompt:
            calls.append("discovery")
            return json.dumps(payload)
        symbol = impact_symbol(prompt)
        calls.append(symbol)
        if symbol == "MSFT" and calls.count("MSFT") == 1:
            raise TimeoutError("temporary failure")
        return json.dumps(VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    analyzer.analyze_event(session, event)
    assert event.status == "partial"
    successful_id = next(
        row.id for row in current_impacts(session, event) if row.status == "complete"
    )

    analyzer.analyze_event(session, event, retry=True)

    assert event.status == "complete" and event.analysis_next_retry_at is None
    assert calls == ["discovery", "AAPL", "MSFT", "MSFT"]
    impacts = current_impacts(session, event)
    assert {row.security.symbol for row in impacts} == {"AAPL", "MSFT"}
    assert next(row.id for row in impacts if row.security.symbol == "AAPL") == successful_id
    assert event.unresolved_candidates[0]["research_status"] == "candidate_limit"


def test_legacy_payload_is_readable_but_reanalysis_retires_existing_impacts(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    payload = discovery()
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload if "canonical_title" in prompt else VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    analyzer.analyze_event(session, event)
    old_id = current_impacts(session, event)[0].id
    payload.pop("tracking_gate")
    assert EventPayload.model_validate(payload).tracking_gate is None
    calls.clear()

    analyzer.analyze_event(session, event)

    assert len(calls) == 1
    assert event.status == "complete" and event.analysis_next_retry_at is None
    assert not current_impacts(session, event)
    old = session.get(EventSecurityImpact, old_id)
    assert old is not None and old.status == "complete" and not old.is_current
    assert event.unresolved_candidates[0]["research_status"] == "tracking_gate"


def test_retry_of_legacy_partial_result_cannot_preserve_old_active_impacts(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    payload = discovery(candidate("AAPL"), candidate("MSFT"))
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        if "canonical_title" in prompt:
            return json.dumps(payload)
        if impact_symbol(prompt) == "MSFT":
            raise TimeoutError("temporary failure")
        return json.dumps(VALID_IMPACT_PAYLOAD)

    analyzer = EventAnalyzer(settings, completion=complete)
    analyzer.analyze_event(session, event)
    assert event.status == "partial" and event.analysis_stage == "impacts"
    previous_ids = {row.id for row in current_impacts(session, event)}
    payload.pop("tracking_gate")
    event.raw_response = json.dumps(payload)
    session.commit()
    calls.clear()

    analyzer.analyze_event(session, event, retry=True)

    assert not calls
    assert event.status == "complete" and event.analysis_next_retry_at is None
    assert not current_impacts(session, event)
    history = list(session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.id.in_(previous_ids),
    )))
    assert len(history) == 2 and all(not row.is_current for row in history)


def confirmed_legacy_event(session: Session, key: str) -> tuple[Event, str]:
    event = event_with_article(session, key)
    raw = discovery_response(event.observed_demand)
    event.raw_response = raw
    confirm(session, event)
    session.commit()
    return event, raw


def reviewed_gate(event: Event, *, allowed: bool = True) -> dict[str, Any]:
    return {
        "is_new_information": allowed,
        "new_fact": event.observed_demand if allowed else "",
        "financial_path": "新合同的第四季度交付可能增加服务收入" if allowed else "",
        "verification_signal": "第四季度交付进度及对应收入披露" if allowed else "",
        "reason": "存在明确待核验的交付节点" if allowed else "缺少新增信息，保留旧线索",
    }


@pytest.mark.parametrize("allowed", [True, False])
def test_confirmed_legacy_gate_review_preserves_facts_and_reuses_same_version_cache(
    session: Session, settings: Settings, allowed: bool,
) -> None:
    event, raw = confirmed_legacy_event(session, "legacy-tracking-gate")
    reviewed = EventPayload.model_validate_json(raw)
    before = event.observed_demand, event.first_disclosed_at, event.evidence_version
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        if prompt.startswith("分析事件对下列已验证证券的独立影响"):
            calls.append(impact_symbol(prompt))
            return json.dumps(VALID_IMPACT_PAYLOAD)
        calls.append("gate")
        assert event.observed_demand in prompt
        return json.dumps(reviewed_gate(event, allowed=allowed))

    analyzer = EventAnalyzer(settings, completion=complete)
    analyzer.analyze_event(session, event)

    assert calls == (["gate", "AAPL"] if allowed else ["gate"])
    assert event.status == "complete" and event.fact_time_verified
    assert event.title == reviewed.canonical_title
    assert (event.observed_demand, event.first_disclosed_at, event.evidence_version) == before
    cached = EventPayload.model_validate_json(event.raw_response or "")
    assert cached.model_dump(exclude={"tracking_gate"}) == reviewed.model_dump(
        exclude={"tracking_gate"}
    )
    assert json.loads(event.raw_response or "{}")["_tracking_gate_evidence_version"] == before[2]
    assert len(current_impacts(session, event)) == int(allowed)
    assert confirmed_discovery(session, event) == raw
    assert session.scalar(select(func.count()).select_from(EventTimingRevision)) == 1
    revision = session.scalar(select(EventTimingRevision))
    assert revision is not None and revision.payload["discovery_response"] == raw
    if not allowed:
        assert event.unresolved_candidates[0]["research_status"] == "tracking_gate"

    analyzer.analyze_event(session, event)

    assert calls == (["gate", "AAPL", "AAPL"] if allowed else ["gate"])
    assert event.status == "complete" and event.fact_time_verified
    assert event.title == reviewed.canonical_title
    assert (event.observed_demand, event.first_disclosed_at, event.evidence_version) == before
    assert confirmed_discovery(session, event) == raw
    assert revision.payload["discovery_response"] == raw


@pytest.mark.parametrize("changed", ["observed_demand", "candidates"])
def test_confirmed_legacy_review_rejects_cache_with_different_facts_or_candidates(
    session: Session, settings: Settings, changed: str,
) -> None:
    event, raw = confirmed_legacy_event(session, "changed-cache")
    cached = json.loads(raw)
    cached.update(
        tracking_gate=reviewed_gate(event),
        _tracking_gate_evidence_version=event.evidence_version,
    )
    cached[changed] = "另一家公司获得新的订单" if changed == "observed_demand" else [
        candidate("MSFT")
    ]
    event.raw_response = json.dumps(cached)
    session.commit()
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(reviewed_gate(event, allowed=False))

    EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 1
    assert event.status == "complete" and event.fact_time_verified
    assert not current_impacts(session, event)
    result = EventPayload.model_validate_json(event.raw_response or "")
    assert result.model_dump(exclude={"tracking_gate"}) == EventPayload.model_validate_json(
        raw
    ).model_dump(exclude={"tracking_gate"})
    assert confirmed_discovery(session, event) == raw


def test_confirmed_legacy_gate_cache_expires_after_new_evidence_version(
    session: Session, settings: Settings,
) -> None:
    event, raw = confirmed_legacy_event(session, "reconfirmed-legacy")
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(reviewed_gate(event, allowed=False))

    analyzer = EventAnalyzer(settings, completion=complete)
    analyzer.analyze_event(session, event)
    old_version, old_cache = event.evidence_version, event.raw_response
    assert len(calls) == 1
    event.raw_response = raw
    confirm(session, event, note="再次核对原始合同及交付期间，继续保持同一事实")
    assert event.evidence_version == old_version + 1
    event.raw_response = old_cache
    session.commit()

    analyzer.analyze_event(session, event)

    assert len(calls) == 2
    assert event.status == "complete" and event.fact_time_verified
    assert confirmed_discovery(session, event) == raw
    assert json.loads(event.raw_response or "{}")["_tracking_gate_evidence_version"] == (
        event.evidence_version
    )
    assert session.scalar(select(func.count()).select_from(EventTimingRevision)) == 2
    assert not current_impacts(session, event)


def test_confirmed_snapshot_with_gate_needs_no_supplemental_review(
    session: Session, settings: Settings,
) -> None:
    event = event_with_article(session, "confirmed-current-gate")
    payload = json.loads(discovery_response(event.observed_demand))
    payload["tracking_gate"] = reviewed_gate(event)
    raw = json.dumps(payload)
    event.raw_response = raw
    confirm(session, event)
    session.commit()
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(impact_symbol(prompt))
        return json.dumps(VALID_IMPACT_PAYLOAD)

    EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert calls == ["AAPL"]
    assert event.status == "complete" and event.fact_time_verified
    assert len(current_impacts(session, event)) == 1
    assert event.raw_response == raw and confirmed_discovery(session, event) == raw


@pytest.mark.parametrize(("field", "placeholder"), [
    ("new_fact", "暂无新增事实"),
    ("new_fact", "暂无可核实事实。"),
    ("financial_path", "影响不明确"),
    ("verification_signal", "持续关注"),
    ("verification_signal", " keep watching! "),
    ("evidence", "暂无证据"),
])
def test_placeholder_text_cannot_satisfy_tracking_gate(
    session: Session, settings: Settings, field: str, placeholder: str,
) -> None:
    event = add_pending_event(session)
    payload = discovery()
    if field == "evidence":
        payload[field] = [placeholder]
    else:
        payload["tracking_gate"][field] = placeholder
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload)

    EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 1
    assert event.status == "complete" and not current_impacts(session, event)
    assert event.unresolved_candidates[0]["research_status"] == "tracking_gate"


def test_specific_verification_signal_is_not_rejected_for_containing_placeholder_words(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    payload = discovery()
    payload["tracking_gate"]["verification_signal"] = "持续关注下一季度付费客户收入"
    calls: list[str] = []

    def complete(_system: str, prompt: str) -> str:
        calls.append(prompt)
        return json.dumps(payload if "canonical_title" in prompt else VALID_IMPACT_PAYLOAD)

    EventAnalyzer(settings, completion=complete).analyze_event(session, event)

    assert len(calls) == 2
    assert event.status == "complete" and len(current_impacts(session, event)) == 1
