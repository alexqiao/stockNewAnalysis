from __future__ import annotations

from copy import deepcopy
from datetime import datetime, tzinfo
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from trade_news_analysis import api
from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.decision_models import EventProofRevision
from trade_news_analysis.models import Event, EventSecurityImpact, SecuritySignalSnapshot, Watchlist
from trade_news_analysis.risk_models import ActionDecisionSnapshot
from trade_news_analysis.services.scoring import rebuild_signal_snapshots

from . import test_decisions_api as fixtures
from .test_fact_verification import QUOTE, URL
from .test_market_research import NOW
from .test_risk import configure_risk

decisions_client = fixtures.decisions_client
decision_security = fixtures.decision_security


@pytest.fixture
def proof_event(
    decision_security: tuple[int, int], session_factory: SessionFactory,
) -> dict[str, int]:
    security_id, impact_id = decision_security
    with session_factory() as session:
        impact = session.get(EventSecurityImpact, impact_id)
        assert impact is not None
        event = impact.event
        event.missing_proof = ["合同是否正式生效", "交付金额是否已确认"]
        event.observed_demand = "公司宣布第四季度交付合同"
        session.commit()
        return {"event_id": event.id, "security_id": security_id}


def review_payload(state: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {
        "expected_evidence_version": state["evidence_version"],
        "expected_revision": state["revision"], "status": "supported",
        "criticality": "critical", "source_url": URL, "source_quote": QUOTE,
        "note": "已核对原文明确支持本条件", **changes,
    }


def proof_url(event_id: int) -> str:
    return f"/api/v1/research/events/{event_id}/proof"


def test_proof_put_updates_decision_and_snapshot_without_changing_fact_timing(
    decisions_client: TestClient, proof_event: dict[str, int], session_factory: SessionFactory,
    settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> FixedDateTime:
            value = NOW.astimezone(tz) if tz is not None else NOW.replace(tzinfo=None)
            return cls.fromisoformat(value.isoformat())

    original_context = api.build_research_context

    def fixed_context(*args: Any, **kwargs: Any) -> dict[int, dict[str, Any]]:
        with patch.object(api, "datetime", FixedDateTime):
            return original_context(*args, **kwargs)

    monkeypatch.setattr(api, "build_research_context", fixed_context)
    event_id, security_id = proof_event["event_id"], proof_event["security_id"]
    with session_factory() as session:
        assert configure_risk(session, settings) == security_id
        event = session.get(Event, event_id)
        assert event is not None
        event.occurred_at = event.first_disclosed_at = NOW
        event.fact_time_verified = True
        entry = session.scalar(select(Watchlist).where(Watchlist.security_id == security_id))
        assert entry is not None
        entry.holding_status = "flat"
        session.execute(delete(SecuritySignalSnapshot).where(
            SecuritySignalSnapshot.security_id == security_id,
        ))
        session.commit()
        rebuild_signal_snapshots(session, NOW)
        original = (event.evidence_version, event.analyzed_evidence_version,
                    event.first_disclosed_at.replace(tzinfo=None),
                    event.fact_time_verified, event.analysis_stale)
        session.commit()
    endpoint = proof_url(event_id)
    state = decisions_client.get(endpoint).json()
    detail_url = f"/api/v1/securities/{security_id}"
    before = decisions_client.get(detail_url).json()["judgment"]["strategy"]
    assert before["candidate"]["code"] == "positive", before["research"]
    assert before["research"]["status"] == "proof_pending"
    assert before["execution"]["ready"] is False
    assert decisions_client.post("/api/v1/research/capture", json={}).status_code == 200
    with session_factory() as session:
        old = session.scalar(select(ActionDecisionSnapshot).where(
            ActionDecisionSnapshot.security_id == security_id, ActionDecisionSnapshot.horizon == 5,
        ).order_by(ActionDecisionSnapshot.id.desc()))
        assert old is not None
        old_id, old_inputs = old.id, deepcopy(old.inputs)

    for index in (0, 1):
        condition_id = state["conditions"][index]["condition_id"]
        response = decisions_client.put(endpoint + "/" + condition_id, json=review_payload(state))
        assert response.status_code == 200, response.text
        state = response.json()
        assert state["snapshots"] == 3
        current = decisions_client.get(detail_url).json()["judgment"]["strategy"]
        assert current["execution"]["ready"] is (index == 1)
        assert current["proof_verification"]["critical_pending_count"] == 1 - index

    with session_factory() as session:
        event = session.get(Event, event_id)
        assert event is not None
        assert event.first_disclosed_at is not None
        assert (event.evidence_version, event.analyzed_evidence_version,
                event.first_disclosed_at.replace(tzinfo=None),
                event.fact_time_verified, event.analysis_stale) == original
        latest = session.scalar(select(ActionDecisionSnapshot).where(
            ActionDecisionSnapshot.security_id == security_id, ActionDecisionSnapshot.horizon == 5,
        ).order_by(ActionDecisionSnapshot.id.desc()))
        assert latest is not None and latest.id > old_id
        assert latest.inputs["execution_ready"] is True
        assert latest.inputs["judgment"]["strategy"]["proof_verification"]["status"] == "clear"
        saved_old = session.get(ActionDecisionSnapshot, old_id)
        assert saved_old is not None and saved_old.inputs == old_inputs


@pytest.mark.parametrize("field,omit", [
    ("source_quote", False), ("source_quote", True), ("note", False), ("note", True),
])
def test_missing_quote_or_note_rejects_review_without_audit_write(
    decisions_client: TestClient, proof_event: dict[str, int], session_factory: SessionFactory,
    field: str, omit: bool,
) -> None:
    endpoint = proof_url(proof_event["event_id"])
    state = decisions_client.get(endpoint).json()
    payload = review_payload(state)
    if omit:
        payload.pop(field)
    else:
        payload[field] = "   "
    response = decisions_client.put(
        endpoint + "/" + state["conditions"][0]["condition_id"], json=payload,
    )
    assert response.status_code == 422
    with session_factory() as session:
        assert session.scalar(select(func.count(EventProofRevision.id))) == 0


def test_proof_revision_conflict_is_409_and_history_is_readable(
    decisions_client: TestClient, proof_event: dict[str, int],
) -> None:
    endpoint = proof_url(proof_event["event_id"])
    state = decisions_client.get(endpoint).json()
    condition_id = state["conditions"][0]["condition_id"]
    payload = review_payload(state)
    first = decisions_client.put(endpoint + "/" + condition_id, json=payload)
    assert first.status_code == 200
    assert decisions_client.put(endpoint + "/" + condition_id, json={
        **payload, "note": "旧页面不能覆盖的新草稿",
    }).status_code == 409
    current = decisions_client.get(endpoint).json()
    assert current["revision"] == first.json()["revision"]
    assert current["conditions"][0]["note"] == payload["note"]
    assert len(current["history"]) == 1
    assert current["history"][0]["conditions"][0]["source_quote"] == QUOTE
    assert current["history"][0]["conditions"][0]["note"] == payload["note"]
    detail = decisions_client.get(f'/api/v1/events/{proof_event["event_id"]}')
    assert detail.status_code == 200
    assert detail.json()["proof_verification"]["history"] == current["history"]
    bad_version = review_payload(current, expected_evidence_version=current["evidence_version"] + 1)
    assert decisions_client.put(endpoint + "/" + condition_id, json=bad_version).status_code == 409
    assert decisions_client.get(endpoint).json()["history"] == current["history"]


def test_unknown_event_proof_is_404(decisions_client: TestClient) -> None:
    endpoint = proof_url(999999)
    assert decisions_client.get(endpoint).status_code == 404
    assert decisions_client.put(endpoint + "/unknown", json=review_payload({
        "revision": 0, "evidence_version": 0,
    })).status_code == 404
