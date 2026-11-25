from copy import deepcopy
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import select

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import EventSecurityImpact
from trade_news_analysis.risk_models import ActionDecisionSnapshot

from . import test_decisions_api as fixtures
from .test_earnings_bridge import save_payload, scenario_input

decisions_client = fixtures.decisions_client
decision_security = fixtures.decision_security


def test_scenario_api_updates_current_snapshot_and_preserves_historical_inputs(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory,
) -> None:
    security_id, impact_id = decision_security
    with session_factory() as session:
        impact = session.get(EventSecurityImpact, impact_id)
        assert impact
        event_id = impact.event_id
    endpoint = f"/api/v1/research/events/{event_id}/earnings/{security_id}"
    initial = decisions_client.get(endpoint).json()
    response = decisions_client.put(endpoint, json=save_payload(initial))
    assert response.status_code == 200, response.text
    first = response.json()
    assert first["snapshots"] == 3
    with session_factory() as session:
        row = session.scalar(select(ActionDecisionSnapshot).where(
            ActionDecisionSnapshot.security_id == security_id,
        ).order_by(ActionDecisionSnapshot.id.desc()))
        assert row
        snapshot_id, inputs = row.id, deepcopy(row.inputs)
        frozen = inputs["judgment"]["strategy"]["earnings_scenarios"][0]
        assert frozen["revision"] == first["revision"]
    changed = scenario_input()
    changed["contract_amount"]["high"] = 3000
    second = decisions_client.put(endpoint, json=save_payload(first, changed))
    assert second.status_code == 200
    assert second.json()["revision"] > first["revision"]
    assert second.json()["snapshots"] == 3
    with session_factory() as session:
        previous = session.get(ActionDecisionSnapshot, snapshot_id)
        assert previous and previous.inputs == inputs
    assert decisions_client.put(endpoint, json=save_payload(first)).status_code == 409
    assert len(decisions_client.get(endpoint).json()["history"]) == 2
    page = decisions_client.get(f"/events/{event_id}")
    assert page.status_code == 200
    assert 'data-earnings-form' in page.text
    assert '不是公司整体盈利预测' in page.text


def test_api_rejects_nonfinite_and_unlinked_inputs(
    decisions_client: TestClient, decision_security: tuple[int, int],
    session_factory: SessionFactory,
) -> None:
    security_id, impact_id = decision_security
    with session_factory() as session:
        impact = session.get(EventSecurityImpact, impact_id)
        assert impact
        event_id = impact.event_id
    endpoint = f"/api/v1/research/events/{event_id}/earnings/{security_id}"
    initial = decisions_client.get(endpoint).json()
    data: dict[str, Any] = save_payload(initial)
    data["scenario"]["contract_amount"]["high"] = "NaN"
    assert decisions_client.put(endpoint, json=data).status_code == 422
    unlinked = endpoint.replace(f"earnings/{security_id}", "earnings/99999")
    assert decisions_client.get(unlinked).status_code == 404
    assert decisions_client.get(endpoint).json()["revision"] == 0
