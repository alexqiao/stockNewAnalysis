from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, cast
from unittest.mock import Mock

import pytest
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from trade_news_analysis.company_research_models import (
    CompanyProfileRevision,
    CompanyResearchProfile,
    CompanyResearchSnapshot,
)
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import SecuritySignalSnapshot, Watchlist
from trade_news_analysis.risk_models import ActionDecisionSnapshot

from . import test_decisions_api as api_fixtures
from .test_company_research import add_comparable_facts, add_fact, company

decisions_client = api_fixtures.decisions_client
PREFIX = "/api/v1/research/securities"


@pytest.fixture
def researched_company(session_factory: SessionFactory) -> int:
    with session_factory() as session:
        security = company(session)
        add_comparable_facts(session, security)
        session.add(Watchlist(security_id=security.id, active=True))
        session.commit()
        return security.id


def counts(factory: SessionFactory) -> tuple[int, ...]:
    with factory() as session:
        return tuple(session.scalar(select(func.count()).select_from(model)) or 0 for model in (
            CompanyResearchProfile, CompanyProfileRevision, CompanyResearchSnapshot,
            ActionDecisionSnapshot, SecuritySignalSnapshot,
        ))


def checkpoint_profile(threshold: float = 10) -> dict[str, Any]:
    return {"holding_reason": "持续收入增长支持长期持有", "investment_horizon": "三年",
            "key_assumptions": ["需求持续"], "falsifiers": ["收入持续走弱"],
            "checkpoints": [{"metric": "revenue", "period": "quarter", "measure": "yoy_pct",
                             "operator": "gte", "threshold": threshold, "rationale": "用户条件"}]}


def test_company_reads_are_side_effect_free_before_any_profile_or_snapshot(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
) -> None:
    before = counts(session_factory)
    assert before == (0, 0, 0, 0, 0)
    for path in (
        f"{PREFIX}/{researched_company}/company", f"{PREFIX}/{researched_company}",
        f"/api/v1/securities/{researched_company}", "/api/v1/watchlist",
    ):
        response = decisions_client.get(path)
        assert response.status_code == 200, response.text
    state = decisions_client.get(f"{PREFIX}/{researched_company}/company").json()
    assert state["profile"]["status"] == "unfilled" and state["profile"]["revision"] == 0
    assert state["thesis"]["status"] == "not_recorded" and state["history"] == []
    assert state["fundamentals"]["status"] == "supporting"
    assert counts(session_factory) == before


def test_company_profile_threshold_revision_conflict_and_unchanged_save_are_auditable(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
) -> None:
    endpoint = f"{PREFIX}/{researched_company}/company"
    profile = checkpoint_profile()
    saved = decisions_client.put(endpoint, json={"expected_revision": 0, "profile": profile})
    assert saved.status_code == 200, saved.text
    first = saved.json()
    assert first["profile"]["revision"] == 1 and first["thesis"]["status"] == "conditions_met"
    assert first["thesis"]["checkpoints"][0]["actual"] == pytest.approx(20)
    assert first["thesis"]["checkpoints"][0]["status"] == "met"
    assert counts(session_factory) == (1, 1, 1, 0, 0)
    repeated = decisions_client.put(endpoint, json={"expected_revision": 1, "profile": profile})
    assert repeated.status_code == 200 and repeated.json()["profile"]["revision"] == 1
    conflict = decisions_client.put(endpoint, json={
        "expected_revision": 0, "profile": {**profile, "holding_reason": "过期草稿覆盖"},
    })
    assert conflict.status_code == 409
    current = decisions_client.get(endpoint).json()
    assert current["profile"] == first["profile"]
    assert current["latest_snapshot"]["id"] == first["latest_snapshot"]["id"]
    assert counts(session_factory) == (1, 1, 1, 0, 0)
    updated = decisions_client.put(endpoint, json={
        "expected_revision": 1, "profile": checkpoint_profile(30),
    })
    assert updated.status_code == 200
    assert updated.json()["profile"]["revision"] == 2
    assert updated.json()["thesis"]["status"] == "review_required"
    assert updated.json()["thesis"]["checkpoints"][0]["status"] == "breached"
    assert counts(session_factory) == (1, 2, 2, 0, 0)
    with session_factory() as session:
        rows = list(session.scalars(select(CompanyProfileRevision).order_by(
            CompanyProfileRevision.revision,
        )))
        assert rows[0].payload["checkpoints"][0]["threshold"] == 10
        assert rows[1].payload["checkpoints"][0]["threshold"] == 30


@pytest.mark.parametrize("invalid", [
    {"expected_revision": -1, "profile": {}},
    {"expected_revision": 0, "profile": {}, "unknown_field": True},
    {"expected_revision": 0, "profile": {"unknown_field": True}},
    {"expected_revision": 0, "profile": {"checkpoints": [{
        **checkpoint_profile()["checkpoints"][0], "unknown_field": True,
    }]}},
    {"expected_revision": 0, "profile": {"checkpoints": [{
        **checkpoint_profile()["checkpoints"][0], "threshold": "NaN",
    }]}},
    {"expected_revision": 0, "profile": {"checkpoints": [{
        **checkpoint_profile()["checkpoints"][0], "operator": "invented",
    }]}},
])
def test_invalid_company_profile_inputs_return_422_without_writes(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
    invalid: dict[str, Any],
) -> None:
    response = decisions_client.put(f"{PREFIX}/{researched_company}/company", json=invalid)
    assert response.status_code == 422
    assert counts(session_factory) == (0, 0, 0, 0, 0)


@pytest.mark.parametrize("invalid_threshold", [float("nan"), float("inf"), -float("inf")],
                         ids=["nan", "positive_infinity", "negative_infinity"])
def test_raw_nonfinite_threshold_is_rejected_as_validation_error_without_writes(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
    invalid_threshold: float,
) -> None:
    payload = {"expected_revision": 0, "profile": checkpoint_profile(invalid_threshold)}
    response = decisions_client.put(f"{PREFIX}/{researched_company}/company",
                                    content=json.dumps(payload),
                                    headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["type"] == "finite_number"
    assert set(detail) == {"type", "loc", "msg"}
    assert counts(session_factory) == (0, 0, 0, 0, 0)


def test_explicit_observation_is_idempotent_without_inventing_a_user_profile(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
) -> None:
    endpoint = f"{PREFIX}/{researched_company}/company/observations"
    first = decisions_client.post(endpoint)
    assert first.status_code == 200, first.text
    snapshot_id = first.json()["latest_snapshot"]["id"]
    repeated = decisions_client.post(endpoint)
    assert repeated.status_code == 200 and repeated.json()["latest_snapshot"]["id"] == snapshot_id
    assert len(repeated.json()["history"]) == 1
    assert repeated.json()["profile"]["status"] == "unfilled"
    assert counts(session_factory) == (0, 0, 1, 0, 0)


def test_observation_conflict_is_retryable_without_writes(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_news_analysis import company_research_api
    from trade_news_analysis.services.company_research import CompanyProfileConflict

    monkeypatch.setattr(company_research_api, "capture_company_research", Mock(
        side_effect=CompanyProfileConflict("档案已更新，请重新读取当前研究后保存观察"),
    ))
    before = counts(session_factory)
    response = decisions_client.post(f"{PREFIX}/{researched_company}/company/observations")
    assert response.status_code == 409
    assert "档案已更新" in response.json()["detail"]
    assert counts(session_factory) == before


def test_company_conclusions_match_all_json_views_without_news_signals_or_model(
    decisions_client: TestClient, session_factory: SessionFactory, researched_company: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = cast(Any, decisions_client.app).state
    assert not state.settings.llm_configured
    analyze = Mock(side_effect=AssertionError("company research must not call a model"))
    monkeypatch.setattr(state.coordinator.analyzer, "analyze_event", analyze)
    queued = Mock(side_effect=AssertionError("company reads must not queue model analysis"))
    monkeypatch.setattr(state.coordinator, "submit_analysis", queued)
    response = decisions_client.put(f"{PREFIX}/{researched_company}/company", json={
        "expected_revision": 0, "profile": checkpoint_profile(),
    })
    assert response.status_code == 200
    before = counts(session_factory)
    company_state = decisions_client.get(f"{PREFIX}/{researched_company}/company").json()
    watchlist = decisions_client.get("/api/v1/watchlist").json()
    watch = next(row for row in watchlist if row["security_id"] == researched_company)
    security = decisions_client.get(f"/api/v1/securities/{researched_company}").json()
    research = decisions_client.get(f"{PREFIX}/{researched_company}").json()
    assert watch["signal"] is None and security["signal"] is None
    for view in (watch, security, research):
        for key in ("fundamentals", "thesis", "profile", "input_hash"):
            assert view["company_research"][key] == company_state[key]
        assert view["company_research"]["thesis"]["status"] == "conditions_met"
    assert counts(session_factory) == before == (1, 1, 1, 0, 0)
    analyze.assert_not_called()
    queued.assert_not_called()


def test_new_financial_period_breaches_checkpoint_and_preserves_both_observations(
    decisions_client: TestClient, session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        security = company(session, "PERIOD")
        session.add(Watchlist(security_id=security.id, active=True))
        add_fact(session, security, "revenue", "2025-04-01", "2025-06-30", 100)
        add_fact(session, security, "revenue", "2026-04-01", "2026-06-30", 120)
        session.commit()
        identifier = security.id
    endpoint = f"{PREFIX}/{identifier}/company"
    first = decisions_client.put(endpoint, json={
        "expected_revision": 0, "profile": checkpoint_profile(),
    })
    assert first.status_code == 200 and first.json()["thesis"]["status"] == "conditions_met"
    assert first.json()["thesis"]["checkpoints"][0]["period_end"] == "2026-06-30"
    with session_factory() as session:
        old = session.scalar(select(CompanyResearchSnapshot))
        assert old is not None
        first_id, first_payload = old.id, deepcopy(old.payload)
        session.add(security)
        add_fact(session, security, "revenue", "2025-07-01", "2025-09-30", 100)
        add_fact(session, security, "revenue", "2026-07-01", "2026-09-30", 90)
        session.commit()
    changed = decisions_client.get(endpoint)
    assert changed.status_code == 200
    check = changed.json()["thesis"]["checkpoints"][0]
    assert check["period_end"] == "2026-09-30" and check["actual"] == pytest.approx(-10)
    assert check["status"] == "breached" and changed.json()["changes"]["status"] == "changed"
    assert counts(session_factory) == (1, 1, 1, 0, 0)
    captured = decisions_client.post(f"{endpoint}/observations")
    assert captured.status_code == 200
    history = captured.json()["history"]
    assert len(history) == 2 and history[0]["thesis_status"] == "review_required"
    assert history[1]["id"] == first_id and history[1]["thesis_status"] == "conditions_met"
    assert captured.json()["changes"]["status"] == "unchanged"
    with session_factory() as session:
        old = session.get(CompanyResearchSnapshot, first_id)
        assert old is not None and old.payload == first_payload
    assert counts(session_factory) == (1, 1, 2, 0, 0)


def test_company_profile_write_requires_an_existing_watchlist_security(
    decisions_client: TestClient, session_factory: SessionFactory,
) -> None:
    with session_factory() as session:
        security = company(session, "UNLISTED")
        session.commit()
        identifier = security.id
    assert decisions_client.get(f"{PREFIX}/{identifier}/company").status_code == 200
    body = {"expected_revision": 0, "profile": checkpoint_profile()}
    assert decisions_client.put(f"{PREFIX}/{identifier}/company", json=body).status_code == 409
    assert decisions_client.post(f"{PREFIX}/{identifier}/company/observations").status_code == 409
    assert decisions_client.get(f"{PREFIX}/999999/company").status_code == 404
    assert counts(session_factory) == (0, 0, 0, 0, 0)


def test_operating_comparison_visible_during_event_coverage_gap(
    decisions_client: TestClient, researched_company: int,
) -> None:
    security = decisions_client.get(f"/api/v1/securities/{researched_company}").json()
    coverage = security["analysis_coverage"]
    assert coverage["status"] == "missing_snapshot" and coverage["last_effective_at"] is None
    home = BeautifulSoup(decisions_client.get("/").text, "html.parser")
    card = home.select_one(f'.signal-card a[href="/securities/{researched_company}"]').find_parent(
        "article")
    for details in card.select("details"):
        details.decompose()
    assert "2026-09-30" in card.get_text() and "+20.0%" in card.get_text()
    assert "缺覆盖 · 缺 5 日快照" in card.get_text() and "下一观察点" in card.get_text()
    assert "最近一次有效分析 暂无记录" in card.get_text()
    assert "持仓风险" in home.select_one("#holding-risks").text
    watch = BeautifulSoup(decisions_client.get("/watchlist").text, "html.parser")
    link = watch.select_one(f'a[href="/securities/{researched_company}#company-research"]')
    row = link.find_parent("tr")
    assert "+20.0%" in row.text
    assert "缺覆盖" in row.text
    assert security["company_research"]["comparison_evidence_at"][:10] in row.text
    assert row.select_one('[data-field="holding_status"]') and row.select_one('.remove')
    page = decisions_client.get(f"/securities/{researched_company}").text
    assert page.index('id="company-research"') < page.index('id="decision"') < page.index(
        'id="daily-bars"') < page.index('id="bollinger-reference"')
    assert "行情截止日" in page and "反向证据" in page
