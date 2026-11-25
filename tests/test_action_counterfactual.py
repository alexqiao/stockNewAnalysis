from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.risk_models import ActionDecisionSnapshot, ActionEvaluationResult
from trade_news_analysis.services.action_counterfactual import EVALUATION_VERSION, RECORDING_VERSION
from trade_news_analysis.services.action_evaluation import (
    _evaluate_window,
    calibration_report,
    evaluate_action_snapshots,
    record_action_snapshot,
)
from trade_news_analysis.services.market_research import analyze_market_frame
from trade_news_analysis.services.scoring import SCORING_VERSION

from .test_action_evaluation import MATURE, RECORDED
from .test_market_research import FixtureProvider, apple, market_frame


def frozen_inputs(
    session: Session, *, now: datetime = RECORDED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    security = apple(session)
    market = analyze_market_frame(security, market_frame(end=now.date().isoformat()), now=now)
    risk = {
        "inputs": {
            "security": {"current_quantity": 100, "lot_size": 1, "max_participation_pct": .1,
                         "max_weight": .5, "risk_budget_pct": .1, "stop_price": 80,
                         "sector_current_weight": .1, "sector_limit_pct": .7},
            "portfolio": {"total_value": 100000, "available_cash": 10000, "currency": "USD"},
            "holdings_source": {"active": False, "source": "manual", "stale": False,
                                "blockers": []},
        },
        "operation_readiness": {"buy": {"ready": True}, "reduce": {"ready": True}},
        "max_buy_quantity": 50, "required_reduce_quantity": 50, "max_reduce_quantity_now": 50,
        "daily_liquidity_quantity_cap": 1000, "target_quantity_cap": 500,
        "costs": {"fee_bps": 100, "slippage_bps": 0, "basis": "per_side"},
    }
    return risk, market


def save_scenario(
    session: Session, action: str, *, risk: dict[str, Any] | None = None,
    market: dict[str, Any] | None = None, evidence_id: int = 1, now: datetime = RECORDED,
) -> ActionDecisionSnapshot:
    default_risk, default_market = frozen_inputs(session, now=now)
    saved = record_action_snapshot(
        session, apple(session).id, 5,
        {"strategy": {"policy_version": "scenario-test", "candidate": {"code": "positive"},
                      "execution": {"action_code": action, "ready": True}}},
        signal={"evidence_event_ids": [evidence_id], "components": {
            "scoring_rule_version": SCORING_VERSION,
        }},
        risk_plan=risk if risk is not None else default_risk,
        market_research=market if market is not None else default_market, now=now,
    )
    snapshot = session.get(ActionDecisionSnapshot, saved["id"])
    assert snapshot is not None
    return snapshot


def observed_provider(*, opening: float = 100, close: float = 110) -> FixtureProvider:
    frame = market_frame(start="2026-09-01", end="2026-10-15", price=opening)
    frame["Close"] = frame["Adj Close"] = close
    frame["High"] = frame["Adj High"] = max(opening, close) + 2
    frame["Low"] = frame["Adj Low"] = min(opening, close) - 2
    return FixtureProvider({"AAPL": frame})


def result_for(session: Session, snapshot: ActionDecisionSnapshot) -> dict[str, Any]:
    result = session.scalar(select(ActionEvaluationResult).where(
        ActionEvaluationResult.snapshot_id == snapshot.id,
    ))
    assert result is not None
    return result.payload["action_counterfactual"]


def test_same_bullish_window_distinguishes_buy_reduce_and_unchanged_scenarios(
    session: Session, settings: Settings,
) -> None:
    buy, reduce, wait = [save_scenario(session, action) for action in
                         ("buy_candidate", "reduce", "wait")]
    report = evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    assert report["completed"] == 3
    expected = [(buy, 450, "risk_capacity_buy"), (reduce, -550, "risk_capacity_reduce"),
                (wait, 0, "unchanged_position")]
    for snapshot, difference, scenario_type in expected:
        result = result_for(session, snapshot)
        assert result["status"] == "complete" and result["scenario_type"] == scenario_type
        assert result["incremental_pnl_amount"] == pytest.approx(difference)
        assert result["baseline_pnl_amount"] == pytest.approx(1000)
        assert result["incremental_portfolio_return_pct"] == pytest.approx(difference / 1000)
        assert result["recording_version"] == RECORDING_VERSION
        assert result["evaluation_version"] == EVALUATION_VERSION
        assert "不是交易指令" in result["scope_note"] and "盘中止损" in result["scope_note"]
    assert result_for(session, buy)["trade_cost_amount"] == 50
    assert result_for(session, wait)["comparison"] == "unchanged"
    directional = list(session.scalars(select(ActionEvaluationResult)))
    assert all(item.payload["direction_correct_gross"] for item in directional)


def test_reduce_does_not_require_cash_or_nav_and_never_invents_portfolio_return(
    session: Session, settings: Settings,
) -> None:
    risk, _ = frozen_inputs(session)
    risk["inputs"]["portfolio"].update(available_cash=None, total_value=None, currency=None)
    reduce = save_scenario(session, "reduce", risk=risk)
    assert reduce.inputs["action_counterfactual"]["status"] == "ready"
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider(close=90))
    result = result_for(session, reduce)
    assert result["status"] == "complete" and result["incremental_pnl_amount"] == pytest.approx(450)
    assert result["incremental_portfolio_return_pct"] is None
    assert result["notes"][0]["code"] == "portfolio_return_unavailable"


@pytest.mark.parametrize("change,reason", [
    ("quantity", "position_unknown"), ("cash", "cash_unknown"), ("costs", "costs_unknown"),
    ("cap", "quantity_unknown"), ("stale", "holdings_unusable"),
    ("currency", "quote_unusable"), ("anchor", "quote_anchor_missing"),
])
def test_missing_frozen_inputs_are_explicitly_unavailable_before_maturity(
    session: Session, change: str, reason: str,
) -> None:
    risk, market = frozen_inputs(session)
    if change == "quantity":
        risk["inputs"]["security"]["current_quantity"] = None
    elif change == "cash":
        risk["inputs"]["portfolio"]["available_cash"] = None
    elif change == "costs":
        risk["costs"]["slippage_bps"] = None
    elif change == "cap":
        risk["max_buy_quantity"] = None
    elif change == "stale":
        risk["inputs"]["holdings_source"]["stale"] = True
    elif change == "currency":
        market["quote"]["currency"] = "CNY"
    else:
        market["bars"] = []
    snapshot = save_scenario(session, "buy_candidate", risk=risk, market=market)
    frozen = snapshot.inputs["action_counterfactual"]
    assert frozen["status"] == "unavailable"
    assert reason in {item["code"] for item in frozen["reasons"]}
    report = calibration_report(session)["action_counterfactual"]
    assert report["unavailable_count"] == 1 and report["complete_count"] == 0
    assert reason in {item["code"] for item in report["unavailable_by_reason"]}


@pytest.mark.parametrize("cash,reason", [(10000, "entry_cash_exceeded"),
                                         (100000, "entry_risk_exceeded")])
def test_entry_gap_rechecks_frozen_cash_and_risk_without_resizing(
    session: Session, settings: Settings, cash: float, reason: str,
) -> None:
    risk, _ = frozen_inputs(session)
    risk["inputs"]["portfolio"]["available_cash"] = cash
    snapshot = save_scenario(session, "buy_candidate", risk=risk)
    original = deepcopy(snapshot.inputs)
    evaluate_action_snapshots(session, settings, now=MATURE,
                              provider=observed_provider(opening=200, close=210))
    result = result_for(session, snapshot)
    assert result["status"] == "unavailable" and result["reasons"][0]["code"] == reason
    assert snapshot.inputs == original
    assert snapshot.inputs["action_counterfactual"]["proposed_delta_quantity"] == 50


@pytest.mark.parametrize("kind,reason", [
    ("volume", "entry_liquidity_exceeded"), ("adjustment", "corporate_action_ambiguous"),
    ("basis", "window_price_basis"),
])
def test_entry_market_constraints_do_not_create_fictitious_fills(
    session: Session, settings: Settings, kind: str, reason: str,
) -> None:
    snapshot = save_scenario(session, "reduce")
    provider = observed_provider()
    frame = provider.frames["AAPL"]
    assert not isinstance(frame, Exception)
    if kind == "volume":
        frame["Volume"] = 100
    elif kind == "adjustment":
        for field in ("Open", "High", "Low", "Close"):
            frame[f"Adj {field}"] *= .5
    else:
        frame.attrs["price_basis"] = "split_adjusted"
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider)
    result = result_for(session, snapshot)
    assert result["status"] == "unavailable" and result["reasons"][0]["code"] == reason


@pytest.mark.parametrize("volume_unit", [None, "unknown", "lots"])
@pytest.mark.parametrize("action", ["buy_candidate", "reduce", "wait"])
def test_window_requires_share_volume_for_adjustments_but_not_unchanged_positions(
    session: Session, volume_unit: str | None, action: str,
) -> None:
    snapshot = save_scenario(session, action)
    frame = observed_provider().frames["AAPL"]
    assert not isinstance(frame, Exception)
    if volume_unit is None:
        frame.attrs.pop("volume_unit")
    else:
        frame.attrs["volume_unit"] = volume_unit
    payload = _evaluate_window(snapshot, frame, apple(session), MATURE, None)
    assert payload is not None and payload["direction_correct_gross"] is True
    result = payload["action_counterfactual"]
    if action == "wait":
        assert result["status"] == "complete"
        assert result["comparison"] == "unchanged"
        assert result["incremental_pnl_amount"] == 0
    else:
        assert result["status"] == "unavailable"
        assert result["reasons"][0]["code"] == "entry_volume_unit_unknown"
        assert "以股计量" in result["reasons"][0]["reason"]
        assert "incremental_pnl_amount" not in result


def test_report_deduplicates_windows_excludes_wait_from_adjustment_statistics_and_keeps_legacy(
    session: Session, settings: Settings,
) -> None:
    first = save_scenario(session, "buy_candidate")
    risk, _ = frozen_inputs(session)
    risk["max_buy_quantity"] = 40
    save_scenario(session, "buy_candidate", risk=risk)
    save_scenario(session, "buy_candidate", evidence_id=2, now=RECORDED + timedelta(days=1))
    save_scenario(session, "wait", evidence_id=3, now=RECORDED + timedelta(days=2))
    old = save_scenario(session, "reduce", evidence_id=4)
    legacy_inputs = deepcopy(old.inputs)
    legacy_inputs.pop("action_counterfactual")
    session.execute(update(ActionDecisionSnapshot).where(
        ActionDecisionSnapshot.id == old.id,
    ).values(inputs=legacy_inputs))
    session.commit()
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    default = calibration_report(session, min_samples=2)["action_counterfactual"]
    assert all(group["mean_incremental_pnl_amount"] is None for group in default["groups"])
    report = calibration_report(session, min_samples=2, min_trade_dates=2)["action_counterfactual"]
    assert report["complete_count"] == 4 and report["legacy_unavailable_count"] == 1
    buy = next(group for group in report["groups"] if group["action_code"] == "buy_candidate")
    assert buy["record_count"] == 3 and buy["independent_sample_count"] == 2
    assert buy["duplicates_excluded"] == 1
    assert buy["distinct_entry_date_count"] == buy["adjustment_trade_date_count"] == 2
    assert buy["mean_incremental_pnl_amount"] == pytest.approx(450)
    assert buy["samples"][0]["snapshot_id"] == first.id
    wait = next(group for group in report["groups"] if group["action_code"] == "wait")
    assert wait["adjustment_sample_count"] == 0 and wait["unchanged_sample_count"] == 1
    assert wait["mean_incremental_pnl_amount"] is None
    session.refresh(old)
    assert old.inputs == legacy_inputs


def test_counterfactual_uses_global_first_window_before_selecting_action_scenarios(
    session: Session, settings: Settings,
) -> None:
    first = save_scenario(session, "wait", evidence_id=1)
    save_scenario(session, "buy_candidate", evidence_id=2)
    save_scenario(session, "reduce", evidence_id=3)
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    report = calibration_report(session, min_samples=2, min_trade_dates=2)
    assert report["independent_window_count"] == 1 and report["duplicates_excluded"] == 2
    groups = report["action_counterfactual"]["groups"]
    wait = next(group for group in groups if group["action_code"] == "wait")
    assert wait["independent_sample_count"] == 1 and wait["samples"][0]["snapshot_id"] == first.id
    for group in groups:
        assert group["adjustment_sample_count"] == 0
        assert group["mean_incremental_pnl_amount"] is None
        if group["action_code"] != "wait":
            assert group["record_count"] == group["duplicates_excluded"] == 1
            assert group["independent_sample_count"] == 0 and group["samples"] == []


def test_counterfactual_does_not_invent_an_independent_window_for_legacy_outcomes(
    session: Session, settings: Settings,
) -> None:
    snapshot = save_scenario(session, "buy_candidate")
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    outcome = session.scalar(select(ActionEvaluationResult).where(
        ActionEvaluationResult.snapshot_id == snapshot.id,
    ))
    assert outcome is not None
    original = {key: value for key, value in outcome.payload.items()
                if key not in {"entry_date", "exit_date"}}
    session.execute(update(ActionEvaluationResult).where(ActionEvaluationResult.id == outcome.id)
                    .values(payload=original))
    session.expire(outcome)
    group = calibration_report(session)["action_counterfactual"]["groups"][0]
    assert group["record_count"] == group["missing_window_count"] == 1
    assert group["independent_sample_count"] == 0 and group["mean_incremental_pnl_amount"] is None
    assert outcome.payload == original


def test_counterfactual_is_visible_through_existing_api_and_page(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    save_scenario(session, "buy_candidate")
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    session.commit()
    with TestClient(create_app(settings=settings, session_factory=session_factory)) as client:
        response = client.get("/api/v1/research/calibration")
        assert response.status_code == 200
        report = response.json()["action_counterfactual"]
        assert report["complete_count"] == 1
        assert report["groups"][0]["samples"][0]["incremental_pnl_amount"] == pytest.approx(450)
        page = client.get("/research")
        assert page.status_code == 200 and "data-counterfactual-scope" in page.text
        assert "不是交易指令或成交记录" in page.text


def test_saved_earnings_scenarios_and_quantity_capacity_change_snapshot_identity(
    session: Session,
) -> None:
    risk, market = frozen_inputs(session)
    judgment = {"strategy": {"policy_version": "scenario", "candidate": {"code": "positive"},
                             "execution": {"action_code": "buy_candidate", "ready": True},
                             "earnings_scenarios": [{"revision": 1, "input_fingerprint": "first"}]}}
    first = record_action_snapshot(session, apple(session).id, 5, judgment, risk_plan=risk,
                                   market_research=market, now=RECORDED)
    judgment["strategy"]["earnings_scenarios"] = [{"revision": 2, "input_fingerprint": "second"}]
    second = record_action_snapshot(session, apple(session).id, 5, judgment, risk_plan=risk,
                                    market_research=market, now=RECORDED)
    assert first["id"] != second["id"]
    risk["max_buy_quantity"] = 40
    third = record_action_snapshot(session, apple(session).id, 5, judgment, risk_plan=risk,
                                   market_research=market, now=RECORDED)
    assert third["id"] != second["id"]


def test_existing_directional_result_is_not_rewritten_or_silently_counterfactually_backfilled(
    session: Session, settings: Settings,
) -> None:
    snapshot = save_scenario(session, "buy_candidate")
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    outcome = session.scalar(select(ActionEvaluationResult).where(
        ActionEvaluationResult.snapshot_id == snapshot.id,
    ))
    assert outcome is not None
    legacy_payload = deepcopy(outcome.payload)
    legacy_payload.pop("action_counterfactual")
    session.execute(update(ActionEvaluationResult).where(ActionEvaluationResult.id == outcome.id)
                    .values(payload=legacy_payload))
    session.commit()
    report = evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    assert report["completed"] == 0
    session.refresh(outcome)
    assert outcome.payload == legacy_payload
    counters = calibration_report(session)["action_counterfactual"]
    assert counters["legacy_unavailable_count"] == 1 and counters["complete_count"] == 0
