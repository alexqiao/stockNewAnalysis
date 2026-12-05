from __future__ import annotations

import re
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import event as sql_event
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Security
from trade_news_analysis.risk_models import ActionDecisionSnapshot, ActionEvaluationResult
from trade_news_analysis.services.action_evaluation import (
    _digest,
    calibration_report,
    evaluate_action_snapshots,
    record_action_snapshot,
)
from trade_news_analysis.services.decision_policy import build_decision_layers

from .test_market_research import FixtureProvider, apple, market_frame

RECORDED = datetime(2026, 9, 14, 22, tzinfo=UTC)
MATURE = datetime(2026, 10, 15, 22, tzinfo=UTC)


def record(
    session: Session,
    *,
    horizon: int = 5,
    now: datetime = RECORDED,
    ready: bool = False,
    evidence_id: int = 1,
    costs: bool = True,
    direction: str = "positive",
    quote_price: float = 100,
) -> dict[str, Any]:
    return record_action_snapshot(
        session,
        apple(session).id,
        horizon,
        {
            "action": {"code": "review", "policy_version": "baseline"},
            "strategy": {
                "policy_version": "candidate-v1",
                "candidate": {"code": direction},
                "execution": {"ready": ready},
            },
        },
        signal={"evidence_event_ids": [evidence_id], "confidence": 0.7},
        market_research={
            "quote": {"price": quote_price},
            "benchmark": {
                "market": "US",
                "symbol": "XLK",
                "currency": "USD",
            },
        },
        risk_plan={
            "costs": {"fee_bps": 10 if costs else None, "slippage_bps": 5 if costs else None}
        },
        now=now,
    )


def provider() -> FixtureProvider:
    frame = market_frame(start="2026-09-01", end="2026-10-15")
    frame["Close"] = frame["Adj Close"] = 102
    frame["High"] = frame["Adj High"] = 103
    benchmark = market_frame(start="2026-09-01", end="2026-10-15")
    benchmark["Close"] = benchmark["Adj Close"] = 101
    return FixtureProvider({"AAPL": frame, "XLK": benchmark})


def test_snapshots_are_deduplicated_and_versioned_inputs_cannot_be_mutated(
    session: Session,
) -> None:
    first = record(session)
    duplicate = record(session, now=RECORDED + timedelta(minutes=10))
    changed = record(session, ready=True)
    assert first["created"] is True
    assert duplicate["created"] is False
    assert duplicate["id"] == first["id"]
    assert changed["id"] != first["id"]
    snapshot = session.get(ActionDecisionSnapshot, first["id"])
    assert snapshot is not None
    assert snapshot.policy_version == "candidate-v1"
    snapshot.direction = "bearish"
    with pytest.raises(ValueError, match="不可修改"):
        session.flush()
    session.rollback()


def test_forward_windows_use_actual_sessions_costs_and_industry_comparison(
    session: Session,
    settings: Settings,
) -> None:
    for horizon in (1, 5, 20):
        record(session, horizon=horizon, ready=True)
    partial = evaluate_action_snapshots(
        session, settings, now=datetime(2026, 9, 16, 22, tzinfo=UTC), provider=provider()
    )
    assert partial["completed"] == 1
    assert partial["pending"] == 2
    finished = evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    assert finished["completed"] == 2
    outcomes = list(session.scalars(select(ActionEvaluationResult)))
    assert len(outcomes) == 3
    five = next(item.payload for item in outcomes if item.payload["horizon"] == 5)
    assert five["entry_date"] == "2026-09-15"
    assert five["exit_date"] == "2026-09-21"
    assert five["absolute_return_pct"] == pytest.approx(2)
    assert five["industry_excess_return_pct"] == pytest.approx(1)
    assert five["net_long_return_pct"] < five["absolute_return_pct"]
    assert five["max_adverse_excursion_pct"] == pytest.approx(-2)
    assert (
        evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())["completed"]
        == 0
    )


def test_action_evaluation_allows_other_writers_during_every_price_request(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    securities = session.scalars(
        select(Security).where(Security.symbol.in_(("AAPL", "MSFT"))).order_by(Security.symbol)
    ).all()
    for security, benchmark in zip(securities, ("XLK", "SPY"), strict=True):
        record_action_snapshot(
            session, security.id, 1,
            {"action": {"code": "hold", "policy_version": "test"}},
            signal={"direction": "bullish"},
            market_research={"benchmark": {"market": "US", "symbol": benchmark}},
            risk_plan={"costs": {"fee_bps": 10, "slippage_bps": 5}}, now=RECORDED,
        )
    session.commit()
    session.expunge_all()
    writes: list[str] = []
    data = market_frame(start="2026-09-01", end="2026-10-15")

    class ConcurrentWriterProvider(FixtureProvider):
        def history(self, market: str, symbol: str, period: str = "6mo") -> pd.DataFrame:
            with session_factory() as writer:
                writer.execute(text("PRAGMA busy_timeout=100"))
                writer.execute(update(Security).where(Security.symbol == "AAPL").values(
                    business_summary=f"Concurrent write during {symbol}"
                ))
                writer.commit()
            writes.append(symbol)
            return super().history(market, symbol, period)

    result = evaluate_action_snapshots(
        session, settings, now=MATURE,
        provider=ConcurrentWriterProvider(dict.fromkeys(("AAPL", "XLK", "MSFT", "SPY"), data)),
    )
    assert writes == ["AAPL", "XLK", "MSFT", "SPY"]
    assert result["completed"] == 2
    assert result["pending"] == 0
    assert len(session.scalars(select(ActionEvaluationResult)).all()) == 2
    session.rollback()
    with session_factory() as reader:
        assert list(reader.scalars(select(ActionEvaluationResult))) == []


def test_cost_unknown_is_preserved_and_negative_event_direction_uses_exit_counterfactual(
    session: Session,
    settings: Settings,
) -> None:
    record(session, costs=False)
    negative = record(session, direction="negative")
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    rows = list(session.scalars(select(ActionEvaluationResult)))
    unknown = next(item.payload for item in rows if item.snapshot_id != negative["id"])
    assert unknown["costs_known"] is False
    assert unknown["net_long_return_pct"] is None
    short = next(item.payload for item in rows if item.snapshot_id == negative["id"])
    assert short["directional_benefit_pct"] == pytest.approx(-2.15)
    assert "非做空收益" in short["interpretation"]


def test_missing_initial_history_never_moves_the_entry_to_a_later_year(
    session: Session,
    settings: Settings,
) -> None:
    record(session, now=datetime(2025, 9, 14, 22, tzinfo=UTC))
    result = evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    assert result["completed"] == 0
    assert result["pending"] == 1


def test_zero_volume_cannot_be_an_entry_or_count_towards_the_horizon(
    session: Session,
    settings: Settings,
) -> None:
    record(session, now=datetime(2026, 9, 11, 22, tzinfo=UTC))
    data_provider = provider()
    frame = data_provider.frames["AAPL"]
    assert not isinstance(frame, Exception)
    frame.loc["2026-09-14", "Volume"] = 0
    pending = evaluate_action_snapshots(
        session, settings, now=datetime(2026, 9, 18, 22, tzinfo=UTC), provider=data_provider
    )
    assert pending["completed"] == 0
    assert pending["pending"] == 1
    complete = evaluate_action_snapshots(session, settings, now=MATURE, provider=data_provider)
    assert complete["completed"] == 1
    outcome = session.scalar(select(ActionEvaluationResult))
    assert outcome is not None
    assert outcome.payload["entry_date"] == "2026-09-15"
    assert outcome.payload["exit_date"] == "2026-09-21"


def test_unverified_adjustments_never_enter_calibration(
    session: Session, settings: Settings
) -> None:
    record(session)
    data_provider = provider()
    frame = data_provider.frames["AAPL"]
    assert not isinstance(frame, Exception)
    frame.attrs["adjustment_status"] = "unavailable"
    result = evaluate_action_snapshots(session, settings, now=MATURE, provider=data_provider)
    assert result["completed"] == 0
    assert result["pending"] == 1


def test_calibration_separates_readiness_versions_and_repeated_event_samples(
    session: Session,
    settings: Settings,
) -> None:
    record(session, evidence_id=1)
    record(session, evidence_id=1, quote_price=101)
    record(session, evidence_id=2)
    record(session, evidence_id=3, ready=True)
    record(session, horizon=20, now=MATURE)
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    report = calibration_report(session, min_samples=2)

    assert report["total_snapshot_count"] == 5
    assert report["completed_count"] == 4
    assert report["pending_count"] == 1
    observations = next(group for group in report["groups"] if not group["execution_ready"])
    assert observations["independent_sample_count"] == 1
    assert observations["duplicates_excluded"] == 2
    assert observations["distinct_entry_date_count"] == 1
    assert observations["direction_accuracy"] is None
    assert observations["industry_excess_sample_count"] == 1
    assert observations["industry_excess_return_percentiles"] is None
    execution = next(group for group in report["groups"] if group["execution_ready"])
    assert execution["status"] == "insufficient_samples"
    assert execution["direction_accuracy"] is None
    assert execution["calibrated_probability"] is None
    assert execution["independent_sample_count"] == 0 and execution["duplicates_excluded"] == 1


def test_action_calibration_keeps_evidence_rules_separate(
    session: Session, settings: Settings,
) -> None:
    saved_ids = []
    for components in ({}, {"evidence_rule_version": "original-sources-v2"}):
        result = record_action_snapshot(
            session, apple(session).id, 1,
            {"action": {"code": "buy_candidate", "policy_version": "same-policy"}},
            signal={"direction": "bullish", "confidence": .8, "evidence_event_ids": [1],
                    "components": components},
            now=RECORDED,
        )
        saved_ids.append(result["id"])
    assert saved_ids[0] != saved_ids[1]
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    groups = calibration_report(session)["groups"]
    assert {row["evidence_rule_version"] for row in groups} == {
        "legacy-v1", "original-sources-v2",
    }
    assert {row["evidence_rule_version"]: row["independent_sample_count"] for row in groups} == {
        "legacy-v1": 1, "original-sources-v2": 0,
    }


@pytest.mark.parametrize("risk", [
    {"status": "stop_triggered"},
    {"status": "ready", "required_reduce_quantity": 100, "max_buy_quantity": 0},
])
def test_snapshot_records_execution_reduction_without_changing_event_direction(
    session: Session, settings: Settings, risk: dict[str, Any],
) -> None:
    signal = {
        "as_of": RECORDED, "direction": "bullish", "confidence": 0.8,
        "conflict": 0.1, "decision_score": 40, "evidence_event_ids": [1],
    }
    strategy = build_decision_layers(
        signal, {}, [{"event_id": 1, "fact_time_verified": True,
                      "first_disclosed_at": RECORDED}],
        {"status": "ready"}, risk, holding_status="long", horizon=5, now=RECORDED,
    )
    assert strategy["execution"]["action_code"] == "reduce"
    result = record_action_snapshot(
        session, apple(session).id, 5,
        {"action": {"code": "hold"}, "strategy": strategy}, signal=signal,
        risk_plan={"costs": {"fee_bps": 10, "slippage_bps": 5}}, now=RECORDED,
    )
    saved = session.get(ActionDecisionSnapshot, result["id"])
    assert saved is not None
    assert saved.action_code == "reduce"
    assert saved.direction == "bullish"
    assert saved.inputs["judgment"]["action"]["code"] == "hold"
    assert saved.inputs["recording_version"] == "execution-actions-v2"
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    outcome = session.scalar(select(ActionEvaluationResult).where(
        ActionEvaluationResult.snapshot_id == saved.id,
    ))
    assert outcome is not None
    assert outcome.payload["direction_correct_gross"] is True
    assert outcome.payload["directional_benefit_pct"] > 0
    assert "不代表" in outcome.payload["interpretation"]


def test_execution_review_overrides_old_hold_and_controls_deduplication(session: Session) -> None:
    judgment: dict[str, Any] = {
        "action": {"code": "hold"},
        "strategy": {
            "policy_version": "same-policy",
            "candidate": {"code": "positive"},
            "execution": {"action_code": "review", "ready": False},
        },
    }
    identifier = apple(session).id
    first = record_action_snapshot(session, identifier, 5, judgment, now=RECORDED)
    reduced = deepcopy(judgment)
    reduced["strategy"]["execution"]["action_code"] = "reduce"
    second = record_action_snapshot(session, identifier, 5, reduced, now=RECORDED)
    assert second["created"] is True
    assert second["id"] != first["id"]
    changed_legacy = deepcopy(judgment)
    changed_legacy["action"]["code"] = "sell_candidate"
    repeated = record_action_snapshot(session, identifier, 5, changed_legacy, now=RECORDED)
    assert repeated["id"] == first["id"]
    assert repeated["created"] is False
    saved = session.get(ActionDecisionSnapshot, first["id"])
    assert saved is not None
    assert saved.action_code == "review"
    assert saved.inputs["judgment"] == judgment


@pytest.mark.parametrize("change", ["supported", "non_critical"])
def test_proof_only_change_creates_new_snapshot_then_deduplicates(
    session: Session, change: str,
) -> None:
    judgment: dict[str, Any] = {"strategy": {
        "policy_version": "proof-review-test", "candidate": {"code": "positive"},
        "execution": {"action_code": "review", "ready": False},
        "proof_verification": {"status": "pending", "conditions": [{
            "event_id": 1, "condition_id": "contract", "text": "合同正式生效",
            "status": "pending", "criticality": "critical", "note": "",
        }]},
    }}
    identifier = apple(session).id
    signal = {"evidence_event_ids": [1], "confidence": 0.8}
    risk = {"inputs": {"portfolio": {"available_cash": None}}}
    market = {"quote": {"price": 100}}
    first = record_action_snapshot(
        session, identifier, 5, judgment, signal=signal, risk_plan=risk,
        market_research=market, now=RECORDED,
    )
    changed = deepcopy(judgment)
    condition = changed["strategy"]["proof_verification"]["conditions"][0]
    condition["status" if change == "supported" else "criticality"] = change
    condition["note"] = "已核对官方原文并记录本条件适用范围"
    second = record_action_snapshot(
        session, identifier, 5, changed, signal=signal, risk_plan=risk,
        market_research=market, now=RECORDED,
    )
    assert second["created"] is True and second["id"] != first["id"]
    repeated = record_action_snapshot(
        session, identifier, 5, changed, signal=signal, risk_plan=risk,
        market_research=market, now=RECORDED + timedelta(minutes=10),
    )
    assert repeated["created"] is False and repeated["id"] == second["id"]
    original = session.get(ActionDecisionSnapshot, first["id"])
    current = session.get(ActionDecisionSnapshot, second["id"])
    assert original is not None and current is not None
    assert original.inputs["judgment"] == judgment
    assert current.inputs["judgment"] == changed
    assert not original.inputs["execution_ready"] and not current.inputs["execution_ready"]


@pytest.mark.parametrize("strategy", [{}, {"execution": {"ready": True}}])
def test_incomplete_strategy_does_not_fall_back_to_old_hold(
    session: Session, strategy: dict[str, Any],
) -> None:
    result = record_action_snapshot(
        session, apple(session).id, 5, {"action": {"code": "hold"}, "strategy": strategy},
        signal={"direction": "bullish"}, now=RECORDED,
    )
    saved = session.get(ActionDecisionSnapshot, result["id"])
    assert saved is not None
    assert saved.action_code == "review"
    assert saved.direction == "neutral"


def test_recording_without_strategy_retains_legacy_action_compatibility(session: Session) -> None:
    result = record_action_snapshot(
        session, apple(session).id, 5,
        {"action": {"code": "hold", "policy_version": "old-rule"}},
        signal={"direction": "bullish"}, now=RECORDED,
    )
    saved = session.get(ActionDecisionSnapshot, result["id"])
    assert saved is not None
    assert saved.action_code == "hold"
    assert saved.policy_version == "old-rule"
    assert saved.direction == "bullish"
    assert saved.inputs["execution_ready"] is True
    assert saved.inputs["recording_version"] == "execution-actions-v2"


def test_new_record_does_not_reuse_matching_legacy_dedupe_key(session: Session) -> None:
    identifier = apple(session).id
    # Freeze the previous identity format: even identical actions need a new recording version.
    legacy_key = _digest({
        "security_id": identifier, "horizon": 5, "policy_version": "candidate-v1",
        "action_code": "review", "candidate": {"code": "positive"}, "execution_ready": False,
        "signal": {"evidence_event_ids": [1], "confidence": 0.7}, "quote": {"price": 100},
        "horizons": None, "benchmark": {"market": "US", "symbol": "XLK", "currency": "USD"},
        "risk_inputs": None, "risk_costs": {"fee_bps": 10, "slippage_bps": 5},
        "valuation": None, "pricing": None,
    })
    original_inputs = {"judgment": {"action": {"code": "review"}}, "legacy_note": "保留原文"}
    legacy = ActionDecisionSnapshot(
        security_id=identifier, horizon=5, as_of=RECORDED, policy_version="candidate-v1",
        market="US", action_code="review", direction="bullish", confidence=0.7,
        dedupe_key=legacy_key, inputs=deepcopy(original_inputs),
    )
    session.add(legacy)
    session.flush()
    created = record(session)
    assert created["created"] is True
    assert created["id"] != legacy.id
    assert created["dedupe_key"] != legacy_key
    assert record(session)["id"] == created["id"]
    session.expire(legacy)
    assert legacy.inputs == original_inputs


def test_calibration_separates_legacy_recording_without_rewriting_historical_inputs(
    session: Session, settings: Settings,
) -> None:
    originals = []
    for evidence_id in (1, 2):
        result = record(session, evidence_id=evidence_id)
        current = session.get(ActionDecisionSnapshot, result["id"])
        assert current is not None
        old_inputs = deepcopy(current.inputs)
        old_inputs.pop("recording_version")
        old = ActionDecisionSnapshot(
            security_id=current.security_id, horizon=current.horizon, as_of=current.as_of,
            policy_version=current.policy_version, market=current.market, action_code="hold",
            direction=current.direction, confidence=current.confidence,
            dedupe_key=f"legacy-{evidence_id}", inputs=old_inputs,
        )
        session.add(old)
        session.flush()
        originals.append((old.id, deepcopy(old_inputs)))
    evaluate_action_snapshots(session, settings, now=MATURE, provider=provider())
    report = calibration_report(session, min_samples=2)
    assert report["completed_count"] == 4
    assert len(report["groups"]) == 2
    assert {group["recording_version"] for group in report["groups"]} == {
        "legacy-v1", "execution-actions-v2",
    }
    for group in report["groups"]:
        current = group["recording_version"] == "execution-actions-v2"
        assert group["independent_sample_count"] == (1 if current else 0)
        assert group["duplicates_excluded"] == (1 if current else 2)
    for identifier, inputs in originals:
        historical = session.get(ActionDecisionSnapshot, identifier)
        assert historical is not None
        assert historical.inputs == inputs
        assert historical.action_code == "hold"
    assert record(session)["created"] is False
    assert "不代表减仓或退出动作的胜率" in report["note"]


def calibration_observation(
    session: Session, index: int, entry: date, *, security_id: int | None = None,
    policy: str = "window-test", ready: bool = False, direction: str = "bullish",
    action: str = "review", confidence: float = .7, known_costs: bool = True,
    known_industry: bool = True, direction_correct: bool = True,
) -> ActionEvaluationResult:
    snapshot = ActionDecisionSnapshot(
        security_id=security_id or apple(session).id, horizon=5,
        as_of=datetime.combine(entry, datetime.min.time(), UTC) - timedelta(days=1)
        + timedelta(seconds=index),
        policy_version=policy, market="US", action_code=action, direction=direction,
        confidence=confidence, dedupe_key=f"calibration-window-{index}",
        inputs={"recording_version": "execution-actions-v2", "execution_ready": ready,
                "evidence_episode_key": f"different-event-set-{index}",
                "evidence_rule_version": "original-sources-v2",
                "freshness_rule_version": "exchange-close-sessions-v1",
                "scoring_rule_version": "evidence-core-max-v3"},
    )
    session.add(snapshot)
    session.flush()
    outcome = ActionEvaluationResult(snapshot_id=snapshot.id, payload={
        "entry_date": entry.isoformat(), "exit_date": (entry + timedelta(days=6)).isoformat(),
        "evaluation_version": "dated-history-v2", "direction_correct_gross": direction_correct,
        "absolute_return_pct": 5, "directional_benefit_pct": 4.9 if known_costs else None,
        "industry_excess_return_pct": 1 if known_industry else None, "max_drawdown_close_pct": -1,
    })
    session.add(outcome)
    session.flush()
    return outcome


def test_thirty_episodes_sharing_three_return_windows_remain_insufficient(session: Session) -> None:
    for index in range(30):
        entry = date(2026, 9, 15) + timedelta(days=(index // 10) * 7)
        calibration_observation(session, index, entry)
    report = calibration_report(session)
    group = report["groups"][0]
    assert report["completed_count"] == group["record_count"] == 30
    assert report["independent_window_count"] == group["independent_sample_count"] == 3
    assert report["duplicates_excluded"] == group["duplicates_excluded"] == 27
    assert group["distinct_entry_date_count"] == 3
    assert report["minimum_samples"] == 30 and report["minimum_trade_dates"] == 10
    assert group["status"] == "insufficient_samples" and group["direction_accuracy"] is None
    assert group["mean_directional_benefit_pct"] is None
    assert group["calibrated_probability"] is None
    assert all(bucket["empirical_direction_accuracy"] is None for bucket in group["reliability"])


def test_first_window_decision_is_selected_before_version_action_and_readiness_groups(
    session: Session,
) -> None:
    entry = date(2026, 9, 15)
    calibration_observation(session, 0, entry, policy="old-rule", direction_correct=False)
    calibration_observation(session, 1, entry, policy="new-rule", ready=True,
                            direction="bearish", action="reduce")
    report = calibration_report(session, min_samples=2, min_trade_dates=2)
    assert report["independent_window_count"] == 1
    old = next(group for group in report["groups"] if group["policy_version"] == "old-rule")
    new = next(group for group in report["groups"] if group["policy_version"] == "new-rule")
    assert old["independent_sample_count"] == 1 and old["record_count"] == 1
    assert new["independent_sample_count"] == 0 and new["duplicates_excluded"] == 1
    assert new["record_count"] == 1 and new["direction_accuracy"] is None


def test_multiple_securities_on_one_trading_date_do_not_satisfy_date_coverage(
    session: Session,
) -> None:
    securities = list(session.scalars(select(Security).where(
        Security.symbol.in_(["AAPL", "MSFT"]),
    )))
    assert len(securities) == 2
    for index, security in enumerate(securities):
        calibration_observation(session, index, date(2026, 9, 15), security_id=security.id)
    group = calibration_report(session, min_samples=2, min_trade_dates=2)["groups"][0]
    assert group["independent_sample_count"] == 2 and group["duplicates_excluded"] == 0
    assert group["distinct_entry_date_count"] == 1 and group["status"] == "insufficient_samples"
    assert group["direction_accuracy"] is None and group["mean_directional_benefit_pct"] is None
    assert group["industry_excess_return_percentiles"] is None
    assert all(bucket["empirical_direction_accuracy"] is None for bucket in group["reliability"])


def test_each_metric_subset_needs_its_own_trading_date_coverage(session: Session) -> None:
    for index in range(4):
        calibration_observation(session, index, date(2026, 9, 15) + timedelta(days=index * 7),
                                confidence=.7 if index < 2 else .9,
                                known_costs=index < 2, known_industry=index < 2)
    group = calibration_report(session, min_samples=2, min_trade_dates=3)["groups"][0]
    assert group["independent_sample_count"] == group["distinct_entry_date_count"] == 4
    assert group["status"] == "descriptive_only" and group["direction_accuracy"] == 1
    assert group["cost_known_sample_count"] == group["cost_known_trade_date_count"] == 2
    assert group["mean_directional_benefit_pct"] is None
    assert group["industry_trade_date_count"] == 2
    assert group["industry_excess_return_percentiles"] is None
    assert all(bucket["empirical_direction_accuracy"] is None for bucket in group["reliability"])
    assert group["calibrated_probability"] is None


@pytest.mark.parametrize("window", [
    {}, {"entry_date": "2026-09-15"},
    {"entry_date": "invalid", "exit_date": "2026-09-21"},
    {"entry_date": "2026-09-21", "exit_date": "2026-09-15"},
])
def test_missing_or_invalid_legacy_window_never_falls_back_to_snapshot_time(
    session: Session, window: dict[str, str],
) -> None:
    outcome = calibration_observation(session, 0, date(2026, 9, 15))
    original = {key: value for key, value in outcome.payload.items()
                if key not in {"entry_date", "exit_date"}}
    original.update(window)
    session.execute(update(ActionEvaluationResult).where(ActionEvaluationResult.id == outcome.id)
                    .values(payload=original))
    session.expire(outcome)
    report = calibration_report(session, min_samples=2, min_trade_dates=2)
    group = report["groups"][0]
    assert report["completed_count"] == 1 and report["independent_window_count"] == 0
    assert group["record_count"] == group["missing_window_count"] == 1
    assert group["duplicates_excluded"] == group["independent_sample_count"] == 0
    assert group["direction_accuracy"] is None and outcome.payload == original


def test_calibration_projection_matches_full_historical_records(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_news_analysis.services import action_evaluation

    from .test_action_counterfactual import observed_provider, save_scenario

    source = save_scenario(session, "buy_candidate")
    session.add(ActionDecisionSnapshot(
        security_id=source.security_id, horizon=source.horizon, as_of=source.as_of,
        policy_version=source.policy_version, market=source.market, action_code=source.action_code,
        direction=source.direction, confidence=source.confidence, dedupe_key="null-rule-version",
        inputs={**source.inputs, "scoring_rule_version": None},
    ))
    evaluate_action_snapshots(session, settings, now=MATURE, provider=observed_provider())
    for index, day in enumerate((1, 1, 10)):
        calibration_observation(session, index, date(2026, 9, day), known_costs=index != 0,
                                direction_correct=index != 0)
    record(session)
    session.flush()
    statements = []

    def record_sql(conn: Any, cursor: Any, sql: str, *args: Any) -> None:
        statements.append(sql.lower())

    engine = session.get_bind()
    sql_event.listen(engine, "before_cursor_execute", record_sql)
    try:
        projected = calibration_report(session, min_samples=2, min_trade_dates=2)
    finally:
        sql_event.remove(engine, "before_cursor_execute", record_sql)
    assert projected["action_counterfactual"]["complete_count"] == 2
    full_column = re.compile(r"(?:select|,)\s*(?:action_decision_snapshots\.inputs|"
                             r"action_evaluation_results\.payload)\s*(?:as\s+\w+\s*)?(?:,|from\b)")
    assert not any(full_column.search(sql) for sql in statements)
    full = list(session.execute(select(ActionDecisionSnapshot, ActionEvaluationResult).outerjoin(
        ActionEvaluationResult, ActionEvaluationResult.snapshot_id == ActionDecisionSnapshot.id,
    ).order_by(ActionDecisionSnapshot.as_of, ActionDecisionSnapshot.id)).tuples())
    monkeypatch.setattr(action_evaluation, "_calibration_records", lambda _: full)
    assert projected == calibration_report(session, min_samples=2, min_trade_dates=2)
