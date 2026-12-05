from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.main import create_app
from trade_news_analysis.models import Security, SecuritySignalSnapshot, SignalOutcome
from trade_news_analysis.services.evaluation import EVALUATION_VERSION
from trade_news_analysis.services.evidence import EVIDENCE_RULE_VERSION
from trade_news_analysis.services.metrics import _rank_ic_summary, build_metrics
from trade_news_analysis.services.scoring import (
    FRESHNESS_RULE_VERSION,
    LEGACY_FRESHNESS_RULE_VERSION,
    LEGACY_SCORING_VERSION,
    SCORING_VERSION,
    rebuild_signal_snapshots,
)


def metric_row(
    symbol: str,
    score: float,
    excess_return: float,
    as_of: datetime,
) -> tuple[SignalOutcome, SecuritySignalSnapshot, Security]:
    security = Security(market="US", exchange="NASDAQ", symbol=symbol, name=symbol)
    snapshot = SecuritySignalSnapshot(
        security=security,
        as_of=as_of,
        horizon=5,
        score=score,
        direction="bullish",
        components={"research_score": score, "decision_score": score,
                    "scoring_rule_version": SCORING_VERSION,
                    "evidence_rule_version": EVIDENCE_RULE_VERSION,
                    "freshness_rule_version": FRESHNESS_RULE_VERSION},
    )
    outcome = SignalOutcome(snapshot=snapshot, excess_return_pct=excess_return)
    return outcome, snapshot, security


def test_rank_ic_summary_handles_periods_ties_and_icir() -> None:
    first = datetime(2026, 1, 1, tzinfo=UTC)
    second = first + timedelta(days=1)
    rows = [
        metric_row("A", 1, 10, first),
        metric_row("B", 1, 10, first),
        metric_row("C", 2, 20, first),
        metric_row("A", 1, 30, second),
        metric_row("B", 2, 20, second),
        metric_row("C", 3, 10, second),
    ]

    result = _rank_ic_summary(rows)

    assert result["rank_ic_periods"] == 2
    assert result["rank_ic_mean"] == pytest.approx(0)
    assert result["rank_ic_std"] == pytest.approx(2**0.5)
    assert result["rank_icir"] == pytest.approx(0)
    assert result["rank_ic_positive_rate"] == pytest.approx(0.5)


def test_rank_ic_summary_rejects_small_or_constant_cross_sections() -> None:
    as_of = datetime(2026, 1, 1, tzinfo=UTC)
    too_small = [metric_row("A", 1, 1, as_of), metric_row("B", 2, 2, as_of)]
    constant = [
        metric_row("A", 1, 1, as_of),
        metric_row("B", 1, 2, as_of),
        metric_row("C", 1, 3, as_of),
    ]
    assert _rank_ic_summary(too_small)["rank_ic_periods"] == 0
    assert _rank_ic_summary(constant)["rank_ic_mean"] is None


def test_rank_icir_is_unavailable_when_period_values_have_zero_deviation() -> None:
    first = datetime(2026, 1, 1, tzinfo=UTC)
    second = first + timedelta(days=1)
    rows = [
        metric_row(symbol, score, score, as_of)
        for as_of in (first, second)
        for symbol, score in (("A", 1), ("B", 2), ("C", 3))
    ]
    result = _rank_ic_summary(rows)
    assert result["rank_ic_periods"] == 2
    assert result["rank_ic_std"] == pytest.approx(0)
    assert result["rank_icir"] is None


def test_build_metrics_uses_full_cross_section_for_rank_ic(session: Session) -> None:
    securities = session.scalars(
        select(Security).where(Security.market == "US").order_by(Security.id).limit(3)
    ).all()
    assert len(securities) == 3
    as_of = datetime(2026, 1, 5, 12, tzinfo=UTC)
    observed_at = as_of + timedelta(days=10)
    for rank, (security, score, excess_return) in enumerate(
        zip(securities, [10.0, 20.0, 30.0], [1.0, 2.0, 3.0], strict=True),
        1,
    ):
        snapshot = SecuritySignalSnapshot(
            security_id=security.id,
            as_of=as_of,
            horizon=5,
            score=score,
            direction="bullish",
            confidence=0.8,
            conflict=0,
            rank=rank,
            components={"research_score": score, "decision_score": score,
                        "scoring_rule_version": SCORING_VERSION,
                    "evidence_rule_version": EVIDENCE_RULE_VERSION,
                    "freshness_rule_version": FRESHNESS_RULE_VERSION},
        )
        session.add(snapshot)
        session.flush()
        session.add(
            SignalOutcome(
                evaluation_version=EVALUATION_VERSION,
                snapshot_id=snapshot.id,
                baseline_at=as_of,
                observed_at=observed_at,
                entry_price=100,
                exit_price=101 + excess_return,
                benchmark_entry=100,
                benchmark_exit=101,
                return_pct=1 + excess_return,
                benchmark_return_pct=1,
                excess_return_pct=excess_return,
                predicted_direction="bullish",
                actual_direction="bullish",
                correct=True,
            )
        )
    session.commit()

    result = build_metrics(session, top_k=1)
    assert result["sample_size"] == 1
    assert result["rank_ic_periods"] == 1
    assert result["rank_ic_mean"] == pytest.approx(1)
    assert result["by_market"]["US"]["rank_ic_mean"] == pytest.approx(1)

    assert build_metrics(session, market="A")["rank_ic_periods"] == 0
    assert build_metrics(session, market="US", horizon=1)["rank_ic_periods"] == 0
    assert build_metrics(session, market="US", horizon=5)["rank_ic_periods"] == 1

    single_security = build_metrics(session, security_id=securities[0].id)
    assert single_security["rank_ic_periods"] == 0
    assert single_security["rank_ic_mean"] is None


def test_build_metrics_excludes_unranked_and_deduplicates_entry_session(
    session: Session,
) -> None:
    securities = session.scalars(
        select(Security).where(Security.market == "US").order_by(Security.id).limit(2)
    ).all()
    assert len(securities) == 2
    as_of = datetime(2026, 1, 5, 12, tzinfo=UTC)
    baseline = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
    for offset in (0, 1):
        snapshot = SecuritySignalSnapshot(
            security_id=securities[0].id,
            as_of=as_of + timedelta(hours=offset),
            horizon=5,
            score=20 + offset,
            direction="bullish",
            confidence=0.8,
            rank=1,
            components={"research_score": 20 + offset, "decision_score": 20 + offset,
                        "scoring_rule_version": SCORING_VERSION,
                        "evidence_rule_version": EVIDENCE_RULE_VERSION,
                        "freshness_rule_version": FRESHNESS_RULE_VERSION},
        )
        session.add(snapshot)
        session.flush()
        session.add(
            SignalOutcome(
                evaluation_version=EVALUATION_VERSION,
                snapshot_id=snapshot.id,
                baseline_at=baseline,
                observed_at=baseline + timedelta(days=7),
                entry_price=100,
                exit_price=102,
                benchmark_entry=100,
                benchmark_exit=101,
                return_pct=2,
                benchmark_return_pct=1,
                excess_return_pct=1,
                predicted_direction="bullish",
                actual_direction="bullish",
                correct=True,
            )
        )
    unranked = SecuritySignalSnapshot(
        security_id=securities[1].id,
        as_of=as_of,
        horizon=5,
        score=-20,
        direction="bearish",
        confidence=0.8,
        rank=None,
        components={"research_score": -20, "decision_score": -20,
                    "scoring_rule_version": SCORING_VERSION,
                    "evidence_rule_version": EVIDENCE_RULE_VERSION,
                    "freshness_rule_version": FRESHNESS_RULE_VERSION},
    )
    session.add(unranked)
    session.flush()
    session.add(
        SignalOutcome(
            evaluation_version=EVALUATION_VERSION,
            snapshot_id=unranked.id,
            baseline_at=baseline,
            observed_at=baseline + timedelta(days=7),
            entry_price=100,
            exit_price=98,
            benchmark_entry=100,
            benchmark_exit=101,
            return_pct=-2,
            benchmark_return_pct=1,
            excess_return_pct=-3,
            predicted_direction="bearish",
            actual_direction="bearish",
            correct=True,
        )
    )
    session.commit()

    result = build_metrics(session, market="US", horizon=5, top_k=10)

    assert result["sample_size"] == 1
    assert result["decision_periods"] == 1


@pytest.mark.parametrize("rule", [EVIDENCE_RULE_VERSION, "legacy-v1"])
def test_top_one_replays_competitor_updates_additions_and_withdrawals(
    session: Session, monkeypatch: pytest.MonkeyPatch, rule: str,
) -> None:
    a, b, c = session.scalars(select(Security).where(Security.market == "US")
                              .order_by(Security.id).limit(3)).all()
    entry = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
    scores = {a.id: 50, b.id: 40}
    returns = {a.id: 1, b.id: 2, c.id: 3}

    def aggregate(
        security: Security, horizon: int, at: datetime,
    ) -> SecuritySignalSnapshot | None:
        score = scores.get(security.id)
        if horizon != 5 or score is None:
            return None
        return SecuritySignalSnapshot(
            security_id=security.id, as_of=at, horizon=horizon, direction="bullish",
            score=score, confidence=0.8, conflict=0, evidence_event_ids=[],
            components={"decision_score": score, "scoring_rule_version": SCORING_VERSION,
                        "freshness_rule_version": FRESHNESS_RULE_VERSION,
                        "evidence_rule_version": rule},
        )

    def evaluate(snapshot: SecuritySignalSnapshot) -> None:
        excess = returns[snapshot.security_id]
        session.add(SignalOutcome(
            snapshot_id=snapshot.id, evaluation_version=EVALUATION_VERSION,
            baseline_at=entry, observed_at=entry + timedelta(days=7),
            entry_price=100, exit_price=100 + excess, benchmark_entry=100, benchmark_exit=100,
            return_pct=excess, benchmark_return_pct=0, excess_return_pct=excess,
            predicted_direction="bullish", actual_direction="bullish", correct=True,
        ))
        session.commit()

    def report_for(security_id: int | None = None) -> dict[str, Any]:
        result = build_metrics(session, market="US", horizon=5, top_k=1, security_id=security_id)
        return result["by_evidence_rule_version"][rule]

    def winner(security: Security) -> None:
        report = report_for()
        assert report["sample_size"] == 1
        assert report["average_excess_return_pct"] == returns[security.id]
        assert report_for(security.id)["sample_size"] == 1

    monkeypatch.setattr("trade_news_analysis.services.scoring.aggregate_security", aggregate)
    originals = rebuild_signal_snapshots(session, entry - timedelta(hours=4))
    for snapshot in originals:
        evaluate(snapshot)
    winner(a)
    scores[b.id] = 60
    updated, = rebuild_signal_snapshots(session, entry - timedelta(hours=3))
    evaluate(updated)
    winner(b)
    assert report_for(a.id)["sample_size"] == 0

    scores[c.id] = 70
    added, = rebuild_signal_snapshots(session, entry - timedelta(hours=2))
    assert report_for()["sample_size"] == 0
    evaluate(added)
    winner(c)
    c.active = False
    withdrawn, = rebuild_signal_snapshots(session, entry - timedelta(hours=1))
    assert withdrawn.direction == "neutral" and withdrawn.outcome is None
    winner(b)
    scores[a.id] = 90
    rebuild_signal_snapshots(session, entry + timedelta(minutes=5))
    winner(b)
    assert {snap.security_id: snap.rank for snap in originals} == {a.id: 1, b.id: 2}


@pytest.mark.parametrize("include_strict", [False, True])
def test_metrics_keep_evaluation_versions_separate(
    session: Session, include_strict: bool,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    baseline = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
    versions = [("legacy-v1", -5.0)]
    if include_strict:
        versions.insert(0, (EVALUATION_VERSION, 5.0))
    for offset, (version, excess_return) in enumerate(versions):
        snapshot = SecuritySignalSnapshot(
            security_id=security.id, as_of=baseline - timedelta(hours=2 - offset),
            horizon=5, score=70, direction="bullish", rank=1, confidence=0.8,
            components={"decision_score": 70, "scoring_rule_version": SCORING_VERSION,
                        "evidence_rule_version": (
                EVIDENCE_RULE_VERSION if version == EVALUATION_VERSION else "legacy-v1"
            ), "freshness_rule_version": (
                FRESHNESS_RULE_VERSION if version == EVALUATION_VERSION
                else LEGACY_FRESHNESS_RULE_VERSION
            )},
        )
        session.add(snapshot)
        session.flush()
        session.add(SignalOutcome(
            snapshot_id=snapshot.id, evaluation_version=version,
            baseline_at=baseline, observed_at=baseline + timedelta(days=7),
            entry_price=100, exit_price=100 + excess_return,
            benchmark_entry=100, benchmark_exit=100, return_pct=excess_return,
            benchmark_return_pct=0, excess_return_pct=excess_return,
            predicted_direction="bullish", actual_direction="bullish" if offset == 0 else "bearish",
            correct=excess_return > 0,
        ))
    session.commit()

    result = build_metrics(session, security_id=security.id)

    assert result["evaluation_version"] == EVALUATION_VERSION
    assert result["sample_size"] == int(include_strict)
    assert result["average_excess_return_pct"] == (5.0 if include_strict else None)
    versions_report = result["by_evaluation_version"]
    assert versions_report["legacy-v1"]["sample_size"] == 1
    assert versions_report["legacy-v1"]["average_excess_return_pct"] == -5
    assert versions_report[EVALUATION_VERSION]["sample_size"] == int(include_strict)


def test_same_validation_version_never_mixes_evidence_rules(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    baseline = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
    rules = [None, EVIDENCE_RULE_VERSION, "mixed:legacy-v1+original-sources-v2"]
    for offset, rule in enumerate(rules):
        components: dict[str, Any] = {
            "scoring_rule_version": SCORING_VERSION,
            "decision_score": 70, "freshness_rule_version": FRESHNESS_RULE_VERSION,
        }
        if rule is not None:
            components["evidence_rule_version"] = rule
        snapshot = SecuritySignalSnapshot(
            security_id=security.id, as_of=baseline - timedelta(hours=3 - offset),
            horizon=1, score=70, direction="bullish", rank=1, components=components,
        )
        session.add(snapshot)
        session.flush()
        session.add(SignalOutcome(
            snapshot_id=snapshot.id, evaluation_version=EVALUATION_VERSION,
            baseline_at=baseline, observed_at=baseline + timedelta(hours=7),
            entry_price=100, exit_price=101 + offset, benchmark_entry=100, benchmark_exit=100,
            return_pct=1 + offset, benchmark_return_pct=0, excess_return_pct=1 + offset,
            predicted_direction="bullish", actual_direction="bullish", correct=True,
        ))
    session.commit()
    report = build_metrics(session)
    assert report["sample_size"] == 1
    assert report["average_excess_return_pct"] == 2
    assert report["evidence_rule_version"] == EVIDENCE_RULE_VERSION
    by_rule = report["by_evidence_rule_version"]
    assert {key: group["sample_size"] for key, group in by_rule.items()} == {
        "legacy-v1": 1, EVIDENCE_RULE_VERSION: 1, "mixed:legacy-v1+original-sources-v2": 1,
    }
    assert by_rule["legacy-v1"]["average_excess_return_pct"] == 1


def test_metrics_never_mix_freshness_versions_or_rewrite_legacy(session: Session) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security is not None
    baseline = datetime(2026, 1, 6, 14, 30, tzinfo=UTC)
    snapshots = []
    for offset, freshness in enumerate((None, FRESHNESS_RULE_VERSION)):
        components: dict[str, Any] = {
            "scoring_rule_version": SCORING_VERSION,
            "decision_score": 70, "evidence_rule_version": EVIDENCE_RULE_VERSION,
        }
        if freshness is not None:
            components["freshness_rule_version"] = freshness
        snapshot = SecuritySignalSnapshot(
            security_id=security.id, as_of=baseline - timedelta(hours=2 - offset),
            horizon=1, score=70, direction="bullish", rank=1, components=components,
        )
        session.add(snapshot)
        session.flush()
        snapshots.append(snapshot)
        excess = -5 if freshness is None else 5
        session.add(SignalOutcome(
            snapshot_id=snapshot.id, evaluation_version=EVALUATION_VERSION,
            baseline_at=baseline, observed_at=baseline + timedelta(hours=7),
            entry_price=100, exit_price=100 + excess, benchmark_entry=100, benchmark_exit=100,
            return_pct=excess, benchmark_return_pct=0, excess_return_pct=excess,
            predicted_direction="bullish", actual_direction="bearish" if excess < 0 else "bullish",
            correct=excess > 0,
        ))
    session.commit()
    report = build_metrics(session)
    assert report["sample_size"] == 1
    assert report["average_excess_return_pct"] == 5
    assert report["freshness_rule_version"] == FRESHNESS_RULE_VERSION
    groups = report["by_freshness_rule_version"]
    assert groups[LEGACY_FRESHNESS_RULE_VERSION]["sample_size"] == 1
    assert groups[LEGACY_FRESHNESS_RULE_VERSION]["average_excess_return_pct"] == -5
    assert "freshness_rule_version" not in snapshots[0].components


def test_perfect_bearish_ranking_and_mixed_top_k_are_reported_by_direction() -> None:
    from trade_news_analysis.services.metrics import _version_metrics

    moment = datetime(2026, 1, 5, 12, tzinfo=UTC)
    rows = []
    for identifier, (score, excess, rank) in enumerate(((-90, -9, 1), (-60, -6, 2), (-30, -3, 3))):
        outcome, snapshot, security = metric_row(str(identifier), score, excess, moment)
        security.id = identifier + 1
        snapshot.direction, snapshot.rank = "bearish", rank
        outcome.correct = True
        rows.append((outcome, snapshot, security))
    bearish = _version_metrics(rows, 3)
    assert bearish["rank_correlation"] == pytest.approx(1)
    assert bearish["rank_ic_mean"] == pytest.approx(1)
    assert bearish["by_direction"]["bearish"]["sample_size"] == 3
    outcome, snapshot, security = metric_row("bull", 90, 9, moment)
    security.id, snapshot.rank, outcome.correct = 99, 1, True
    mixed = _version_metrics([rows[0], (outcome, snapshot, security)], 1)
    assert mixed["sample_size"] == 2 and mixed["top_k_scope"] == "per_market_horizon_direction"
    assert mixed["average_excess_return_pct"] == 0
    assert mixed["average_directional_excess_return_pct"] == 9
    assert mixed["by_direction"]["bullish"]["sample_size"] == 1
    assert mixed["by_direction"]["bearish"]["sample_size"] == 1


def test_new_scoring_metrics_do_not_relabel_or_mix_old_snapshots(session: Session) -> None:
    moment = datetime(2026, 1, 5, 12, tzinfo=UTC)
    originals = []
    for index, score_version in enumerate((None, SCORING_VERSION, "mixed:old+new")):
        outcome, snapshot, security = metric_row(f"VERSION{index}", 50, index + 1, moment)
        snapshot.rank, snapshot.confidence, snapshot.conflict = 1, .8, 0
        if score_version is None:
            snapshot.components.pop("scoring_rule_version")
        else:
            snapshot.components["scoring_rule_version"] = score_version
        outcome.baseline_at, outcome.observed_at = moment, moment + timedelta(days=5)
        outcome.entry_price, outcome.exit_price = 100, 101 + index
        outcome.benchmark_entry = outcome.benchmark_exit = 100
        outcome.return_pct, outcome.benchmark_return_pct = index + 1, 0
        outcome.predicted_direction = outcome.actual_direction = "bullish"
        outcome.correct, outcome.evaluation_version = True, EVALUATION_VERSION
        session.add_all([security, snapshot, outcome])
        originals.append(snapshot)
    session.commit()
    report = build_metrics(session)
    assert report["sample_size"] == 1 and report["average_excess_return_pct"] == 2
    assert report["scoring_version"] == SCORING_VERSION
    assert report["by_scoring_version"][LEGACY_SCORING_VERSION]["sample_size"] == 1
    assert report["by_scoring_version"]["mixed:old+new"]["sample_size"] == 1
    assert "scoring_rule_version" not in originals[0].components


def test_metrics_headline_uses_signed_returns_and_distinct_local_entry_dates(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    from trade_news_analysis.risk_models import ActionDecisionSnapshot
    from trade_news_analysis.services.action_counterfactual import RECORDING_VERSION

    entry = datetime(2026, 1, 5, 12, tzinfo=UTC)
    for side, excess, horizon in (("bullish", 1, 1), ("bearish", 5, 5)):
        outcome, snapshot, security = metric_row(side, 50 if side == "bullish" else -50,
                                                  excess, entry)
        snapshot.direction, snapshot.rank, snapshot.horizon = side, 1, horizon
        outcome.baseline_at, outcome.observed_at = entry, entry + timedelta(days=horizon)
        outcome.entry_price, outcome.exit_price = 100, 100 + excess
        outcome.benchmark_entry = outcome.benchmark_exit = 100
        outcome.return_pct, outcome.benchmark_return_pct = excess, 0
        outcome.actual_direction, outcome.predicted_direction = "bullish", side
        outcome.correct, outcome.evaluation_version = side == "bullish", EVALUATION_VERSION
        session.add(outcome)
        session.flush()
        session.add(ActionDecisionSnapshot(
            security_id=security.id, market="US", direction=side, horizon=horizon,
            as_of=entry, action_code="review", policy_version="test", dedupe_key=side,
            inputs={"action_counterfactual": {"recording_version": RECORDING_VERSION,
                                              "status": "unavailable",
                                              "reasons": [{"code": "costs_unknown"}]}},
        ))
    session.commit()
    with TestClient(create_app(settings=settings, session_factory=session_factory)) as client:
        report = client.get("/api/v1/metrics").json()
        assert report["sample_size"] == 2 and report["direction_hits"] == 1
        assert report["distinct_entry_date_count"] == 1 and report["decision_periods"] == 2
        assert report["hit_rate"] == .5 and report["average_excess_return_pct"] == 3
        assert report["average_directional_excess_return_pct"] == -2
        html = BeautifulSoup(client.get("/metrics").text, "html.parser")
        for area in (html.select_one(".page-heading"), html.select_one(".metric-grid")):
            assert "方向命中率" in area.text and "50.0%" in area.text
            assert "方向折算平均超额" in area.text and "-2.00" in area.text
        assert "有效样本 2/30" in html.text and "市场与周期入场期 2/20" in html.text
        coverage = report["action_counterfactual"]
        assert coverage["complete_count"] == 0 and coverage["total_snapshot_count"] == 2
        assert coverage["gaps"][0]["code"] == "costs_unknown"
        assert "单边费用和滑点" in html.select_one("#counterfactual-coverage").text
        assert client.get("/api/v1/metrics?horizon=1").json()["action_counterfactual"][
            "total_snapshot_count"] == 1
        assert "尚未记录行动快照" in client.get("/metrics?market=A").text
