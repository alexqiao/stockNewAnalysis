from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import MetaData, UniqueConstraint, create_engine, event, select
from sqlalchemy.orm import Session

from trade_news_analysis.models import Base, Security, SecuritySignalSnapshot
from trade_news_analysis.services.opportunities import latest_snapshot_map
from trade_news_analysis.services.scoring import LEGACY_SCORING_VERSION, SCORING_VERSION


def test_latest_snapshot_query_loads_only_latest_per_security(session: Session) -> None:
    securities = list(
        session.scalars(
            select(Security).where(Security.symbol.in_(["AAPL", "MSFT"])).order_by(Security.id)
        )
    )
    now = datetime(2026, 9, 15, 12, tzinfo=UTC)
    expected: dict[int, int] = {}
    for security in securities:
        newest = SecuritySignalSnapshot(security_id=security.id, horizon=5, as_of=now)
        session.add(newest)
        session.flush()
        expected[security.id] = newest.id
        session.add_all(
            [
                SecuritySignalSnapshot(
                    security_id=security.id,
                    horizon=5,
                    as_of=now - timedelta(days=days),
                )
                for days in range(1, 21)
            ]
        )
        session.add(
            SecuritySignalSnapshot(
                security_id=security.id, horizon=1, as_of=now + timedelta(days=1)
            )
        )
    session.commit()
    session.expunge_all()
    loaded_ids: list[int] = []

    def track_loaded_snapshot(_session: Session, instance: object) -> None:
        if isinstance(instance, SecuritySignalSnapshot):
            loaded_ids.append(instance.id)

    event.listen(session, "loaded_as_persistent", track_loaded_snapshot)
    try:
        snapshots = latest_snapshot_map(session, 5)
    finally:
        event.remove(session, "loaded_as_persistent", track_loaded_snapshot)
    assert {security_id: snapshot.id for security_id, snapshot in snapshots.items()} == expected
    assert sorted(loaded_ids) == sorted(expected.values())
    assert latest_snapshot_map(session, 20) == {}
    assert latest_snapshot_map(session, 5, set()) == {}
    selected_id = next(iter(expected))
    filtered = latest_snapshot_map(session, 5, {selected_id})
    assert {security_id: snapshot.id for security_id, snapshot in filtered.items()} == {
        selected_id: expected[selected_id]
    }


def test_latest_snapshot_uses_id_only_to_break_timestamp_ties() -> None:
    metadata = MetaData()
    Base.metadata.tables[Security.__tablename__].to_metadata(metadata)
    snapshot_table = Base.metadata.tables[SecuritySignalSnapshot.__tablename__].to_metadata(
        metadata
    )
    # Imported legacy data can contain ties, unlike the current unique constraint.
    for constraint in list(snapshot_table.constraints):
        if isinstance(constraint, UniqueConstraint):
            snapshot_table.constraints.remove(constraint)
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    now = datetime(2026, 9, 15, 12, tzinfo=UTC)
    try:
        with Session(engine) as session:
            session.add_all(
                [
                    SecuritySignalSnapshot(id=1, security_id=1, horizon=5, as_of=now),
                    SecuritySignalSnapshot(id=2, security_id=1, horizon=5, as_of=now),
                    SecuritySignalSnapshot(
                        id=3, security_id=1, horizon=5, as_of=now - timedelta(days=1)
                    ),
                ]
            )
            session.commit()
            assert latest_snapshot_map(session, 5)[1].id == 2
    finally:
        engine.dispose()


def test_scoped_signal_preserves_original_scoring_formula_and_version() -> None:
    from trade_news_analysis.services.opportunities import _scope_signal_to_events

    events = [{"event_id": 1, "direction": "bullish", "confidence": 0.8,
               "opportunity_score": 80, "decay": 1, "contribution": 64},
              {"event_id": 2, "direction": "bullish", "confidence": 0.2,
               "opportunity_score": 20, "decay": 1, "contribution": 4}]
    legacy = {"evidence_event_ids": [1, 2], "components": {
        "decision_score": 34, "events": events,
    }}
    current = {**legacy, "components": {**legacy["components"],
                                       "scoring_rule_version": SCORING_VERSION}}
    old_scoped = _scope_signal_to_events(legacy, {1, 2})
    new_scoped = _scope_signal_to_events(current, {1, 2})
    assert old_scoped["score"] == 34
    assert old_scoped["components"]["scoring_rule_version"] == LEGACY_SCORING_VERSION
    assert new_scoped["score"] == 64
    assert new_scoped["components"]["scoring_rule_version"] == SCORING_VERSION
    assert legacy["components"] == {"decision_score": 34, "events": events}


def test_current_opportunity_list_excludes_legacy_and_blocked_scores(session: Session) -> None:
    from trade_news_analysis.services.opportunities import list_security_opportunities

    session.add(Security(market="US", symbol="AMZN", name="Amazon", exchange="NASDAQ"))
    session.flush()
    securities = list(session.scalars(select(Security).where(
        Security.symbol.in_(["AAPL", "MSFT", "AMZN"])
    )))
    assert len(securities) == 3
    for security, components in zip(securities, [
        {"decision_score": 90},
        {"scoring_rule_version": SCORING_VERSION, "scoring_status": "blocked"},
        {"scoring_rule_version": SCORING_VERSION, "scoring_status": "ready"},
    ], strict=True):
        session.add(SecuritySignalSnapshot(
            security_id=security.id, horizon=5, direction="bullish", score=64,
            confidence=0.8, as_of=datetime(2026, 9, 15, tzinfo=UTC), components=components,
        ))
    session.commit()
    rows = list_security_opportunities(session, "US", None, 5, 10)
    assert [row["security"]["id"] for row in rows] == [securities[-1].id]


def test_weak_event_splits_cannot_replace_dominant_primary_theme() -> None:
    from trade_news_analysis.services.opportunities import _dominant_impact_theme

    events = [{"event_id": 1, "opportunity_score": 80, "confidence": 0.8, "decay": 1},
              *[{"event_id": index, "opportunity_score": 20, "confidence": 0.2, "decay": 1}
                for index in range(2, 6)]]
    signal = {"components": {"scoring_rule_version": SCORING_VERSION, "events": events}}
    themes = {(1, 1): ["先进封装"], **{(1, i): ["新能源电池"] for i in range(2, 6)}}
    assert _dominant_impact_theme(1, {1, 2, 3, 4, 5}, themes, signal) == ("先进封装", {1})


def test_theme_aggregation_keeps_historical_scoring_versions_separate() -> None:
    from trade_news_analysis.services.opportunities import aggregate_trend_opportunities

    rows = [{"security": {"id": index, "market": "US", "symbol": f"S{index}",
                           "industry": "芯片"},
             "signal": {"score": score, "confidence": 0.8, "conflict": 0,
                        "evidence_event_ids": [index],
                        "components": {"decision_score": score, "scoring_rule_version": version}}}
            for index, score, version in [
                (1, 64, SCORING_VERSION), (2, 90, LEGACY_SCORING_VERSION)]]
    result = aggregate_trend_opportunities(rows, {}, limit=None)
    assert {item["scoring_rule_version"]: item["score"] for item in result} == {
        SCORING_VERSION: 64, LEGACY_SCORING_VERSION: 90,
    }


def test_related_evidence_strength_label_does_not_claim_current_execution() -> None:
    from pathlib import Path

    from jinja2 import Environment, FileSystemLoader, select_autoescape

    templates = Path(__file__).parents[1] / "src/trade_news_analysis/templates"
    environment = Environment(loader=FileSystemLoader(templates), autoescape=select_autoescape())
    html = environment.get_template("opportunity.html").render(
        url_for=lambda *args, **kwargs: "/static/style.css",
        opportunity={"name": "产业主题", "back_url": "/", "type": "主题", "horizon": 5,
                     "event_total": 0, "evidence_count": 0, "markets": ["US"],
                     "direction": "neutral", "score": 0, "confidence": 0, "conflict": 0,
                     "analysis": {"theses": [], "catalysts": [], "risks": [], "falsifiers": []},
                     "stocks": [], "events": []},
    )
    assert "关联证据强度（未计时效）" in html
    assert "当前执行判断请查看证券页的证据执行分" in html
