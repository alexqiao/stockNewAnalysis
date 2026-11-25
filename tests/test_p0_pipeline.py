from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from threading import Event as Gate
from unittest.mock import patch

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Event, EventSecurityImpact, Security
from trade_news_analysis.risk_models import ActionDecisionSnapshot
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.coordinator import PipelineBusyError, PipelineCoordinator
from trade_news_analysis.services.fact_verification import confirm_event_timing
from trade_news_analysis.services.market_research import calendar_for_market
from trade_news_analysis.services.research_cycle import capture_research_state
from trade_news_analysis.services.scoring import rebuild_signal_snapshots
from trade_news_analysis.workflow_models import XClaim

from .test_analysis import add_pending_event, completion
from .test_research_workflow import saved_post


def test_a_share_calendar_boundary_does_not_block_us_action_capture(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    china = Security(market="A", exchange="SSE", symbol="600000.SH", name="日历边界测试证券",
                     timezone="Asia/Shanghai", currency="CNY")
    session.add(china)
    session.flush()
    apple = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert apple is not None
    apple_id = apple.id
    calendar = calendar_for_market("A")
    anchor = calendar.sessions[-10].to_pydatetime().replace(tzinfo=UTC)
    post = saved_post(session, published_at=anchor - timedelta(hours=1), screening={
        "classification": "fact", "factual_claims": ["公司未来一年产能扩张仍待公告核实"],
        "entities": [f"A:{china.symbol}"], "horizon": "long_term",
        "verification_needs": ["核对公司产能公告"],
    })
    post_id = post.id
    session.commit()

    with patch("trade_news_analysis.services.research_workflow._now", return_value=anchor):
        result = capture_research_state(session, settings, [apple_id])
    session.commit()

    assert result["snapshots"] == 3
    assert result["deadline_unavailable"] >= 1
    diagnostic = next(row for row in result["deadline_diagnostics"] if row["kind"] == "claim")
    assert diagnostic["post_id"] == post_id
    assert diagnostic["code"] == "calendar_unavailable"
    assert "60" in diagnostic["reason"]
    with session_factory() as reader:
        claim = reader.scalar(select(XClaim).where(XClaim.post_id == post_id))
        assert claim is not None and claim.review_due_at is None
        assert claim.review_deadline_status == "calendar_unavailable"
        assert claim.status == "pending"
        snapshots = list(reader.scalars(select(ActionDecisionSnapshot).where(
            ActionDecisionSnapshot.security_id == apple_id,
        )))
        assert {snapshot.horizon for snapshot in snapshots} == {1, 5, 20}
        assert all(snapshot.inputs["judgment"]["strategy"]["research"] for snapshot in snapshots)


def test_manual_timing_reanalysis_persists_new_action_snapshot_and_preserves_old(
    session: Session, session_factory: SessionFactory, settings: Settings,
) -> None:
    configured = settings.model_copy(update={"research_refresh_enabled": True})
    analyzer = EventAnalyzer(configured, completion=completion)
    event = add_pending_event(session)
    analyzer.analyze_event(session, event)
    impact = session.scalar(select(EventSecurityImpact).where(
        EventSecurityImpact.event_id == event.id, EventSecurityImpact.is_current.is_(True),
    ))
    assert impact is not None
    event_id, security_id, original_impact_id = event.id, impact.security_id, impact.id
    rebuild_signal_snapshots(session)
    capture_research_state(session, configured, [security_id])
    session.commit()
    old = session.scalar(select(ActionDecisionSnapshot).where(
        ActionDecisionSnapshot.security_id == security_id, ActionDecisionSnapshot.horizon == 5,
    ).order_by(ActionDecisionSnapshot.id.desc()))
    assert old is not None
    old_id, old_inputs = old.id, old.inputs
    last_old_snapshot_id = session.scalar(select(ActionDecisionSnapshot.id).where(
        ActionDecisionSnapshot.security_id == security_id,
    ).order_by(ActionDecisionSnapshot.id.desc()).limit(1))
    assert last_old_snapshot_id is not None
    assert old.inputs["judgment"]["strategy"]["research"]["status"] == "verification_pending"

    now = datetime.now(UTC)
    confirmed = confirm_event_timing(
        session, event_id, first_disclosed_at=now - timedelta(hours=1),
        source_url=event.article_links[0].article.canonical_url,
        source_quote=event.article_links[0].article.summary,
        financial_period="不适用：服务采用事件", note="测试夹具已核对原文及首次披露时间",
        expected_evidence_version=event.evidence_version, now=now,
    )
    session.commit()
    assert confirmed["invalidated_event_ids"] == [event_id]
    assert event.analysis_stale
    confirmed_fact = event.observed_demand
    confirmed_summary, confirmed_title = event.summary, event.title
    confirmed_discovery = event.raw_response
    assert confirmed_discovery is not None
    original_candidate = json.loads(confirmed_discovery)["candidates"][0]
    model_prompts: list[str] = []

    def revised_completion(system: str, prompt: str) -> str:
        model_prompts.append(prompt)
        payload = json.loads(completion(system, prompt))
        if "canonical_title" in prompt:
            payload.update(canonical_title="另一事实：客户取消订单", observed_demand="客户取消订单",
                           evidence=["另一份公告称合同已撤销"], candidates=[])
        return json.dumps(payload, ensure_ascii=False)

    coordinator = PipelineCoordinator(
        session_factory, configured,
        analyzer=EventAnalyzer(configured, completion=revised_completion),
    )
    try:
        coordinator._execute_analysis(event_id)
    finally:
        coordinator.shutdown()
    assert model_prompts
    assert all(prompt.startswith("分析事件对下列已验证证券的独立影响。")
               for prompt in model_prompts)
    assert all(f"事件：{confirmed_title}" in prompt for prompt in model_prompts)
    assert all(f"事件摘要：{confirmed_summary}" in prompt for prompt in model_prompts)
    assert all(f"已发生需求：{confirmed_fact}" in prompt for prompt in model_prompts)
    assert all(f" / {original_candidate['symbol']}" in prompt for prompt in model_prompts)
    assert all(f"候选供应链角色：{original_candidate['supply_chain_role']}" in prompt
               for prompt in model_prompts)

    with session_factory() as reader:
        refreshed = reader.get(Event, event_id)
        assert refreshed is not None and refreshed.status == "complete"
        assert refreshed.fact_time_verified and not refreshed.analysis_stale
        assert refreshed.observed_demand == confirmed_fact
        assert refreshed.title == confirmed_title and refreshed.summary == confirmed_summary
        assert refreshed.raw_response == confirmed_discovery
        current = reader.scalar(select(EventSecurityImpact).where(
            EventSecurityImpact.event_id == event_id, EventSecurityImpact.is_current.is_(True),
        ))
        assert current is not None and current.id != original_impact_id
        assert current.evidence_version == refreshed.evidence_version
        previous = reader.get(ActionDecisionSnapshot, old_id)
        assert previous is not None and previous.inputs == old_inputs
        snapshots = list(reader.scalars(select(ActionDecisionSnapshot).where(
            ActionDecisionSnapshot.security_id == security_id,
            ActionDecisionSnapshot.id > last_old_snapshot_id,
        )))
        assert {snapshot.horizon for snapshot in snapshots} == {1, 5}
        five = next(snapshot for snapshot in snapshots if snapshot.horizon == 5)
        strategy = five.inputs["judgment"]["strategy"]
        assert strategy["verification"]["status"] == "verified"
        assert strategy["research"]["status"] == "proof_pending"
        assert strategy["proof_verification"]["status"] == "pending"
        assert strategy["proof_verification"]["critical_pending_count"] == 1
        assert strategy["proof_verification"]["conditions"][0]["text"] == "下一季度付费客户收入"
        assert strategy["candidate"]["code"] == "positive"
        assert five.inputs["signal"]["evidence_event_ids"] == [event_id]
        assert not strategy["execution"]["ready"]
        recaptured = capture_research_state(reader, configured, [security_id])
        reader.commit()
        assert recaptured["invalidated_event_ids"] == []
        assert refreshed.fact_time_verified and not refreshed.analysis_stale
        assert refreshed.observed_demand == confirmed_fact


def test_verified_batch_processes_every_id_without_scheduler_and_blocks_concurrent_work(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    configured = settings.model_copy(update={"scheduler_enabled": False})
    coordinator = PipelineCoordinator(session_factory, configured)
    started, release = Gate(), Gate()
    processed: list[int] = []
    requested = [1, 2, 3, 4, 5, 6, 7, 8, 1]

    def execute(event_id: int) -> None:
        if event_id == 1:
            started.set()
            assert release.wait(5)
        processed.append(event_id)

    try:
        with patch.object(coordinator, "_execute_analysis", side_effect=execute), patch.object(
            coordinator.analyzer, "analyze_pending",
            side_effect=AssertionError("verified batches must not use the limited retry queue"),
        ):
            future = coordinator.submit_verified_analyses(requested)
            requested.clear()
            assert started.wait(5)
            assert coordinator.busy
            with pytest.raises(PipelineBusyError):
                coordinator.submit_verified_analyses([9])
            with pytest.raises(PipelineBusyError):
                coordinator.submit_analysis(9)
            release.set()
            assert future.result(5) is None
            assert processed == list(range(1, 9))
            assert not coordinator.busy
    finally:
        release.set()
        coordinator.shutdown()


def test_verified_batch_finishes_remaining_events_before_reporting_failure(
    session_factory: SessionFactory, settings: Settings,
) -> None:
    coordinator = PipelineCoordinator(session_factory, settings)
    processed: list[int] = []

    def execute(event_id: int) -> None:
        processed.append(event_id)
        if event_id == 2:
            raise RuntimeError("synthetic failure")

    try:
        with patch.object(coordinator, "_execute_analysis", side_effect=execute):
            future = coordinator.submit_verified_analyses(list(range(1, 9)))
            with pytest.raises(RuntimeError, match="1 个已核验事件未完成重评"):
                future.result(5)
            assert processed == list(range(1, 9))
            assert not coordinator.busy
            assert coordinator.submit_verified_analyses([9]).result(5) is None
            assert processed[-1] == 9
    finally:
        coordinator.shutdown()
