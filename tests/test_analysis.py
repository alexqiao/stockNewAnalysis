from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.models import (
    Article,
    Event,
    EventArticle,
    EventSecurityImpact,
    Security,
    Theme,
)
from trade_news_analysis.research_data_models import ResearchFinancialFact
from trade_news_analysis.schemas import CandidateCompany, ImpactPayload
from trade_news_analysis.services.analysis import EventAnalyzer, build_event_prompt, extract_json
from trade_news_analysis.services.llm_gateway import Quote

VALID_EVENT_PAYLOAD = {
    "canonical_title": "企业开始采用苹果付费服务",
    "event_type": "product_adoption",
    "observed_demand": "企业客户已经开始付费，属于可观察需求。",
    "demand_status": "observed",
    "themes": ["企业软件"],
    "candidates": [
        {
            "name": "Apple Inc.",
            "symbol": "AAPL",
            "market": "US",
            "supply_chain_role": "直接提供付费服务",
            "chain_level": 1,
            "themes": ["企业软件"],
        },
        {
            "name": "Imaginary Rocket",
            "symbol": "FAKE",
            "market": "US",
            "supply_chain_role": "无法验证的候选",
            "chain_level": 2,
            "themes": ["企业软件"],
        },
    ],
    "evidence": ["摘要称企业客户已经开始付费"],
    "missing_proof": ["下一季度付费客户收入"],
    "tracking_gate": {
        "is_new_information": True,
        "new_fact": "企业客户已经开始付费",
        "financial_path": "付费客户增加可能提升服务收入",
        "verification_signal": "下一季度付费客户收入是否增长",
        "reason": "存在可验证的经营变化",
    },
}

VALID_IMPACT_PAYLOAD = {
    "impacts": {
        "1": {"direction": "bullish", "confidence": 0.6, "reason": "短期需求信号"},
        "5": {"direction": "bullish", "confidence": 0.7, "reason": "订单可能传导"},
        "20": {"direction": "neutral", "confidence": 0.5, "reason": "需等待财务验证"},
    },
    "demand_certainty": 4,
    "transmission_clarity": 4,
    "business_purity": 3,
    "scale_elasticity": 2,
    "market_neglect": 2,
    "novelty_unpriced": 3,
    "verification_speed": 4,
    "risk_penalty": 5,
    "financial_channels": ["revenue", "gross_margin"],
    "thesis": "付费客户增加可能提升收入，但利润率仍待验证。",
    "catalysts": ["订单披露"],
    "risks": ["竞争加剧"],
    "falsifiers": ["下一季度收入未增长"],
    "evidence": ["摘要称客户已开始付费"],
}


def add_pending_event(session: Session, *, published_at: datetime | None = None) -> Event:
    article = Article(
        fingerprint="f" * 64,
        canonical_url="https://example.com/a",
        source="Wire",
        title="Apple launches paid service",
        summary="Customers started paying.",
        story_cluster_id="cluster",
        published_at=published_at or datetime.now(UTC),
    )
    event = Event(event_key="cluster", status="pending", title=article.title)
    session.add_all([article, event])
    session.flush()
    session.add(EventArticle(event_id=event.id, article_id=article.id))
    session.commit()
    return event


def completion(_system: str, prompt: str) -> str:
    payload = VALID_EVENT_PAYLOAD if "canonical_title" in prompt else VALID_IMPACT_PAYLOAD
    return json.dumps(payload, ensure_ascii=False)


def test_extract_json_accepts_fenced_output() -> None:
    fence = chr(96) * 3
    text = f"{fence}json\n{json.dumps(VALID_EVENT_PAYLOAD)}\n{fence}"
    assert json.loads(extract_json(text))["event_type"] == "product_adoption"


def test_event_prompt_treats_official_macro_release_as_observed(
    session: Session,
) -> None:
    event = add_pending_event(session)

    prompt = build_event_prompt(event)

    assert "官方已发布的就业" in prompt
    assert "必须使用 observed" in prompt


def test_analyzer_forwards_disabled_thinking_mode(settings: Settings, session: Session) -> None:
    configured = settings.model_copy(
        update={"llm_api_key": SecretStr("test-key"), "llm_thinking": "disabled"}
    )
    response = SimpleNamespace(
        id="gen-test", choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=SimpleNamespace(model_dump=lambda: {"cost": "0.001"},
                              prompt_tokens=5, completion_tokens=2),
    )
    quote = Quote("wafer/us", Decimal("0.000000044"), Decimal("0.0000002"),
                  1048576, 131072, 79587, True)
    with (
        patch("trade_news_analysis.services.llm_gateway.OpenAI") as client_class,
        patch("trade_news_analysis.services.llm_gateway._load_quote", return_value=quote),
    ):
        client = client_class.return_value.__enter__.return_value
        client.chat.completions.create.return_value = response
        assert EventAnalyzer(configured)._complete("system", "prompt") == "{}"
    request = client.chat.completions.create.call_args.kwargs
    assert request["extra_body"]["reasoning"] == {"enabled": False}
    assert request["extra_body"]["provider"]["only"] == ["wafer/us"]
    assert request["max_tokens"] == 4096


def test_two_stage_analysis_resolves_only_known_security(
    session: Session, settings: Settings
) -> None:
    event = add_pending_event(session)
    result = EventAnalyzer(settings, completion=completion).analyze_event(session, event)
    assert result.status == "complete"
    assert result.observed_demand.startswith("企业客户")
    assert result.demand_status == "observed"
    assert result.evidence_grade == "weak"
    assert result.missing_proof == ["下一季度付费客户收入"]
    assert session.scalar(select(func.count()).select_from(Theme)) == 1
    assert session.scalar(select(func.count()).select_from(EventSecurityImpact)) == 1
    impact = session.scalar(select(EventSecurityImpact))
    assert impact is not None
    assert impact.security.symbol == "AAPL"
    assert impact.opportunity_score > 0
    scoring = impact.research_inputs["scoring"]
    assert scoring["scoring_rule_version"] == "evidence-core-max-v3"
    assert scoring["execution_score"] == impact.opportunity_score
    assert scoring["research_score"] > scoring["execution_score"]
    assert scoring["dimensions"]["evidence_quality"] == impact.evidence_quality
    assert [link.theme.name for link in impact.theme_links] == ["企业软件"]
    assert result.unresolved_candidates[0]["symbol"] == "FAKE"


@pytest.mark.parametrize(("symbol", "name"), [
    ("0700.HK", "unknown"), ("00700.HK", "unknown"), ("BAD", "腾讯控股"),
    ("BAD", "tencent"), ("BAD", "腾讯"),
])
def test_hk_identity_and_exact_name_fallback(session: Session, symbol: str, name: str) -> None:
    security = Security(market="HK", exchange="HKEX", symbol="00700.HK", name="腾讯控股",
                        aliases=["Tencent", "腾讯"])
    session.add(security)
    session.flush()
    candidate = CandidateCompany(name=name, symbol=symbol, market="HK",
                                 supply_chain_role="发行人", themes=["软件"])
    assert EventAnalyzer._candidate_security(session, candidate) == security


def test_a_market_qualified_ticker_and_chinese_alias(session: Session) -> None:
    sh = Security(market="A", exchange="SH", symbol="000001.SH", name="示例甲")
    sz = Security(market="A", exchange="SZ", symbol="000001.SZ", name="示例乙", aliases=["乙简称"])
    session.add_all([sh, sz])
    session.flush()
    candidate = CandidateCompany(name="乙简称", symbol="000001.SS", market="A",
                                 supply_chain_role="发行人", themes=["金融"])
    assert EventAnalyzer._candidate_security(session, candidate) == sh
    candidate.symbol = "000002.SH"
    assert EventAnalyzer._candidate_security(session, candidate) == sz


def test_ambiguous_name_is_kept_with_all_security_choices(
    session: Session, settings: Settings,
) -> None:
    session.add(Security(market="US", exchange="NYSE", symbol="OTHER", name="Other",
                         aliases=["Apple Inc."]))
    event = add_pending_event(session)
    first = VALID_EVENT_PAYLOAD["candidates"][0]
    payload = {**VALID_EVENT_PAYLOAD, "candidates": [{**first, "symbol": "WRONG"}]}
    EventAnalyzer(settings, completion=lambda *_: json.dumps(payload)).analyze_event(session, event)
    conflict, = event.unresolved_candidates
    assert conflict["research_status"] == "identity_conflict"
    assert {row["symbol"] for row in conflict["matching_securities"]} == {"AAPL", "OTHER"}
    assert not event.impacts


def test_analysis_receives_available_financial_facts_and_explicit_market_gaps(
    session: Session, settings: Settings,
) -> None:
    security = session.scalar(select(Security).where(Security.symbol == "AAPL"))
    assert security
    now = datetime.now(UTC)
    for fingerprint, value, available_at in (
        ("known-fact", 1234567, now - timedelta(days=1)),
        ("future-fact", 9876543, now + timedelta(days=2)),
    ):
        session.add(ResearchFinancialFact(
            fingerprint=fingerprint, security_id=security.id, source="sec_companyfacts",
            source_url="https://www.sec.gov/Archives/edgar/data/320193/filing.htm",
            concept="us-gaap:Revenues", value=value, unit="USD",
            period_start=date(2025, 1, 1), period_end=date(2025, 3, 31),
            available_at=available_at, observed_at=available_at,
        ))
    session.commit()
    event = add_pending_event(session)
    prompts = []

    def capture(system: str, prompt: str) -> str:
        prompts.append(prompt)
        return completion(system, prompt)

    EventAnalyzer(settings, completion=capture).analyze_event(session, event)
    prompt = prompts[-1]
    assert "1234567" in prompt and "9876543" not in prompt
    assert "sec_companyfacts" in prompt and "2025-03-31" in prompt
    assert '"status": "missing"' in prompt
    assert "X 核验记录只用于" in prompt
    assert "年度/TTM 数据只支持经营背景" in prompt
    assert '"exposure_bases": [{"concept": "us-gaap:Revenues"' in prompt


def test_financial_anchors_round_trip_with_legacy_and_horizon_overrides(
    session: Session, settings: Settings,
) -> None:
    old = ImpactPayload.model_validate_json(json.dumps(VALID_IMPACT_PAYLOAD))
    assert old.exposure_basis is None and old.impacts["5"].missing_key_variable is None
    anchors = {"affected_line_item": "利润表服务收入", "exposure_basis": "财报 #11 上年服务收入",
               "applicable_period": "2026Q3", "falsification_trigger": "续费率低于上季",
               "missing_key_variable": "已签约客户的续费金额"}
    data = {**VALID_IMPACT_PAYLOAD, **anchors, "impacts": {
        **old.model_dump()["impacts"],
        "20": {**old.impacts["20"].model_dump(), "applicable_period": "2026Q4"},
    }}
    responses = iter([VALID_EVENT_PAYLOAD, data])
    event = add_pending_event(session)
    EventAnalyzer(settings, completion=lambda *_: json.dumps(next(responses))).analyze_event(
        session, event,
    )
    session.expire_all()
    impact = session.scalars(select(EventSecurityImpact)).one()
    assert {key: impact.impacts["5"][key] for key in anchors} == anchors
    assert impact.impacts["20"]["applicable_period"] == "2026Q4"


def test_analyzer_repairs_invalid_event_json_once(
    session: Session, settings: Settings
) -> None:
    event = add_pending_event(session)
    responses = iter(
        [
            "not-json",
            json.dumps(VALID_EVENT_PAYLOAD, ensure_ascii=False),
            json.dumps(VALID_IMPACT_PAYLOAD, ensure_ascii=False),
        ]
    )
    result = EventAnalyzer(
        settings, completion=lambda _system, _prompt: next(responses)
    ).analyze_event(session, event)
    assert result.status == "complete"


def test_analyzer_without_key_is_unavailable(session: Session, settings: Settings) -> None:
    event = add_pending_event(session)
    result = EventAnalyzer(settings).analyze_event(session, event)
    assert result.status == "unavailable"
    assert result.error == "LLM未配置"


@pytest.mark.parametrize("configured", [False, True])
def test_pending_analysis_records_failed_event_ids_and_clears_between_batches(
    session: Session, settings: Settings, configured: bool,
) -> None:
    event = add_pending_event(session)
    event.updated_at = datetime.now(UTC) - timedelta(days=1)
    session.commit()

    def failing_completion(_system: str, _prompt: str) -> str:
        raise TimeoutError("isolated discovery failure")

    analyzer = EventAnalyzer(settings, completion=failing_completion if configured else None)
    assert analyzer.analyze_pending(session) == 1
    assert event.status == ("error" if configured else "unavailable")
    assert analyzer.last_processed_event_ids == [event.id]
    assert analyzer.analyze_pending(session) == 0
    assert analyzer.last_processed_event_ids == []


def test_stale_analysis_is_reprocessed_when_model_is_configured(
    session: Session, settings: Settings,
) -> None:
    event = add_pending_event(session)
    event.status = "stale"
    event.analysis_stale = True
    event.analysis_stale_reason = "X 主张依据已变化，请重新分析"
    session.commit()

    analyzer = EventAnalyzer(settings, completion=completion)
    assert analyzer.analyze_pending(session) == 1
    assert event.status == "complete"
    assert event.analysis_stale is False
    assert event.analysis_stale_reason is None


def test_pending_analysis_prioritizes_recent_stale_events(
    session: Session, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured = settings.model_copy(update={"llm_api_key": SecretStr("test-key")})
    events = []
    for index in range(3):
        event = Event(
            event_key=f"fresh-{index}", title=f"Fresh {index}", status="pending",
        )
        session.add(event)
        session.flush()
        events.append(event)
    stale = Event(
        event_key="old-stale", title="Old stale", status="complete", analysis_stale=True,
    )
    session.add(stale)
    session.flush()
    article = Article(fingerprint="queue-recent", canonical_url="https://example.com/queue",
                      source="Wire", title="Recent", story_cluster_id="queue-recent",
                      published_at=datetime.now(UTC))
    session.add(article)
    session.flush()
    session.add_all(EventArticle(event_id=event.id, article_id=article.id)
                    for event in [*events, stale])
    session.commit()

    analyzer = EventAnalyzer(configured)
    monkeypatch.setattr(analyzer, "analyze_event", lambda _session, event, **kwargs: event)
    assert analyzer.analyze_pending(session, limit=3) == 3
    assert analyzer.last_processed_event_ids == [stale.id, events[0].id, events[1].id]


def test_narrative_only_event_stays_out_of_ranked_impacts(
    session: Session, settings: Settings
) -> None:
    event = add_pending_event(session)
    narrative_payload = {
        **VALID_EVENT_PAYLOAD,
        "observed_demand": "仅有叙事，尚无订单或收入证据。",
        "demand_status": "narrative_only",
    }
    analyzer = EventAnalyzer(
        settings,
        completion=lambda _system, _prompt: json.dumps(
            narrative_payload, ensure_ascii=False
        ),
    )

    result = analyzer.analyze_event(session, event)

    assert result.status == "complete"
    assert result.demand_status == "narrative_only"
    assert session.scalar(select(func.count()).select_from(EventSecurityImpact)) == 0
    assert all(
        item["research_status"] == "narrative_only"
        for item in result.unresolved_candidates
    )
