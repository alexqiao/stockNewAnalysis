"""Stock-first JSON API and server-rendered research pages."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, Response
from sqlalchemy import Engine, and_, case, delete, func, or_, select, update
from sqlalchemy.orm import Session, contains_eager, selectinload
from sqlalchemy.sql.elements import ColumnElement

from .config import OPPORTUNITY_ASSET_SYMBOLS, Settings
from .daily_bar_models import DailyBar
from .daily_bars_api import queue_daily_bar_refresh
from .models import (
    Article,
    Event,
    EventArticle,
    EventSecurityImpact,
    EventTheme,
    IngestionRun,
    PEAnalysisProfile,
    Security,
    SecuritySignalSnapshot,
    SourceHealth,
    Theme,
    Watchlist,
    WatchlistRevision,
    XAccount,
    XPost,
)
from .schemas import (
    FinancialAnchors,
    PEAnalysisUpdate,
    RunResponse,
    WatchlistInput,
    WatchlistReplace,
    XAccountInput,
    XAccountUpdate,
    XPostDecision,
)
from .services import opportunities as opportunity_service
from .services.analysis import AnalysisFunnel
from .services.analysis_window import (
    NewsWindow,
    batch_news_window,
    latest_recent_news_time,
    recent_news_predicate,
)
from .services.calendar_context import add_calendar_tasks
from .services.company_research import read_company_research_batch
from .services.coordinator import PipelineBusyError, PipelineCoordinator
from .services.decision_policy import build_decision_layers, extend_action_plan
from .services.event_reaction import event_price_reaction
from .services.event_selection import select_event_checks
from .services.evidence import assess_event
from .services.holdings import HOLDINGS_LOCK, effective_facts, read_holdings
from .services.judgment import build_watchlist_judgment
from .services.llm_budget import LLMBudget, LLMBudgetError, dollars_to_micros
from .services.market_research import get_market_research
from .services.metrics import build_metrics
from .services.pe_analysis import (
    analysis_response,
    apply_snapshot,
    apply_update,
    get_or_create_profile,
    record_refresh_error,
)
from .services.providers import lookup_security_record, market_symbol_key
from .services.research_inputs import load_research_inputs
from .services.research_quality import company_data_quality
from .services.research_workflow import read_action_plan
from .services.risk import build_risk_plan, get_risk_inputs
from .services.scoring import DIRECTION_SIGN, event_is_available
from .services.settings_revisions import SettingsConflict, claim_settings, watchlist_revision
from .services.social_context import batch_social_context, collection_status
from .services.source_health import describe_source
from .workflow_models import XClaim

api_router = APIRouter(prefix="/api/v1")
web_router = APIRouter()
VALID_HORIZONS = {1, 5, 20}
VALID_MARKETS = {"A", "HK", "US"}
OPPORTUNITY_KINDS = {"industry", "macro", "theme"}


def _session(request: Request) -> Session:
    return request.app.state.session_factory()


def _coordinator(request: Request) -> PipelineCoordinator:
    return request.app.state.coordinator


def _require_watchlisted_security(session: Session, security_id: int) -> Security:
    security = session.get(Security, security_id)
    if security is None:
        raise HTTPException(status_code=404, detail="证券不存在")
    if session.scalar(select(Watchlist.id).where(Watchlist.security_id == security_id)) is None:
        raise HTTPException(status_code=409, detail="请先将证券加入自选股")
    return security


def _security_brief(security: Security) -> dict[str, Any]:
    provider_data = security.provider_data or {}
    data_quality, data_gaps = company_data_quality(security)
    return {
        "id": security.id,
        "market": security.market,
        "exchange": security.exchange,
        "symbol": security.symbol,
        "name": security.name,
        "industry": security.industry,
        "market_cap": security.market_cap,
        "currency": security.currency,
        "opportunity_group": provider_data.get("opportunity_group"),
        "opportunity_scope": provider_data.get("opportunity_scope"),
        "data_quality": data_quality,
        "data_gaps": data_gaps,
    }


def _normalized_symbol(value: str) -> str:
    symbol = value.strip().upper().split(".", maxsplit=1)[0]
    if symbol.isdigit():
        return symbol.lstrip("0") or "0"
    return symbol


def _security_matches_exactly(security: Security, value: str) -> bool:
    expected = value.strip().casefold()
    if security.symbol.casefold() == expected or security.name.casefold() == expected:
        return True
    if security.market == "HK" and (
        market_symbol_key(security.symbol, "HK") == market_symbol_key(value, "HK")
    ):
        return True
    if "." not in value and _normalized_symbol(security.symbol) == _normalized_symbol(value):
        return True
    return any(alias.strip().casefold() == expected for alias in (security.aliases or []))


def _resolve_watchlist_security(session: Session, item: WatchlistInput) -> Security:
    if item.security_id is not None:
        security = session.get(Security, item.security_id)
        if security is None or not security.active:
            raise HTTPException(
                status_code=422,
                detail=f"不存在或已停用的 security_id：{item.security_id}",
            )
        return security

    assert item.query is not None
    query = select(Security).where(Security.active.is_(True))
    if item.market:
        query = query.where(Security.market == item.market)
    matches = [
        security
        for security in session.scalars(query)
        if _security_matches_exactly(security, item.query)
    ]
    if not matches and item.market:
        try:
            record = lookup_security_record(item.market, item.query)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"无法核验证券：{item.query}（{item.market}），请稍后重试",
            ) from exc
        if record is not None:
            security = Security(
                market=record.market,
                exchange=record.exchange,
                symbol=record.symbol,
                name=record.name,
                aliases=record.aliases,
                industry=record.industry,
                business_summary=record.business_summary,
                market_cap=record.market_cap,
                currency=record.currency,
                timezone=record.timezone,
                calendar=record.calendar,
                provider_data=record.provider_data or {},
            )
            session.add(security)
            session.flush()
            return security
    if not matches:
        market_hint = f"（{item.market}）" if item.market else ""
        raise HTTPException(
            status_code=422,
            detail=f"未找到证券：{item.query}{market_hint}，请输入精确代码或公司名称",
        )
    if len(matches) > 1:
        choices = "、".join(
            f"{security.market} {security.symbol} {security.name}" for security in matches[:5]
        )
        raise HTTPException(
            status_code=422,
            detail=f"证券输入存在歧义：{item.query}；请指定市场或完整代码。匹配项：{choices}",
        )
    return matches[0]


def _impact_dict(impact: EventSecurityImpact) -> dict[str, Any]:
    from .services.scoring import impact_scoring

    return {
        **impact_scoring(impact),
        "id": impact.id,
        "event_id": impact.event_id,
        "security": _security_brief(impact.security),
        "status": impact.status,
        "chain_level": impact.chain_level,
        "impacts": impact.impacts,
        "opportunity_score": impact.opportunity_score,
        "dimensions": {
            "demand_certainty": impact.demand_certainty,
            "transmission_clarity": impact.transmission_clarity,
            "business_purity": impact.business_purity,
            "scale_elasticity": impact.scale_elasticity,
            "market_neglect": impact.market_neglect,
            "novelty_unpriced": impact.novelty_unpriced,
            "evidence_quality": impact.evidence_quality,
            "verification_speed": impact.verification_speed,
            "risk_penalty": impact.risk_penalty,
        },
        "financial_channels": impact.financial_channels,
        "thesis": impact.thesis,
        "catalysts": impact.catalysts,
        "risks": impact.risks,
        "falsifiers": impact.falsifiers,
        "evidence": impact.evidence,
        "error": impact.error,
        "evidence_version": impact.evidence_version,
        "evidence_rule_version": impact.evidence_rule_version,
        "is_current": impact.is_current,
    }


def _event_query() -> Any:
    return select(Event).options(
        selectinload(Event.article_links).selectinload(EventArticle.article),
        selectinload(Event.theme_links).selectinload(EventTheme.theme),
        selectinload(Event.impacts).selectinload(EventSecurityImpact.security),
    )


def _display_analysis_reason(reason: str | None) -> str:
    """Keep historical stale reasons factual instead of showing old UI actions."""
    if not reason:
        return "事件依据已变化"
    for suffix in (
        "，请重新分析", "，请点击‘重新分析’", "，请点击“重新分析”",
        "，请重新核对证据", "，请重新核验", "，请重新核对",
        "，请重新核对来源",
    ):
        if reason.endswith(suffix):
            return reason.removesuffix(suffix)
    if reason in {"待人工重评", "等待重新分析"}:
        return "事件依据已变化"
    return reason


def _analysis_refresh_status(
    event: Event, settings: Settings, *, window: NewsWindow,
    activity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {**window, "automatic": False, "activity": None}
    if event.status == "excluded":
        return {**result, "eligible": False, "label": "已退出当前判断（无有效证据）"}
    if not window["eligible"]:
        labels = {
            "outside_recent_window": "超过7天，不自动重评",
            "missing_news_time": "报道发布时间未知，暂不重评",
            "future_news_time": "报道发布时间在未来，暂不重评",
            "no_eligible_source": "无可用于分析的报道，暂不重评",
        }
        return {**result, "label": labels[window["reason"]]}
    if activity and activity.get("status") in {"queued", "running"}:
        return {
            **result, "activity": activity,
            "automatic": activity.get("kind") != "manual",
            "label": "已排队，等待后台重评" if activity["status"] == "queued" else "后台重评中",
        }
    if event.error and event.error.startswith("预算暂停："):
        return {**result, "label": "预算暂停，保留已有结果", "budget_reason": event.error}
    if event.status == "unavailable":
        label = "待重评，尚未排队" if settings.llm_configured else "模型未配置，尚未排队"
        return {**result, "label": label}
    if event.status in {"partial", "error"}:
        return {**result, "label": "重评失败，尚未排队"}
    if event.analysis_stale or event.status == "stale":
        return {**result, "label": "待重评，尚未排队"}
    labels = {
        "pending": "待分析，尚未排队",
        "analyzing": "上次分析未结束，当前未排队",
        "complete": "已完成",
    }
    return {**result, "label": labels.get(event.status, event.status)}


def _analysis_refresh_states(
    session: Session, request: Request, events: list[Event],
) -> dict[int, dict[str, Any]]:
    identifiers = [event.id for event in events]
    windows = batch_news_window(session, identifiers)
    activity = _coordinator(request).analysis_activity(identifiers)
    return {
        event.id: _analysis_refresh_status(
            event, request.app.state.settings,
            window=windows[event.id], activity=activity.get(event.id),
        )
        for event in events
    }


def _event_dict(event: Event, refresh_status: dict[str, Any]) -> dict[str, Any]:
    impacts = [item for item in event.impacts if item.is_current]
    evidence = assess_event(event)
    return {
        "id": event.id,
        "event_key": event.event_key,
        "status": event.status,
        "analysis_attempts": event.analysis_attempts,
        "analysis_stage": event.analysis_stage,
        "analysis_next_retry_at": event.analysis_next_retry_at,
        "analysis_stale": event.analysis_stale,
        "analysis_stale_reason": event.analysis_stale_reason,
        "analysis_refresh_reason": _display_analysis_reason(event.analysis_stale_reason),
        "analysis_refresh": refresh_status,
        "evidence_version": event.evidence_version,
        "analyzed_evidence_version": event.analyzed_evidence_version,
        "evidence_counts": {
            "reports": evidence.report_count, "report_sources": evidence.report_sources,
            "original_sources": evidence.original_sources,
            "unknown_original_sources": evidence.unknown_original_sources,
            "rule_version": evidence.rule_version,
        },
        "title": event.title,
        "summary": event.summary,
        "event_type": event.event_type,
        "observed_demand": event.observed_demand,
        "demand_status": event.demand_status,
        "evidence_grade": event.evidence_grade,
        "evidence_score": event.evidence_score,
        "missing_proof": event.missing_proof,
        "occurred_at": event.occurred_at,
        "first_disclosed_at": event.first_disclosed_at,
        "fact_time_verified": event.fact_time_verified,
        "financial_period": event.financial_period,
        "fact_source_url": event.fact_source_url,
        "updated_at": event.updated_at,
        "themes": [
            {"id": link.theme.id, "slug": link.theme.slug, "name": link.theme.name}
            for link in event.theme_links
        ],
        "articles": [
            {
                "id": link.article.id,
                "source": link.article.source,
                "title": link.article.title,
                "url": link.article.canonical_url,
                "published_at": link.article.published_at,
                "content_kind": link.article.content_kind,
                "evidence_role": link.article.evidence_role,
                "author_handle": link.article.author_handle,
                "analysis_eligible": link.article.analysis_eligible,
                "original_source_url": link.article.original_source_url,
            }
            for link in event.article_links
        ],
        "impacts": sorted(
            (_impact_dict(item) for item in impacts),
            key=lambda item: item["execution_score"] if item["execution_score"] is not None else -1,
            reverse=True,
        ),
        "unresolved_candidates": event.unresolved_candidates,
        "error": event.error,
    }


def _article_dict(article: Article) -> dict[str, Any]:
    return {
        "id": article.id,
        "source": article.source,
        "title": article.title,
        "summary": article.summary,
        "url": article.canonical_url,
        "published_at": article.published_at,
        "fetched_at": article.fetched_at,
        "content_kind": article.content_kind,
        "evidence_role": article.evidence_role,
        "author_handle": article.author_handle,
        "analysis_eligible": article.analysis_eligible,
        "events": [
            {
                "id": link.event.id,
                "title": link.event.title,
                "status": link.event.status,
                "themes": [item.theme.name for item in link.event.theme_links],
                "securities": [
                    _security_brief(impact.security)
                    for impact in link.event.impacts
                    if impact.is_current
                ],
            }
            for link in article.event_links
        ],
    }


def _x_account_dict(account: XAccount) -> dict[str, Any]:
    return {
        "id": account.id,
        "handle": account.handle,
        "display_name": account.display_name,
        "account_type": account.account_type,
        "tags": account.tags,
        "priority": account.priority,
        "active": account.active,
        "created_at": account.created_at,
        "updated_at": account.updated_at,
    }


def _x_post_dict(post: XPost, settings: Settings | None = None) -> dict[str, Any]:
    labels = {"pending": "待筛选", "review": "待审核", "promoted": "已纳入",
              "context": "仅参考", "ignore": "已忽略", "ignored": "已忽略"}
    screening_note = ""
    if post.screening_status in {"pending", "review"}:
        if settings is not None and not settings.llm_enabled:
            screening_note = "模型筛选已暂停；已采集的原文仍可查看，补抓正文不调用模型。"
        elif settings is not None and not settings.llm_configured:
            screening_note = "模型尚未配置；已采集的原文仍可查看。"
        elif (post.screening or {}).get("error"):
            screening_note = "上次模型筛选未成功；原文仍保留，可在运行状态查看原因。"
        elif post.screening_status == "pending":
            screening_note = "原帖已保存，尚未完成模型筛选。"
    return {
        "id": post.id,
        "account": _x_account_dict(post.account),
        "post_id": post.post_id,
        "url": post.url,
        "post_type": post.post_type,
        "text": post.text,
        "quoted_post_id": post.quoted_post_id,
        "quoted_author_handle": post.quoted_author_handle,
        "quoted_text": post.quoted_text,
        "external_links": post.external_links,
        "media": post.media,
        "public_metrics": post.public_metrics,
        "is_truncated": bool((post.raw_data or {}).get("is_truncated")),
        "content_access": (post.raw_data or {}).get("content_access"),
        "content_fetch": (post.raw_data or {}).get("content_fetch") or {},
        "content_missing": not post.text.strip() and not post.quoted_text.strip(),
        "collection_method": (post.raw_data or {}).get("collection_method", "browser"),
        "published_at": post.published_at,
        "fetched_at": post.fetched_at,
        "screening_status": post.screening_status,
        "screening_status_label": labels.get(post.screening_status, "待核对"),
        "screening_note": screening_note,
        "screening": post.screening,
        "promoted_article_id": post.promoted_article_id,
        "related_event_id": post.related_event_id,
    }


def _latest_snapshot_map(
    session: Session, horizon: int, security_ids: set[int] | None = None
) -> dict[int, SecuritySignalSnapshot]:
    return opportunity_service.latest_snapshot_map(session, horizon, security_ids)


def _research_context(
    session: Session,
    request: Request,
    securities: list[Security],
    holdings: dict[int, str],
    horizon: int = 5,
) -> dict[int, dict[str, Any]]:
    return build_research_context(
        session, request.app.state.settings, securities, holdings, horizon
    )


def _event_coverage(
    signal: dict[str, Any] | None, checks: list[dict[str, Any]], horizon: int,
    now: datetime, market: str, *, withdrawn: bool, has_recent_analysis: bool,
) -> dict[str, Any]:
    ranked = select_event_checks(signal, checks, horizon=horizon, now=now, market_name=market)
    sides = {}
    for check in ranked:
        side = check["directions"].get(str(horizon), "neutral")
        if side not in sides:
            sides[side] = {"event_id": check["event_id"], "title": check["title"],
                           "thesis": check["thesis"], "falsifiers": check["falsifiers"]}
    if withdrawn:
        status, label = "withdrawn", "缺覆盖 · 快照依据已撤回"
    elif not signal:
        status, label = "missing_snapshot", f"缺覆盖 · 缺 {horizon} 日快照"
    elif not ranked or not has_recent_analysis:
        status, label = "no_recent_evidence", "缺覆盖 · 暂无近期分析依据"
    else:
        status = "covered"
        label = {"bullish": "偏多", "bearish": "偏空", "neutral": (
            "中性 · 多空证据并存" if "bullish" in sides and "bearish" in sides
            else "中性 · 已有证据，方向尚不明确"
        )}[signal["direction"]]
    return {"status": status, "label": label, "evidence_count": len(ranked),
            "strongest_by_direction": sides}


def build_research_context(
    session: Session,
    settings: Settings,
    securities: list[Security],
    holdings: dict[int, str],
    horizon: int = 5,
) -> dict[int, dict[str, Any]]:
    """Use the same current evidence and decision rules on every stock surface."""
    if horizon not in VALID_HORIZONS:
        raise HTTPException(status_code=422, detail="horizon 只能是 1、5 或 20")
    ids = {security.id for security in securities}
    if not ids:
        return {}
    now = datetime.now(UTC)
    snapshots = {h: _latest_snapshot_map(session, h, ids) for h in sorted(VALID_HORIZONS)}
    broker_holdings = read_holdings(session, now)
    if broker_holdings["active"]:
        holdings = {
            security_id: effective_facts(broker_holdings, security_id)["holding_status"]
            for security_id in ids
        }
    impact_rows = session.execute(
        select(EventSecurityImpact, recent_news_predicate(now)).join(EventSecurityImpact.event)
        .where(EventSecurityImpact.security_id.in_(ids), EventSecurityImpact.is_current.is_(True),
               EventSecurityImpact.status == "complete")
        .options(contains_eager(EventSecurityImpact.event))
    ).all()
    impacts = [item for item, _ in impact_rows]
    current: dict[int, dict[int, EventSecurityImpact]] = defaultdict(dict)
    recent_counts: dict[int, int] = defaultdict(int)
    for item, recent in impact_rows:
        if event_is_available(item.event, now):
            current[item.security_id][item.event_id] = item
            recent_counts[item.security_id] += int(recent)
    inputs = load_research_inputs(session, securities, impacts, broker_holdings, now)
    from .services.proof_verification import batch_event_proofs

    proof_checks = batch_event_proofs(session, sorted({
        event_id for items in current.values() for event_id in items
    }))
    from .services.earnings_bridge import batch_earnings_scenarios

    earnings = batch_earnings_scenarios(
        session, {security_id: set(items) for security_id, items in current.items()},
        proofs=proof_checks,
    )
    social = batch_social_context(
        session, sorted(ids), now=now, enabled=settings.x_browser_enabled,
        stale_after_hours=settings.x_fetch_interval_hours * 2,
    )
    pe_details = {
        security.id: analysis_response(
            security, inputs.pe_profiles.get(security.id), now=now,
            market_data=inputs.market[security.id],
        ) for security in securities
    }
    companies = read_company_research_batch(
        session, securities, now=now, market_by_id=inputs.market, pe_by_id=pe_details,
    )
    result = {}
    for security in securities:
        signals = {}
        invalidated = []
        for h in sorted(VALID_HORIZONS):
            signal = _signal_dict(snapshots[h].get(security.id))
            if signal and not set(signal["evidence_event_ids"] or []).issubset(
                current[security.id]
            ):
                invalidated.append(h)
                signal = None
            signals[str(h)] = signal
        pe = pe_details[security.id]["summary"]
        titles = {event_id: item.event.title for event_id, item in current[security.id].items()}
        checks: dict[int, dict[str, Any]] = {
            event_id: {
                "event_id": event_id, "title": item.event.title,
                "status": item.event.status,
                "occurred_at": item.event.first_disclosed_at or item.event.occurred_at,
                "first_disclosed_at": item.event.first_disclosed_at,
                "fact_time_verified": item.event.fact_time_verified, "thesis": item.thesis,
                "catalysts": item.catalysts, "risks": item.risks,
                "falsifiers": item.falsifiers, "missing_proof": item.event.missing_proof,
                "proof_verification": proof_checks.get(event_id),
                "financial_anchors": {
                    h: {key: view[key] for key in FinancialAnchors.model_fields if view.get(key)}
                    for h, view in (item.impacts or {}).items() if isinstance(view, dict)
                },
                "directions": {
                    str(h): value.get("direction", "neutral")
                    for h, value in (item.impacts or {}).items() if isinstance(value, dict)
                },
            }
            for event_id, item in current[security.id].items()
        }
        judgments = {
            str(h): build_watchlist_judgment(
                signals[str(h)], pe, titles,
                holding_status=holdings.get(security.id, "unknown"),
                signals_by_horizon=signals, social_context=social[security.id], now=now,
                event_checks=list(checks.values()), horizon=h,
            )
            for h in sorted(VALID_HORIZONS)
        }
        market_research = inputs.market[security.id]
        for check in checks.values():
            check["price_reaction"] = event_price_reaction(
                check["first_disclosed_at"], bool(check["fact_time_verified"]),
                market_research, horizon,
            )
        risk_inputs = get_risk_inputs(session, security.id, now=now, preloaded=inputs.risk)
        risk_plans = {
            str(h): build_risk_plan(
                session, security.id, horizon=h, now=now,
                market_data=market_research, risk_inputs=risk_inputs,
            )
            for h in sorted(VALID_HORIZONS)
        }
        for h in sorted(VALID_HORIZONS):
            judgment = judgments[str(h)]
            judgment["strategy"] = build_decision_layers(
                signals[str(h)], pe, list(checks.values()), market_research, risk_plans[str(h)],
                holding_status=holdings.get(security.id, "unknown"), horizon=h, now=now,
                market_name=security.market,
            )
            judgment["strategy"]["earnings_scenarios"] = earnings.get(security.id, [])
            judgment["action"]["plan"] = read_action_plan(
                session, security.id, h,
                add_calendar_tasks(
                    session, security.id, security.market,
                    extend_action_plan(
                        judgment["action"]["plan"], judgment["strategy"],
                        list(checks.values()), risk_plans[str(h)],
                        now=now, market_name=security.market,
                    ), now, records=inputs.calendars[security.id],
                ), now=now, preloaded=inputs.actions,
            )
        selected = signals[str(horizon)]
        evidence_ids = selected["evidence_event_ids"] if selected else []
        coverage = {
            str(h): _event_coverage(
                signals[str(h)], list(checks.values()), h, now, security.market,
                withdrawn=h in invalidated, has_recent_analysis=bool(recent_counts[security.id]),
            ) for h in sorted(VALID_HORIZONS)
        }
        result[security.id] = {
            "holding_status": holdings.get(security.id, "unknown"),
            "holdings_source": risk_plans[str(horizon)]["inputs"]["holdings_source"],
            "pe_analysis": pe,
            "company_research": companies[security.id],
            "analysis_coverage": {
                **coverage[str(horizon)], "recent_effective_impacts": recent_counts[security.id],
                "last_effective_at": max(
                    (item.created_at for item in current[security.id].values()), default=None,
                ),
            },
            "coverage_by_horizon": coverage,
            "signals": signals,
            "signal": selected,
            "judgments": judgments,
            "judgment": judgments[str(horizon)],
            "market_research": market_research,
            "risk_plans": risk_plans,
            "risk_plan": risk_plans[str(horizon)],
            "social": social[security.id],
            "invalidated_horizons": invalidated,
            "event_checks": [checks[event_id] for event_id in evidence_ids],
        }
    return result


def _signal_dict(snapshot: SecuritySignalSnapshot | None) -> dict[str, Any] | None:
    if snapshot is None:
        return None
    components = snapshot.components or {}
    return {
        "id": snapshot.id,
        "as_of": snapshot.as_of,
        "horizon": snapshot.horizon,
        "score": snapshot.score,
        "research_score": components.get("research_score", snapshot.score),
        "decision_score": components.get("decision_score", snapshot.score),
        "direction": snapshot.direction,
        "confidence": snapshot.confidence,
        "conflict": snapshot.conflict,
        "rank": snapshot.rank,
        "evidence_event_ids": snapshot.evidence_event_ids,
        "components": snapshot.components,
    }


@api_router.post("/runs/ingest", response_model=RunResponse, status_code=status.HTTP_202_ACCEPTED)
def start_ingestion(request: Request) -> IngestionRun:
    try:
        run_id = _coordinator(request).submit_pipeline("manual")
    except PipelineBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    with _session(request) as session:
        run = session.get(IngestionRun, run_id)
        if not run:
            raise HTTPException(status_code=500, detail="任务创建失败")
        return run


@api_router.get("/runs/{run_id}", response_model=RunResponse)
def get_run(run_id: int, request: Request) -> IngestionRun:
    with _session(request) as session:
        run = session.get(IngestionRun, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="任务不存在")
        return run


@api_router.get("/opportunities")
def list_opportunities(
    request: Request,
    market: str | None = Query(default=None, pattern="^(A|HK|US)$"),
    theme: str | None = None,
    horizon: int = Query(default=5),
    limit: int = Query(default=50, ge=1, le=200),
    direction: str = Query(default="bullish", pattern="^(bullish|bearish)$"),
) -> list[dict[str, Any]]:
    if horizon not in VALID_HORIZONS:
        raise HTTPException(status_code=422, detail="horizon 只能是 1、5 或 20")
    with _session(request) as session:
        return opportunity_service.list_security_opportunities(
            session, market, theme, horizon, limit, direction
        )


# Keep the existing private module surface while using one shared implementation.
_aggregate_trend_opportunities = opportunity_service.aggregate_trend_opportunities
_infer_impact_themes = opportunity_service.infer_impact_themes
_themes_are_similar = opportunity_service.themes_are_similar
_opportunity_url = opportunity_service.opportunity_url


def _trend_opportunities(
    request: Request,
    market: str | None,
    theme: str | None,
    horizon: int,
    limit: int | None,
) -> list[dict[str, Any]]:
    with _session(request) as session:
        return opportunity_service.trend_opportunities(
            session, market, theme, horizon, limit
        )


def _dashboard_opportunities(
    request: Request,
    market: str | None,
    theme: str | None,
    horizon: int,
) -> list[dict[str, Any]]:
    with _session(request) as session:
        return opportunity_service.dashboard_opportunities(
            session, market, theme, horizon
        )


def _unique_impact_values(
    impacts: list[EventSecurityImpact], attribute: str, limit: int = 5
) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for impact in sorted(impacts, key=lambda item: item.opportunity_score, reverse=True):
        raw_values = getattr(impact, attribute)
        values = raw_values if isinstance(raw_values, list) else [raw_values]
        for value in values:
            normalized = str(value or "").strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            result.append(normalized)
            if len(result) == limit:
                return result
    return result


def _related_stock_rows(
    impacts: list[EventSecurityImpact], horizon: int, limit: int = 5
) -> list[dict[str, Any]]:
    from .services.scoring import SCORING_VERSION, impact_scoring, summarize_components

    groups: dict[int, dict[str, Any]] = {}
    for impact in impacts:
        if (
            (impact.security.provider_data or {}).get("research_asset")
            or impact.security.symbol in OPPORTUNITY_ASSET_SYMBOLS
        ):
            continue
        horizon_impact = (impact.impacts or {}).get(str(horizon))
        if not isinstance(horizon_impact, dict):
            continue
        scored = impact_scoring(impact)
        confidence = float(horizon_impact.get("confidence") or 0.0)
        direction = str(horizon_impact.get("direction") or "neutral")
        execution = scored["execution_score"] or 0.0
        contribution = DIRECTION_SIGN.get(direction, 0.0) * execution * confidence
        group = groups.setdefault(
            impact.security_id,
            {"security": impact.security, "components": [], "event_ids": set(),
             "best_thesis": "", "best_thesis_weight": -1.0, "blockers": []},
        )
        group["components"].append({
            "event_id": impact.event_id, "direction": direction,
            "opportunity_score": execution,
            "research_opportunity_score": scored["research_score"] or 0.0,
            "confidence": confidence, "decay": 1.0, "contribution": contribution,
            "scoring_status": scored["scoring_status"],
            "scoring_rule_version": scored["scoring_rule_version"],
        })
        group["blockers"].extend(scored["scoring_blockers"])
        group["event_ids"].add(impact.event_id)
        thesis_weight = execution * confidence
        if scored["scoring_status"] == "ready" and impact.thesis and (
            thesis_weight > group["best_thesis_weight"]
        ):
            group["best_thesis"] = impact.thesis
            group["best_thesis_weight"] = thesis_weight

    result = []
    for group in groups.values():
        research_score, score, confidence, conflict, direction = summarize_components(
            group["components"]
        )
        blockers = sorted(set(group["blockers"]))
        versions = {item["scoring_rule_version"] for item in group["components"]}
        version = (next(iter(versions)) if len(versions) == 1
                   else "mixed:" + "+".join(sorted(versions)) if versions else SCORING_VERSION)
        result.append(
            {
                "security": _security_brief(group["security"]),
                "score": round(score, 2),
                "research_score": round(research_score, 2),
                "scoring_rule_version": version,
                "scoring_status": "blocked" if blockers else "ready",
                "scoring_blockers": blockers,
                "direction": direction,
                "confidence": round(confidence, 4),
                "conflict": round(max(0.0, min(1.0, conflict)), 4),
                "evidence_event_count": len(group["event_ids"]),
                "thesis": group["best_thesis"],
                "relevance": abs(score),
            }
        )
    result.sort(
        key=lambda item: (
            item["relevance"],
            abs(item["score"]),
            item["security"]["symbol"],
        ),
        reverse=True,
    )
    return result[:limit]


def _opportunity_detail(
    request: Request,
    kind: str,
    name: str,
    horizon: int,
    market: str | None,
    theme: str | None,
) -> dict[str, Any]:
    if kind not in OPPORTUNITY_KINDS:
        raise HTTPException(status_code=404, detail="机会不存在")
    opportunities = _trend_opportunities(request, market, theme, horizon, None)
    opportunity = next(
        (
            item
            for item in opportunities
            if item["kind"] == kind and item["name"] == name
        ),
        None,
    )
    if opportunity is None:
        raise HTTPException(status_code=404, detail="机会不存在或已无有效信号")

    event_ids = set(opportunity["event_ids"])
    security_ids = set(opportunity["security_ids"])
    with _session(request) as session:
        events = list(
            session.scalars(_event_query().where(Event.id.in_(event_ids))).unique().all()
        ) if event_ids else []
        events.sort(
            key=lambda item: item.occurred_at or item.created_at,
            reverse=True,
        )
        impacts = [
            impact
            for event in events
            for impact in event.impacts
            if impact.is_current and impact.status == "complete"
        ]
        defining_impacts = [
            impact for impact in impacts if impact.security_id in security_ids
        ]
        event_rows = []
        refresh_states = _analysis_refresh_states(session, request, events[:10])
        for event in events[:10]:
            row = _event_dict(event, refresh_states[event.id])
            relevant_impacts = [
                impact for impact in defining_impacts if impact.event_id == event.id
            ]
            row["themes"] = [
                item
                for item in row["themes"]
                if _themes_are_similar(item["name"], opportunity["name"])
            ]
            row["opportunity_evidence"] = _unique_impact_values(
                relevant_impacts, "evidence", 3
            )
            row["opportunity_theses"] = _unique_impact_values(
                relevant_impacts, "thesis", 3
            )
            event_rows.append(row)
        stocks = _related_stock_rows(defining_impacts, horizon)

    back_params: dict[str, str | int] = {"horizon": horizon}
    if market:
        back_params["market"] = market
    if theme:
        back_params["theme"] = theme
    return {
        **opportunity,
        "horizon": horizon,
        "events": event_rows,
        "event_total": len(events),
        "stocks": stocks,
        "analysis": {
            "theses": _unique_impact_values(defining_impacts, "thesis"),
            "catalysts": _unique_impact_values(defining_impacts, "catalysts"),
            "risks": _unique_impact_values(defining_impacts, "risks"),
            "falsifiers": _unique_impact_values(defining_impacts, "falsifiers"),
        },
        "back_url": f"/?{urlencode(back_params)}",
    }


@api_router.get("/securities")
def list_securities(
    request: Request,
    market: str | None = Query(default=None, pattern="^(A|HK|US)$"),
    q: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    with _session(request) as session:
        query = select(Security).where(Security.active.is_(True))
        if market:
            query = query.where(Security.market == market)
        if q:
            q = q.strip()
            query = query.where(
                Security.name.ilike(f"%{q}%") | Security.symbol.ilike(f"%{q}%")
            )
        if q:
            expected = q.casefold()
            query = query.order_by(case((
                or_(func.lower(Security.symbol) == expected, func.lower(Security.name) == expected),
                0,
            ), else_=1))
        securities = session.scalars(query.order_by(Security.market, Security.symbol).limit(limit))
        return [_security_brief(item) for item in securities]


@api_router.get("/securities/{security_id}")
def get_security(security_id: int, request: Request, horizon: int = 5) -> dict[str, Any]:
    with _session(request) as session:
        security = session.scalar(
            select(Security)
            .where(Security.id == security_id)
            .options(
                selectinload(Security.impacts).selectinload(EventSecurityImpact.event),
                selectinload(Security.watchlist_entry),
            )
        )
        if security is None:
            raise HTTPException(status_code=404, detail="证券不存在")
        context = _research_context(
            session, request, [security],
            {security.id: security.watchlist_entry.holding_status}
            if security.watchlist_entry else {},
            horizon,
        )[security.id]
        impacts = [item for item in security.impacts if item.is_current]
        impacts.sort(key=lambda item: item.event.occurred_at or item.created_at, reverse=True)
        stale_events = {
            item.event_id: item.event for item in security.impacts
            if item.event.analysis_stale and item.event.status != "excluded"
        }
        refresh_states = _analysis_refresh_states(session, request, list(stale_events.values()))
        return {
            **_security_brief(security),
            "aliases": security.aliases,
            "business_summary": security.business_summary,
            "timezone": security.timezone,
            "calendar": security.calendar,
            "watchlisted": security.watchlist_entry is not None,
            "reanalysis_events": [
                {
                    "id": event.id,
                    "title": event.title,
                    "reason": _display_analysis_reason(event.analysis_stale_reason),
                    "status": event.status,
                    "status_label": refresh_states[event.id]["label"],
                    "automatic": refresh_states[event.id]["automatic"],
                    "analysis_refresh": refresh_states[event.id],
                }
                for event in stale_events.values()
            ],
            **context,
            "impacts": [
                {**_impact_dict(item), "event_title": item.event.title}
                for item in impacts
            ],
        }


@api_router.get("/securities/{security_id}/pe-analysis")
def get_pe_analysis(security_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        security = _require_watchlisted_security(session, security_id)
        profile = session.scalar(
            select(PEAnalysisProfile).where(PEAnalysisProfile.security_id == security_id)
        )
        return analysis_response(
            security, profile, market_data=get_market_research(session, security_id),
        )


@api_router.get("/securities/{security_id}/pe-analysis/section", response_class=HTMLResponse)
def pe_section(security_id: int, request: Request) -> HTMLResponse:
    pe = get_pe_analysis(security_id, request)
    return request.app.state.templates.TemplateResponse(
        request=request, name="security.html",
        context={"section": "pe", "security": {**pe["security"], "watchlisted": True},
                 "pe_analysis": pe},
    )


@api_router.put("/securities/{security_id}/pe-analysis")
def update_pe_analysis(
    security_id: int, payload: PEAnalysisUpdate, request: Request
) -> dict[str, Any]:
    with _session(request) as session:
        security = _require_watchlisted_security(session, security_id)
        try:
            profile = get_or_create_profile(session, security, payload.expected_revision)
        except SettingsConflict as exc:
            latest = analysis_response(security, security.pe_analysis_profile)
            keys = ("overrides", "override_basis", "basis_scope", "assumptions")
            editable = {key: latest[key] for key in keys}
            raise HTTPException(409, exc.detail(editable)) from exc
        apply_update(profile, payload)
        session.commit()
        return analysis_response(
            security, profile, market_data=get_market_research(session, security_id),
        )


@api_router.post("/securities/{security_id}/pe-analysis/refresh")
def refresh_pe_analysis(security_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        security = _require_watchlisted_security(session, security_id)
        market, symbol = security.market, security.symbol
        provider_data = dict(security.provider_data or {})
    try:
        snapshot = request.app.state.fundamental_provider.fetch(market, symbol, provider_data)
    except Exception as exc:
        with _session(request) as session:
            security = _require_watchlisted_security(session, security_id)
            profile = get_or_create_profile(session, security)
            record_refresh_error(profile, exc)
            session.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="自动基础数据刷新失败，已保留上次成功数据",
        ) from exc
    with _session(request) as session:
        security = _require_watchlisted_security(session, security_id)
        profile = get_or_create_profile(session, security)
        apply_snapshot(profile, snapshot)
        if snapshot.market_cap is not None:
            security.market_cap = snapshot.market_cap
        session.commit()
        return analysis_response(
            security, profile, market_data=get_market_research(session, security_id),
        )


@api_router.get("/themes")
def list_themes(
    request: Request, q: str | None = None, limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit 只能是 1 至 500")
    with _session(request) as session:
        query = (
            select(Theme, func.count(EventTheme.event_id))
            .outerjoin(EventTheme, EventTheme.theme_id == Theme.id)
            .group_by(Theme.id).order_by(Theme.name)
        )
        if q:
            query = query.where(
                Theme.name.contains(q.strip(), autoescape=True)
                | Theme.slug.contains(q.strip(), autoescape=True)
            )
        if limit is not None:
            query = query.limit(limit)
        return [
            {
                "id": item.id,
                "slug": item.slug,
                "name": item.name,
                "description": item.description,
                "event_count": event_count,
            }
            for item, event_count in session.execute(query)
        ]


@api_router.get("/themes/{theme_id}")
def get_theme(theme_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        theme = session.scalar(
            select(Theme)
            .where(Theme.id == theme_id)
            .options(
                selectinload(Theme.event_links)
                .selectinload(EventTheme.event)
                .selectinload(Event.impacts)
                .selectinload(EventSecurityImpact.security)
            )
        )
        if theme is None:
            raise HTTPException(status_code=404, detail="主题不存在")
        events = [link.event for link in theme.event_links]
        impacts = [
            impact
            for event in events
            for impact in event.impacts
            if impact.is_current and impact.status == "complete"
        ]
        candidates = sorted(
            [_impact_dict(item) for item in impacts],
            key=lambda item: item["execution_score"] if item["execution_score"] is not None else -1,
            reverse=True,
        )
        return {
            "id": theme.id,
            "slug": theme.slug,
            "name": theme.name,
            "description": theme.description,
            "events": [
                {"id": item.id, "title": item.title, "occurred_at": item.occurred_at}
                for item in sorted(
                    events,
                    key=lambda value: value.occurred_at or value.created_at,
                    reverse=True,
                )
            ],
            "candidates": candidates,
        }


@api_router.get("/events/{event_id}")
def get_event(event_id: int, request: Request) -> dict[str, Any]:
    from .services.earnings_bridge import INPUT_LABELS, get_earnings_scenario
    from .services.fact_verification import assess_event_timing
    from .services.proof_verification import get_event_proof, get_event_proof_history

    with _session(request) as session:
        event = session.scalar(_event_query().where(Event.id == event_id))
        if event is None:
            raise HTTPException(status_code=404, detail="事件不存在")
        refresh_states = _analysis_refresh_states(session, request, [event])
        result = _event_dict(event, refresh_states[event.id])
        result["timing_verification"] = assess_event_timing(session, event_id)
        result["proof_verification"] = get_event_proof(session, event_id)
        result["proof_verification"]["history"] = get_event_proof_history(session, event_id)
        result["earnings_input_labels"] = INPUT_LABELS
        result["earnings_scenarios"] = [
            {**get_earnings_scenario(session, event_id, security_id),
             "current_association": any(item.security_id == security_id and item.is_current
                                        for item in event.impacts)}
            for security_id in sorted({item.security_id for item in event.impacts})
        ]
        inputs_by_id = {item.id: item.research_inputs for item in event.impacts}
        for item in result["impacts"]:
            item["research_inputs"] = inputs_by_id[item["id"]]
        result["analysis_history"] = [
            {**_impact_dict(item), "research_inputs": item.research_inputs,
             "created_at": item.created_at}
            for item in sorted(event.impacts, key=lambda value: value.id, reverse=True)
            if not item.is_current
        ][:20]
        social_posts = session.scalars(
            select(XPost)
            .where(XPost.related_event_id == event_id)
            .options(selectinload(XPost.account))
            .order_by(XPost.published_at.desc())
        ).all()
        result["x_posts"] = [_x_post_dict(item) for item in social_posts]
        return result


@api_router.post("/events/{event_id}/analyses", status_code=status.HTTP_202_ACCEPTED)
def reanalyze_event(event_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        event = session.get(Event, event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="事件不存在")
        refresh_status = _analysis_refresh_status(
            event, request.app.state.settings,
            window=batch_news_window(session, [event_id])[event_id],
        )
        if not refresh_status["eligible"]:
            raise HTTPException(status_code=422, detail=refresh_status["label"])
    try:
        _coordinator(request).submit_analysis(event_id)
    except PipelineBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"event_id": event_id, "status": "queued"}


@api_router.post("/research/validation/{snapshot_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry_validation(snapshot_id: int, request: Request) -> dict[str, Any]:
    from .services.action_evaluation import retry_action_validation

    with _session(request) as session:
        try:
            result = retry_action_validation(session, snapshot_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        session.commit()
    try:
        _coordinator(request).submit_evaluation()
    except PipelineBusyError:
        return {**result, "dispatch": "deferred",
                "message": "后台繁忙，已保留待验证状态，下次验证任务将继续处理。"}
    return {**result, "dispatch": "queued", "message": "已提交验证任务。"}


@api_router.get("/news")
def list_news(
    request: Request,
    symbol: str | None = None,
    source: str | None = None,
    direction: str | None = Query(default=None, pattern="^(bullish|neutral|bearish)$"),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    with _session(request) as session:
        query = (
            select(Article)
            .order_by(Article.published_at.desc(), Article.id.desc())
            .options(
                selectinload(Article.event_links)
                .selectinload(EventArticle.event)
                .selectinload(Event.theme_links)
                .selectinload(EventTheme.theme),
                selectinload(Article.event_links)
                .selectinload(EventArticle.event)
                .selectinload(Event.impacts)
                .selectinload(EventSecurityImpact.security),
            )
        )
        if source:
            query = query.where(Article.source.ilike(f"%{source}%"))
        if symbol:
            query = query.where(Article.event_links.any(EventArticle.event.has(
                Event.impacts.any(
                    EventSecurityImpact.is_current.is_(True)
                    & EventSecurityImpact.security.has(
                        func.upper(Security.symbol) == symbol.upper()
                    )
                )
            )))
        if direction:
            query = query.where(Article.event_links.any(EventArticle.event.has(
                Event.impacts.any(EventSecurityImpact.is_current.is_(True) & or_(*(
                    EventSecurityImpact.impacts[str(h)]["direction"].as_string() == direction
                    for h in sorted(VALID_HORIZONS)
                )))
            )))
        return [_article_dict(item) for item in session.scalars(query.limit(limit)).unique()]


@api_router.get("/news/{article_id}")
def get_news(article_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        article = session.scalar(
            select(Article)
            .where(Article.id == article_id)
            .options(
                selectinload(Article.event_links)
                .selectinload(EventArticle.event)
                .selectinload(Event.theme_links)
                .selectinload(EventTheme.theme),
                selectinload(Article.event_links)
                .selectinload(EventArticle.event)
                .selectinload(Event.impacts)
                .selectinload(EventSecurityImpact.security),
            )
        )
        if article is None:
            raise HTTPException(status_code=404, detail="新闻不存在")
        return _article_dict(article)


@api_router.get("/x/accounts")
def list_x_accounts(request: Request) -> list[dict[str, Any]]:
    with _session(request) as session:
        accounts = session.scalars(
            select(XAccount).order_by(XAccount.priority, XAccount.id)
        ).all()
        return [_x_account_dict(item) for item in accounts]


@api_router.post("/x/accounts", status_code=status.HTTP_201_CREATED)
def create_x_account(payload: XAccountInput, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        existing = session.scalar(
            select(XAccount).where(XAccount.handle.ilike(payload.handle))
        )
        if existing is not None:
            raise HTTPException(status_code=409, detail="该 X 账号已存在")
        account = XAccount(**payload.model_dump())
        if not account.display_name:
            account.display_name = account.handle
        session.add(account)
        session.commit()
        return _x_account_dict(account)


@api_router.patch("/x/accounts/{account_id}")
def update_x_account(
    account_id: int, payload: XAccountUpdate, request: Request
) -> dict[str, Any]:
    with _session(request) as session:
        account = session.get(XAccount, account_id)
        if account is None:
            raise HTTPException(status_code=404, detail="X 账号不存在")
        for name, value in payload.model_dump(exclude_unset=True).items():
            setattr(account, name, value)
        account.updated_at = datetime.now(UTC)
        session.commit()
        return _x_account_dict(account)


@api_router.delete("/x/accounts/{account_id}")
def delete_x_account(account_id: int, request: Request) -> dict[str, Any]:
    with _session(request) as session:
        account = session.get(XAccount, account_id)
        if account is None:
            raise HTTPException(status_code=404, detail="X 账号不存在")
        # Preserve saved research even when SQLite foreign-key enforcement is disabled.
        session.execute(
            update(XClaim)
            .where(XClaim.post_id.in_(select(XPost.id).where(XPost.account_id == account_id)))
            .values(post_id=None)
        )
        session.execute(delete(SourceHealth).where(SourceHealth.source == f"X:@{account.handle}"))
        session.delete(account)
        session.commit()
        return {"deleted": True, "account_id": account_id}


@api_router.get("/x/posts")
def list_x_posts(
    request: Request,
    account_id: int | None = Query(default=None, gt=0),
    screening_status: str | None = Query(default=None, max_length=20),
    classification: str | None = Query(default=None, max_length=20),
    limit: int = Query(default=100, ge=1, le=500),
    post_id: int | None = None,
) -> list[dict[str, Any]]:
    with _session(request) as session:
        query = (
            select(XPost)
            .options(selectinload(XPost.account))
            .order_by(XPost.published_at.desc(), XPost.id.desc())
        )
        if account_id is not None:
            query = query.where(XPost.account_id == account_id)
        if post_id is not None:
            query = query.where(XPost.id == post_id)
        if screening_status in {"ignore", "ignored"}:
            query = query.where(XPost.screening_status.in_(["ignore", "ignored"]))
        elif screening_status:
            query = query.where(XPost.screening_status == screening_status)
        if classification:
            query = query.where(XPost.screening["classification"].as_string() == classification)
        return [_x_post_dict(item, request.app.state.settings)
                for item in session.scalars(query.limit(limit))]


@api_router.post("/x/posts/{post_id}/refresh-content")
def refresh_x_post_content(post_id: int, request: Request) -> dict[str, Any]:
    try:
        result = _coordinator(request).x_ingestion.refresh_post(post_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    posts = list_x_posts(request, account_id=None, screening_status=None,
                         classification=None, limit=1, post_id=post_id)
    return {**result, "post": posts[0] if posts else None}


@api_router.post("/x/posts/{post_id}/decision")
def decide_x_post(
    post_id: int, payload: XPostDecision, request: Request
) -> dict[str, Any]:
    coordinator = _coordinator(request)
    with _session(request) as session:
        try:
            event_id = coordinator.x_ingestion.apply_decision(
                session,
                post_id,
                payload.decision,
                event_id=payload.event_id,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        session.commit()
        if event_id is not None:
            from .services.scoring import rebuild_signal_snapshots

            rebuild_signal_snapshots(session)
        event = session.get(Event, event_id) if event_id is not None else None
        affected_status = event.status if event else None
    result: dict[str, Any] = {
        "post_id": post_id, "decision": payload.decision, "event_id": event_id,
        "analysis_status": "not_required", "message": "人工决定已保存。",
    }
    if event_id is not None:
        if affected_status == "excluded":
            result["message"] = "人工决定已保存；事件已无有效证据，旧分析已退出当前判断。"
            return result
        if payload.decision != "promote":
            result.update(analysis_status="reanalysis_required", message=(
                f"人工决定已保存；依据已变化，请到事件 #{event_id} 核对后点击“重新分析”。"
            ))
            return result
        try:
            coordinator.submit_analysis(event_id)
        except PipelineBusyError:
            result.update(
                analysis_status="pending",
                message=(f"人工决定已保存；后台正忙，关联事件待分析。请稍后到事件 #{event_id} "
                         "点击“重新分析”。"),
            )
        else:
            result.update(
                analysis_status="queued", message="人工决定已保存，关联事件分析已排队。",
            )
    return result


@api_router.get("/runs/x-ingest/status")
def x_ingestion_status(request: Request) -> dict[str, str]:
    return {"status": _coordinator(request).x_status}


@api_router.post("/runs/x-ingest", status_code=status.HTTP_202_ACCEPTED)
def start_x_ingestion(request: Request) -> dict[str, str]:
    try:
        _coordinator(request).submit_x_ingestion()
    except PipelineBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "queued"}


@api_router.get("/metrics")
def metrics(
    request: Request,
    security_id: int | None = None,
    market: str | None = Query(default=None, pattern="^(A|HK|US)$"),
    horizon: int | None = None,
    since: datetime | None = None,
    top_k: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
    if horizon is not None and horizon not in VALID_HORIZONS:
        raise HTTPException(status_code=422, detail="horizon 只能是 1、5 或 20")
    with _session(request) as session:
        return build_metrics(
            session,
            security_id=security_id,
            market=market,
            horizon=horizon,
            since=since,
            top_k=top_k,
        )


@api_router.get("/watchlist")
def get_watchlist(request: Request, response: Response, horizon: int = 5) -> list[dict[str, Any]]:
    return _watchlist_view(request, horizon, response)


def _watchlist_view(
    request: Request, horizon: int, response: Response | None = None,
) -> list[dict[str, Any]]:
    with _session(request) as session:
        revision = watchlist_revision(session)
        if response is not None:
            response.headers["X-Watchlist-Revision"] = str(revision)
        items = session.scalars(
            select(Watchlist)
            .options(selectinload(Watchlist.security))
            .order_by(Watchlist.position, Watchlist.id)
        ).all()
        context = _research_context(
            session, request, [item.security for item in items],
            {item.security_id: item.holding_status for item in items}, horizon,
        )
        return [
            {
                "security_id": item.security_id,
                "revision": revision,
                "active": item.active,
                "position": item.position,
                "security": _security_brief(item.security),
                **context[item.security_id],
            }
            for item in items
        ]


@api_router.put("/watchlist")
def replace_watchlist(
    payload: WatchlistReplace, request: Request, response: Response,
) -> list[dict[str, Any]]:
    with HOLDINGS_LOCK, _session(request) as session:
        try:
            expected = payload.expected_revision
            if expected is not None and expected != watchlist_revision(session):
                claim_settings(session, WatchlistRevision, {"id": 1}, expected)
            # Resolving an unknown ticker can call a provider. Claim the list after lookup,
            # then check the revision again in the transaction that replaces its contents.
            resolved = [
                (_resolve_watchlist_security(session, item), item) for item in payload.items
            ]
            version = claim_settings(session, WatchlistRevision, {"id": 1}, expected)
        except SettingsConflict as exc:
            choices = session.execute(select(
                Watchlist.security_id, Security.symbol, Watchlist.active,
                Watchlist.position, Watchlist.holding_status,
            ).join(Security).order_by(Watchlist.position, Watchlist.id))
            latest = {"items": [dict(row) for row in choices.mappings()]}
            raise HTTPException(409, exc.detail(latest)) from exc
        security_ids = [security.id for security, _ in resolved]
        if len(security_ids) != len(set(security_ids)):
            raise HTTPException(status_code=422, detail="自选证券不能重复")
        previous_active = set(session.scalars(
            select(Watchlist.security_id).where(Watchlist.active.is_(True))
        ))
        added_daily_ids = [
            security.id for security, item in resolved
            if item.active and security.market in {"US", "HK"}
            and security.id not in previous_active
        ]
        previous_holdings = {
            security_id: holding_status
            for security_id, holding_status in session.execute(
                select(Watchlist.security_id, Watchlist.holding_status)
            )
        }
        broker_holdings = read_holdings(session)
        if broker_holdings["active"]:
            for security, item in resolved:
                broker_status = effective_facts(broker_holdings, security.id)["holding_status"]
                if (
                    "holding_status" in item.model_fields_set
                    and item.holding_status != broker_status
                ):
                    raise HTTPException(409, "实际持仓由 IBKR 同步，不能手动覆盖持仓状态")
                previous_holdings[security.id] = broker_status
        version.revision += 1
        session.execute(delete(Watchlist))
        session.add_all(
            [
                Watchlist(
                    security_id=security.id,
                    active=item.active,
                    position=position,
                    holding_status=(
                        item.holding_status if "holding_status" in item.model_fields_set
                        else previous_holdings.get(security.id, "unknown")
                    ),
                )
                for position, (security, item) in enumerate(resolved)
            ]
        )
        session.commit()
    queue_daily_bar_refresh(request, added_daily_ids)
    return get_watchlist(request, response)


def _effective_impact_predicate(now: datetime) -> ColumnElement[bool]:
    fact_time = func.coalesce(Event.first_disclosed_at, Event.occurred_at)
    return and_(
        EventSecurityImpact.is_current.is_(True), EventSecurityImpact.status == "complete",
        Event.analysis_stale.is_(False), Event.status != "excluded",
        Event.demand_status != "narrative_only", ~Event.observed_demand.contains("仅有叙事"),
        or_(fact_time.is_(None), fact_time <= now + timedelta(minutes=5)),
    )


def _analysis_coverage(session: Session, now: datetime) -> dict[str, Any]:
    impact = EventSecurityImpact
    query = select(
        func.count(case((recent_news_predicate(now), impact.id))).label("recent"),
        func.max(impact.created_at).label("last_effective_at"),
    ).select_from(impact).join(Event).where(_effective_impact_predicate(now))
    row = session.execute(query).one()
    return {"recent_effective_impacts": row.recent, "last_effective_at": row.last_effective_at}


@api_router.get("/health")
def health(request: Request) -> dict[str, Any]:
    semantic_clustering = _coordinator(request).ingestion.semantic_matcher.status()
    with _session(request) as session:
        settings = request.app.state.settings
        bind = session.get_bind()
        try:
            budget = LLMBudget(settings, engine=bind if isinstance(bind, Engine) else bind.engine)
            budget_status = budget.snapshot()
        except LLMBudgetError as exc:
            budget_status = {
                "limit_micro_usd": dollars_to_micros(settings.llm_daily_budget_usd),
                "timezone": "Asia/Shanghai", "blocked": True, "block_reason": str(exc),
            }
        sources = session.scalars(select(SourceHealth).order_by(SourceHealth.source)).all()
        runs = session.scalars(
            select(IngestionRun).order_by(IngestionRun.id.desc()).limit(10)
        ).all()
        latest_run = runs[0] if runs else None
        source_states = [describe_source(item, request.app.state.settings) for item in sources]
        historical_markets = {
            market
            for item in sources
            if item.capability == "news" and item.coverage == "broad" and item.last_success_at
            for market in item.markets
        }
        broad_markets = {
            market for item in source_states
            if item["capability"] == "news" and item["coverage"] == "broad"
            and item["availability"] == "fresh" for market in item["markets"]
        }
        now = datetime.now(UTC)
        research = _analysis_coverage(session, now)
        latest_analysis = session.scalar(select(IngestionRun).where(
            IngestionRun.summary["stop_reason"].as_string().is_not(None),
        ).order_by(IngestionRun.id.desc()).limit(1))
        queue = AnalysisFunnel()
        queue.measure_queue(session, now)
        summary = latest_analysis.summary if latest_analysis else {}
        no_output = not research["recent_effective_impacts"]
        blocker: str | None
        if not settings.auto_analyze:
            blocker = "auto_analyze_disabled"
        elif not settings.llm_enabled:
            blocker = "llm_disabled"
        elif not settings.llm_configured and not getattr(_coordinator(request).analyzer,
                                                        "_completion", None):
            blocker = "llm_not_configured"
        elif budget_status.get("blocked"):
            blocker = "budget_exhausted" if budget_status["block_reason"] == "daily_limit" else (
                "budget_unavailable")
        elif summary.get("first_blocker") in {
            "budget_exhausted", "budget_unavailable", "analysis_failed",
            "no_candidates_matched", "no_new_impacts", "pipeline_failed",
        }:
            blocker = summary["first_blocker"]
        elif queue.window_eligible:
            blocker = "awaiting_analysis"
        else:
            blocker = "no_eligible_events" if no_output else None
        research.update(
            window_eligible=queue.window_eligible, oldest_pending_at=queue.oldest_pending_at,
            latest_run_id=latest_analysis.id if latest_analysis else None,
            funnel=({f.name: summary.get(f.name) for f in fields(AnalysisFunnel)}
                    if latest_analysis else None),
            first_blocker=blocker,
            warning="近 7 天报道的当前有效个股分析为 0，研究缺覆盖。" if no_output else None,
        )
        source_ok = broad_markets == VALID_MARKETS
        return {
            "service_status": "ok",
            "status": "ok" if source_ok and not (no_output and (
                queue.window_eligible or latest_analysis)) else "degraded",
            "overall_status": "ok" if source_ok and not no_output else "degraded",
            "analysis": research,
            "coverage_warning": (
                None
                if broad_markets == VALID_MARKETS
                else "新闻源覆盖不完整；未采集到新闻不代表没有市场影响。"
            ),
            "market_coverage": {
                market: ("broad" if market in broad_markets else "partial")
                for market in sorted(VALID_MARKETS)
            },
            "historical_market_coverage": {
                market: ("broad" if market in historical_markets else "partial")
                for market in sorted(VALID_MARKETS)
            },
            "llm_configured": request.app.state.settings.llm_configured,
            "llm_enabled": settings.llm_enabled,
            "llm_budget": budget_status,
            "tushare_configured": request.app.state.settings.tushare_configured,
            "semantic_clustering": semantic_clustering,
            "scheduler_enabled": request.app.state.settings.scheduler_enabled,
            "pipeline_busy": _coordinator(request).busy,
            "x_browser_enabled": request.app.state.settings.x_browser_enabled,
            "x_fetch_interval_hours": request.app.state.settings.x_fetch_interval_hours,
            "latest_run": (
                RunResponse.model_validate(latest_run).model_dump() if latest_run else None
            ),
            "latest_runs": [RunResponse.model_validate(run).model_dump() for run in runs],
            "sources": source_states,
        }


@web_router.get("/", response_class=HTMLResponse)
def dashboard(
    request: Request,
    market: str | None = None,
    theme: str | None = None,
    horizon: int = 5,
) -> HTMLResponse:
    opportunities = _dashboard_opportunities(request, market, theme, horizon)
    watchlist = _watchlist_view(request, horizon)
    themes = list_themes(request, q=theme, limit=30)
    coverage = health(request)
    with _session(request) as session:
        macro_row = session.execute(
            select(Event.id, Article.title, Article.summary, Article.fetched_at)
            .join(EventArticle, EventArticle.event_id == Event.id)
            .join(Article, Article.id == EventArticle.article_id)
            .where(
                Article.source == "BLS Employment Situation",
                Article.fetched_at >= datetime.now(UTC) - timedelta(days=7),
            )
            .order_by(Article.fetched_at.desc(), Article.id.desc())
            .limit(1)
        ).first()
        macro_context = (
            {
                "event_id": macro_row.id,
                "title": macro_row.title,
                "summary": macro_row.summary,
                "fetched_at": macro_row.fetched_at,
                "direction_note": "已纳入宏观背景；缺少市场一致预期，暂不计入个股方向",
            }
            if macro_row is not None
            else None
        )
        watchlist_rows = []
        for item in watchlist:
            item["judgment"]["macro"] = macro_context
            watchlist_rows.append(item)
        events = session.scalars(
            _event_query().order_by(Event.occurred_at.desc(), Event.id.desc()).limit(12)
        ).unique().all()
        refresh_states = _analysis_refresh_states(session, request, list(events))
        recent_events = [_event_dict(item, refresh_states[item.id]) for item in events]
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "opportunities": opportunities,
            "watchlist": watchlist_rows,
            "themes": themes,
            "events": recent_events,
            "coverage": coverage,
            "selected_market": market,
            "selected_theme": theme,
            "horizon": horizon,
        },
    )


@web_router.get("/opportunities/{kind}", response_class=HTMLResponse)
def opportunity_page(
    kind: str,
    request: Request,
    name: str = Query(min_length=1, max_length=160),
    horizon: int = Query(default=5),
    market: str | None = Query(default=None, pattern="^(A|HK|US)$"),
    theme: str | None = None,
) -> HTMLResponse:
    opportunity = _opportunity_detail(
        request, kind, name, horizon, market, theme
    )
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="opportunity.html",
        context={"opportunity": opportunity},
    )


@web_router.get("/securities/{security_id}", response_class=HTMLResponse)
def security_page(security_id: int, request: Request, horizon: int = 5) -> HTMLResponse:
    security = get_security(security_id, request, horizon)
    cutoff = None
    if security["market"] in {"US", "HK"}:
        from .services.daily_bars import SOURCE

        with _session(request) as session:
            cutoff = session.scalar(select(func.max(DailyBar.trade_date)).where(
                DailyBar.security_id == security_id, DailyBar.source == SOURCE,
            ))
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="security.html",
        context={
            "security": security, "chart_cutoff": cutoff,
            "horizon": horizon,
            "pe_analysis": get_pe_analysis(security_id, request)
            if security["watchlisted"]
            else None,
        },
    )


@web_router.get("/themes/{theme_id}", response_class=HTMLResponse)
def theme_page(theme_id: int, request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request=request, name="theme.html", context={"theme": get_theme(theme_id, request)}
    )


@web_router.get("/events/{event_id}", response_class=HTMLResponse)
def event_page(event_id: int, request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request=request, name="event.html", context={"event": get_event(event_id, request)}
    )


@web_router.get("/news/{article_id}", response_class=HTMLResponse)
def news_detail(article_id: int, request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request=request, name="detail.html", context={"article": get_news(article_id, request)}
    )


@web_router.get("/metrics", response_class=HTMLResponse)
def metrics_page(
    request: Request, market: str | None = None, horizon: int | None = None
) -> HTMLResponse:
    data = metrics(request, market=market, horizon=horizon, top_k=10)
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="metrics.html",
        context={"metrics": data, "market": market, "horizon": horizon},
    )


@web_router.get("/watchlist", response_class=HTMLResponse)
def watchlist_page(request: Request) -> HTMLResponse:
    with _session(request) as session:
        revision = watchlist_revision(session)
        holdings = read_holdings(session)
        now = datetime.now(UTC)
        entries = session.scalars(select(Watchlist).options(
            selectinload(Watchlist.security).selectinload(Security.pe_analysis_profile),
        ).order_by(Watchlist.position, Watchlist.id)).all()
        companies = read_company_research_batch(
            session, [item.security for item in entries], now=now,
        )
        impact = EventSecurityImpact
        published = latest_recent_news_time(now)
        ranked = select(
            impact.security_id, Event.id.label("event_id"), Event.title,
            published.label("published_at"), func.row_number().over(
                partition_by=impact.security_id, order_by=(published.desc(), impact.id.desc()),
            ).label("rank"),
        ).select_from(impact).join(Event).where(
            impact.security_id.in_(companies), _effective_impact_predicate(now),
            recent_news_predicate(now),
        ).subquery()
        recent = {row.security_id: row for row in session.execute(
            select(ranked).where(ranked.c.rank == 1))}
        items = [{
            "security_id": item.security_id, "company_research": companies[item.security_id],
            "recent_event": recent.get(item.security_id),
            "active": item.active,
            "position": item.position,
            "security": _security_brief(item.security),
            "holding_status": (
                effective_facts(holdings, item.security_id)["holding_status"]
                if holdings["active"] else item.holding_status
            ),
            "pe_analysis": analysis_response(
                item.security, item.security.pe_analysis_profile, now=now,
            )["summary"],
        } for item in entries]
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="watchlist.html",
        context={"items": items, "holdings": holdings, "revision": revision},
    )


@web_router.get("/x", response_class=HTMLResponse)
def x_posts_page(
    request: Request,
    account_id: str | None = None,
    screening_status: str | None = None,
    post_id: int | None = None,
) -> HTMLResponse:
    try:
        selected_account = int(account_id) if account_id else None
        if selected_account is not None and selected_account < 1:
            raise ValueError
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="account_id 必须为正整数或留空") from exc
    settings = request.app.state.settings
    with _session(request) as session:
        collection = collection_status(
            session, datetime.now(UTC), enabled=settings.x_browser_enabled,
            stale_after_hours=settings.x_fetch_interval_hours * 2,
        )
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="x_posts.html",
        context={
            "posts": list_x_posts(
                request,
                account_id=selected_account,
                screening_status=screening_status,
                classification=None,
                limit=200,
                post_id=post_id,
            ),
            "accounts": list_x_accounts(request),
            "selected_account_id": selected_account,
            "selected_status": screening_status,
            "collection": collection,
            "llm_enabled": settings.llm_enabled,
            "llm_configured": settings.llm_configured,
        },
    )


@web_router.get("/x/accounts", response_class=HTMLResponse)
def x_accounts_page(request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="x_accounts.html",
        context={"accounts": list_x_accounts(request)},
    )


@web_router.get("/status", response_class=HTMLResponse)
def status_page(request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request=request, name="status.html",
        context={"health": health(request), "recovery_enabled": True},
    )
