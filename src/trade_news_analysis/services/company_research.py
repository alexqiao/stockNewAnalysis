"""Persistent company research built from existing, point-in-time financial facts."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from ..company_research_models import (
    CompanyProfileRevision,
    CompanyResearchProfile,
    CompanyResearchSnapshot,
)
from ..models import Security, utc_now
from ..research_data_models import ResearchFinancialFact
from .company_financials import build_fundamentals, latest_period, utc

RULE_VERSION = "company-fundamentals-v2"
MetricKey = Literal["revenue", "net_income", "operating_cash_flow", "diluted_shares"]


class CompanyCheckpointInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    metric: MetricKey
    period: Literal["quarter", "annual"]
    measure: Literal["value", "yoy_pct"]
    operator: Literal["gte", "lte"]
    threshold: float = Field(allow_inf_nan=False)
    unit: str = Field(default="", max_length=40)
    rationale: str = Field(default="", max_length=1000)


class CompanyProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    holding_reason: str = Field(default="", max_length=5000)
    investment_horizon: str = Field(default="", max_length=200)
    key_assumptions: list[str] = Field(default_factory=list, max_length=20)
    falsifiers: list[str] = Field(default_factory=list, max_length=20)
    valuation_method: Literal["unset", "pe", "dcf", "ev_sales", "nav", "other"] = "unset"
    valuation_assumptions: str = Field(default="", max_length=5000)
    asset_kind: Literal["auto", "company", "fund"] = "auto"
    checkpoints: list[CompanyCheckpointInput] = Field(default_factory=list, max_length=20)

    @field_validator("key_assumptions", "falsifiers")
    @classmethod
    def clean_lines(cls, values: list[str]) -> list[str]:
        if any(len(value) > 1500 for value in values):
            raise ValueError("每条假设或反证最多 1500 字")
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class CompanyProfileConflict(ValueError):
    """A user edited the company profile after this editor was opened."""


def _profile(revisions: list[CompanyProfileRevision]) -> dict[str, Any]:
    latest = revisions[0] if revisions else None
    payload = CompanyProfileInput.model_validate(latest.payload if latest else {}).model_dump()
    return {"revision": latest.revision if latest else 0, "payload": payload,
            "status": "recorded" if latest else "unfilled",
            "holding_reason_status": "recorded" if payload["holding_reason"] else "not_recorded",
            "history": [{"revision": row.revision, "recorded_at": utc(row.recorded_at).isoformat(),
                         "payload": row.payload} for row in revisions]}


def _fund(security: Security, profile: Mapping[str, Any]) -> bool:
    kind = profile.get("asset_kind")
    if kind != "auto":
        return kind == "fund"
    metadata = security.provider_data or {}
    if metadata.get("research_asset"):
        return True
    types = [metadata.get(key) for key in (
        "quoteType", "quote_type", "asset_type", "security_type", "instrument_type",
    )]
    return any(str(value).upper() in {"ETF", "ETN", "FUND", "MUTUALFUND"} for value in types) or (
        bool(re.search(r"\b(?:ETF|ETN)\b|交易所交易基金|指数基金", security.name, re.IGNORECASE))
    )


def _thesis(profile: Mapping[str, Any], fundamentals: Mapping[str, Any]) -> dict[str, Any]:
    results = []
    metrics = {item["key"]: item for item in fundamentals["metrics"]}
    for item in profile["checkpoints"]:
        metric = metrics.get(item["metric"])
        period = metric[item["period"]] if metric else None
        latest = period["latest"] if period else None
        result = {**item, "status": "unknown", "actual": None, "value": None,
                  "actual_unit": None, "period_start": None, "period_end": None,
                  "evidence": latest, "note": "缺少可比财务事实"}
        if latest:
            result.update(period_start=latest["period_start"], period_end=latest["period_end"],
                          actual_unit="%" if item["measure"] == "yoy_pct" else latest["unit"])
        ambiguous = period and period.get("alternatives")
        if latest and not ambiguous:
            actual = latest["value"] if item["measure"] == "value" else (
                ((period or {}).get("yoy") or {}).get("change_pct")
            )
            unit_matches = item["measure"] == "yoy_pct" or (
                bool(item["unit"]) and item["unit"] == latest["unit"]
            )
            if actual is not None and unit_matches:
                met = actual >= item["threshold"] if item["operator"] == "gte" else (
                    actual <= item["threshold"]
                )
                result.update(status="met" if met else "breached", actual=actual, value=actual,
                              note="仅核对此项用户条件，不代表整体投资逻辑已获证明")
            elif not unit_matches:
                result["note"] = "数值阈值需注明与财务事实一致的单位"
            else:
                result["note"] = "缺少同口径同比或基期非正，不能用增长率核验此条件"
        results.append(result)
    if any(item["status"] == "breached" for item in results):
        status, note = "review_required", "至少一项用户条件被实际财务事实触发，需复核持有逻辑。"
    elif results and all(item["status"] == "met" for item in results):
        status = "conditions_met"
        note = "在所列已披露期间，已登记的量化条件均满足；不代表今日或未来的经营状况、"
        note += "回报或整体投资逻辑已获证明。"
    elif results:
        status, note = "insufficient_data", "部分用户条件缺少可比依据，保留已核对结果。"
    elif profile["holding_reason"] or profile["key_assumptions"] or profile["falsifiers"]:
        status = "qualitative_only"
        note = "已记录定性持有逻辑；系统不把自由文本自动判为成立或失效。"
    else:
        status, note = "not_recorded", "用户尚未填写持有理由；下方经营观察是系统研究提示。"
    return {"status": status, "note": note, "checkpoints": results}


def _valuation(
    profile: Mapping[str, Any], fundamentals: Mapping[str, Any],
    pe: Mapping[str, Any] | None, market: Mapping[str, Any] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "method": profile["valuation_method"], "method_source": "company_profile",
        "assumptions": profile["valuation_assumptions"], "status": "needs_method",
        "note": "尚未登记适用的估值方法和假设；不从新闻分数推导合理价格。",
        "pe": None, "quote": (market or {}).get("quote"),
    }
    if fundamentals["status"] == "not_applicable":
        return {**result, "status": "not_applicable", "suggested_method": "nav",
                "note": "基金不套用公司 PE；需按底层资产、净值、费用与跟踪目标另行判断。"}
    net = next(row for row in fundamentals["metrics"] if row["key"] == "net_income")
    period = latest_period(net)
    if period.get("alternatives"):
        return {**result, "status": "needs_data" if profile["valuation_method"] in {
            "unset", "pe"} else "scenario_only",
                "note": "同期间净利润存在不同口径数值，需确认归属与定义后再判断估值适用性；"
                        "当前不据其中一个数值推断盈亏方向，也不生成 PE 区间。"}
    earnings = period["latest"]
    if earnings and earnings["value"] <= 0:
        return {**result, "status": "not_applicable" if profile["valuation_method"] in {
            "unset", "pe"} else "scenario_only",
                "note": "最近可见期间净利润非正，不能强制套用 PE；需单独论证现金流、"
                        "收入估值或扭亏路径，现有资料不足以生成可靠目标价。"}
    if profile["valuation_method"] not in {"unset", "pe"}:
        return {**result, "status": "scenario_only",
                "note": "已记录估值方法与假设；未提供该方法的完整计算依据，不编造估值区间。"}
    if pe:
        result.update(method="pe", method_source=("company_profile" if
                      profile["valuation_method"] == "pe" else "existing_pe_profile"),
                      status=pe.get("status", "needs_data"), pe=dict(pe),
                      note=_pe_note(pe))
    return result


def _pe_note(pe: Mapping[str, Any]) -> str:
    valuation = pe.get("valuation") or {}
    low, high, price = (valuation.get(key) for key in ("price_low", "price_high", "current_price"))
    if valuation.get("status") in {"below_range", "within_range", "above_range"} and all(
        isinstance(value, int | float) and not isinstance(value, bool)
        for value in (low, high, price)
    ):
        currency = (pe.get("security") or {}).get("currency") or "原币"
        return (f"按 {valuation.get('year')} 年盈利与 PE 假设，情景价格区间为 "
                f"{low:,.2f}–{high:,.2f} {currency}，当前比较价 {price:,.2f} {currency}："
                f"{valuation.get('label', '相对所设区间比较')}。此结论仅相对所填增长与倍数假设，"
                "需结合下方报价日期与来源复核，不等于绝对价值或保证回报。")
    status = pe.get("status")
    if status == "needs_input":
        return "已有财务基础，但未来年度的收入或净利润增长假设尚未填写完整，暂不生成估值区间。"
    if status == "not_applicable":
        return "预测 EPS 非正，PE 情景不适用；需单独检验现金流或扭亏假设，不能据此给出目标价。"
    reasons = [str(note) for note in pe.get("warnings", []) if str(note).startswith((
        "缺少有效基础数据", "基准财年", "请填写", "预测 EPS",
    ))]
    return "暂无法完成 PE 估值：" + ("；".join(reasons) if reasons else
        "缺少可核对的年度盈利、倍数假设或有效比较价") + "。"


def _material(value: Any) -> Any:
    ignored = {"as_of", "observed_at", "fetched_at", "created_at", "updated_at", "recorded_at",
               "fact_id", "revisions_count", "source_fetched_at", "source_attempted_at",
               "manual_price_updated_at"}
    if isinstance(value, Mapping):
        return {key: _material(item) for key, item in value.items() if key not in ignored}
    if isinstance(value, list):
        return [_material(item) for item in value]
    return value


def _input_hash(research: Mapping[str, Any]) -> str:
    pe = research["valuation"].get("pe") or {}
    # Quote drift updates the screen, but cannot create new company evidence by itself.
    basis = {"rule_version": RULE_VERSION, "security_id": research["security_id"],
             "profile": research["profile"]["payload"],
             "fundamentals": research["fundamentals"],
             "valuation_basis": {key: pe.get(key) for key in (
                 "assumptions", "effective_inputs", "source",
             )}}
    inputs = basis["valuation_basis"].get("effective_inputs")
    if isinstance(inputs, Mapping):
        basis["valuation_basis"]["effective_inputs"] = {
            key: value for key, value in inputs.items() if key != "price"
        }
    # The provider source may include quote and fetch metadata; only financial basis matters.
    basis["valuation_basis"].pop("source", None)
    return hashlib.sha256(json.dumps(_material(basis), ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def _changes(
    research: Mapping[str, Any], previous: CompanyResearchSnapshot | None,
) -> dict[str, Any]:
    if previous is None:
        return {"status": "first_observation", "previous_snapshot_id": None,
                "items": ["首次公司经营观察，尚无历史快照可比较"]}
    if previous.input_hash == research["input_hash"]:
        return {"status": "unchanged", "previous_snapshot_id": previous.id,
                "items": ["实质财务事实和用户假设未变，沿用上次证据状态"]}
    items = []
    old = previous.payload
    if old.get("profile", {}).get("payload") != research["profile"]["payload"]:
        items.append("用户持有逻辑或量化条件已修订")
    before = {row["key"]: row for row in old.get("fundamentals", {}).get("metrics", [])}
    for row in research["fundamentals"]["metrics"]:
        if _material(row) != _material(before.get(row["key"])):
            items.append(f"{row['label']}的事实、期间或比较依据已变化")
    return {"status": "changed", "previous_snapshot_id": previous.id,
            "items": items or ["估值基础或公司研究规则已变化"]}


def read_company_research_batch(
    session: Session, securities: Sequence[Security], *, now: datetime | None = None,
    market_by_id: Mapping[int, Mapping[str, Any]] | None = None,
    pe_by_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    if not securities:
        return {}
    current = utc(now or utc_now())
    ids = sorted({security.id for security in securities})
    facts: dict[int, list[ResearchFinancialFact]] = defaultdict(list)
    for fact in session.scalars(select(ResearchFinancialFact).where(
        ResearchFinancialFact.security_id.in_(ids), ResearchFinancialFact.available_at <= current,
        ResearchFinancialFact.observed_at <= current,
        ResearchFinancialFact.period_end <= current.date(),
    )):
        facts[fact.security_id].append(fact)
    profile_rows: dict[int, list[CompanyProfileRevision]] = defaultdict(list)
    p = CompanyProfileRevision
    ranks = select(p.id, func.row_number().over(
        partition_by=p.security_id, order_by=p.revision.desc(),
    ).label("rank")).where(p.security_id.in_(ids), p.recorded_at <= current).subquery()
    for row in session.scalars(select(p).join(ranks, ranks.c.id == p.id).where(
        ranks.c.rank <= 10,
    ).order_by(p.revision.desc())):
        profile_rows[row.security_id].append(row)
    snapshots: dict[int, list[CompanyResearchSnapshot]] = defaultdict(list)
    s = CompanyResearchSnapshot
    ranks = select(s.id, func.row_number().over(
        partition_by=s.security_id, order_by=s.id.desc(),
    ).label("rank")).where(s.security_id.in_(ids), s.recorded_at <= current).subquery()
    for snapshot in session.scalars(select(s).join(ranks, ranks.c.id == s.id).where(
        ranks.c.rank <= 5,
    ).order_by(s.id.desc())):
        snapshots[snapshot.security_id].append(snapshot)
    result = {}
    for security in securities:
        profile = _profile(profile_rows[security.id])
        fundamentals = build_fundamentals(
            facts[security.id], fund=_fund(security, profile["payload"]), market=security.market,
        )
        research = {
            "security_id": security.id, "symbol": security.symbol, "rule_version": RULE_VERSION,
            "as_of": current.isoformat(), "profile": profile, "fundamentals": fundamentals,
            "thesis": _thesis(profile["payload"], fundamentals),
            "valuation": _valuation(profile["payload"], fundamentals,
                                    (pe_by_id or {}).get(security.id),
                                    (market_by_id or {}).get(security.id)),
        }
        research["input_hash"] = _input_hash(research)
        prior = snapshots[security.id]
        history = [{"id": item.id, "recorded_at": utc(item.recorded_at).isoformat(),
                    "profile_revision": item.profile_revision, "input_hash": item.input_hash,
                    "status": item.payload.get("fundamentals", {}).get("status"),
                    "summary": item.payload.get("fundamentals", {}).get("summary", ""),
                    "changes": item.payload.get("changes", {}).get("items", []),
                    "thesis_status": item.payload.get("thesis", {}).get("status")}
                   for item in prior]
        periods = (latest_period(metric) for metric in fundamentals["metrics"])
        research["comparison_evidence_at"] = max((
            point["available_at"] for period in periods if period.get("comparison_basis")
            and period[period["comparison_basis"]]["status"] == "available"
            for point in (period["latest"], period[period["comparison_basis"]]["baseline"])
        ), default=None)
        research.update(history=history, latest_snapshot=history[0] if history else None,
                        changes=_changes(research, prior[0] if prior else None))
        result[security.id] = research
    return result


def read_company_research(
    session: Session, security: Security, *, now: datetime | None = None,
    market: Mapping[str, Any] | None = None, pe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return read_company_research_batch(
        session, [security], now=now, market_by_id={security.id: market or {}},
        pe_by_id={security.id: pe or {}},
    )[security.id]


def save_company_profile(
    session: Session, security: Security, payload: CompanyProfileInput | Mapping[str, Any],
    expected_revision: int, *, now: datetime | None = None,
) -> dict[str, Any]:
    if expected_revision < 0:
        raise ValueError("档案版本不能为负数")
    parsed = CompanyProfileInput.model_validate(payload)
    data, current = parsed.model_dump(mode="json"), utc(now or utc_now())
    session.execute(insert(CompanyResearchProfile).values(
        security_id=security.id, revision=0, payload={}, updated_at=current,
    ).on_conflict_do_nothing(index_elements=["security_id"]))
    claimed = session.scalar(update(CompanyResearchProfile).where(
        CompanyResearchProfile.security_id == security.id,
        CompanyResearchProfile.revision == expected_revision,
    ).values(revision=expected_revision).returning(CompanyResearchProfile.security_id))
    if claimed is None:
        raise CompanyProfileConflict("公司档案已被更新，请重新核对；当前草稿应保留")
    profile = session.get(CompanyResearchProfile, security.id, populate_existing=True)
    assert profile is not None
    if CompanyProfileInput.model_validate(profile.payload).model_dump(mode="json") != data:
        profile.revision += 1
        profile.payload, profile.updated_at = data, current
        session.add(CompanyProfileRevision(security_id=security.id, revision=profile.revision,
                                           payload=data, recorded_at=current))
        session.flush()
    revisions = list(session.scalars(select(CompanyProfileRevision).where(
        CompanyProfileRevision.security_id == security.id,
    ).order_by(CompanyProfileRevision.revision.desc()).limit(10)))
    return _profile(revisions)


def capture_company_payload(
    session: Session, security: Security, research: Mapping[str, Any], *,
    now: datetime | None = None,
) -> CompanyResearchSnapshot:
    if research.get("security_id") != security.id or research.get("rule_version") != RULE_VERSION:
        raise ValueError("公司观察必须来自同一证券的当前研究规则")
    incoming_revision = int(research["profile"]["revision"])
    observed_at = datetime.fromisoformat(str(research["as_of"]))
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise ValueError("公司观察时间必须包含时区")
    # Serialize captures in the caller's transaction; views never take this write lock.
    session.execute(update(Security).where(Security.id == security.id).values(id=Security.id))
    head_revision = session.scalar(select(CompanyResearchProfile.revision).where(
        CompanyResearchProfile.security_id == security.id,
    )) or 0
    previous = session.scalar(select(CompanyResearchSnapshot).where(
        CompanyResearchSnapshot.security_id == security.id,
    ).order_by(CompanyResearchSnapshot.id.desc()).limit(1))
    if head_revision > incoming_revision:
        if previous and previous.profile_revision >= head_revision:
            return previous
        raise CompanyProfileConflict("公司档案已更新，需重新读取当前资料后记录观察")
    if incoming_revision > head_revision:
        raise CompanyProfileConflict("公司观察的档案版本与当前记录不一致，请重新读取")
    if previous:
        previous_as_of = previous.payload.get("as_of")
        previous_time = datetime.fromisoformat(str(previous_as_of)) if previous_as_of else (
            previous.recorded_at
        )
        if previous.profile_revision > incoming_revision or utc(previous_time) > utc(observed_at):
            return previous
    current_hash = _input_hash(research)
    if previous and previous.input_hash == current_hash:
        return previous
    payload = {key: value for key, value in research.items()
               if key not in {"history", "latest_snapshot", "changes"}}
    payload["profile"] = {key: value for key, value in payload["profile"].items()
                          if key != "history"}
    payload["input_hash"] = current_hash
    payload["changes"] = _changes(payload, previous)
    snapshot = CompanyResearchSnapshot(
        security_id=security.id, profile_revision=incoming_revision,
        rule_version=RULE_VERSION, input_hash=current_hash,
        payload=json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                      default=_json_default)),
        recorded_at=utc(now or utc_now()),
    )
    session.add(snapshot)
    session.flush()
    return snapshot


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"公司研究包含不支持的值类型：{type(value).__name__}")


def capture_company_research(
    session: Session, security: Security, *, now: datetime | None = None,
    market: Mapping[str, Any] | None = None, pe: Mapping[str, Any] | None = None,
    research: Mapping[str, Any] | None = None,
) -> CompanyResearchSnapshot:
    state = research if research is not None else read_company_research(
        session, security, now=now, market=market, pe=pe,
    )
    return capture_company_payload(session, security, state, now=now)
