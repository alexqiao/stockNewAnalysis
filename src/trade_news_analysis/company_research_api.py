"""Company research profiles and local, append-only evidence observations."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from .api import _require_watchlisted_security
from .models import Security
from .services.company_research import (
    CompanyProfileConflict,
    CompanyProfileInput,
    capture_company_research,
    read_company_research,
    save_company_profile,
)
from .services.market_research import get_market_research
from .services.pe_analysis import analysis_response

router = APIRouter(prefix="/api/v1/research/securities")


class CompanyProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=0)
    profile: CompanyProfileInput


def _inputs(session: Session, security: Security) -> dict[str, Any]:
    market = get_market_research(session, security.id)
    pe = analysis_response(security, security.pe_analysis_profile, market_data=market)
    return {"market": market, "pe": pe}


@router.get("/{security_id}/company")
def get_company_research(security_id: int, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        security = session.get(Security, security_id)
        if security is None:
            raise HTTPException(404, "证券不存在")
        return read_company_research(session, security, **_inputs(session, security))


@router.put("/{security_id}/company")
def update_company_research(
    security_id: int, payload: CompanyProfileUpdate, request: Request,
) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        security = _require_watchlisted_security(session, security_id)
        try:
            save_company_profile(
                session, security, payload=payload.profile,
                expected_revision=payload.expected_revision,
            )
        except CompanyProfileConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        inputs = _inputs(session, security)
        capture_company_research(session, security, **inputs)
        session.commit()
        result = read_company_research(session, security, **inputs)
        return {**result, "message": "研究档案已保存，已按现有财务证据复核条件。"}


@router.post("/{security_id}/company/observations")
def record_company_observation(security_id: int, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        security = _require_watchlisted_security(session, security_id)
        inputs = _inputs(session, security)
        try:
            capture_company_research(session, security, **inputs)
        except CompanyProfileConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        session.commit()
        return {**read_company_research(session, security, **inputs),
                "message": "当前经营观察已保存；相同证据不会重复生成记录。"}
