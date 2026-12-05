"""Preview and submit explicitly bounded historical analysis recovery."""

from typing import Any, Self

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from .api import _session
from .recovery_models import AnalysisRecoveryBatch
from .services.analysis_recovery import (
    RecoveryConflictError,
    RecoveryMode,
    analyzer_available,
    preview_analysis_recovery,
    recovery_batch_payload,
)
from .services.coordinator import PipelineBusyError

router = APIRouter(prefix="/api/v1/analysis-recovery")


class RecoverySelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: int = Field(gt=0)
    expected_evidence_version: int = Field(ge=0)


class RecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selections: list[RecoverySelection] | None = Field(default=None, min_length=1, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=64)
    max_events: int = Field(default=20, ge=1, le=100)
    mode: RecoveryMode = "failed"

    @model_validator(mode="after")
    def require_selection_for_reviewed_modes(self) -> Self:
        if self.selections is None and self.mode != "recent_pending":
            raise ValueError("请选择预览中的事件")
        return self


def _error(exc: ValueError | LookupError) -> HTTPException:
    status = 409 if isinstance(exc, RecoveryConflictError) else (
        404 if isinstance(exc, LookupError) else 400
    )
    return HTTPException(status_code=status, detail=str(exc))


@router.get("/preview")
def recovery_preview(
    request: Request, limit: int = Query(20, ge=1, le=100), mode: RecoveryMode = "failed",
) -> dict[str, Any]:
    with _session(request) as session:
        result = preview_analysis_recovery(session, limit=limit, mode=mode)
    configured = analyzer_available(request.app.state.coordinator.analyzer)
    return {**result, "model_configured": configured}


@router.post("/batches", status_code=202)
def create_recovery(request: Request, payload: RecoveryRequest) -> dict[str, Any]:
    try:
        return request.app.state.coordinator.submit_analysis_recovery(
            [item.model_dump() for item in payload.selections] if payload.selections else None,
            idempotency_key=payload.idempotency_key, max_events=payload.max_events,
            mode=payload.mode,
        )
    except (ValueError, LookupError) as exc:
        raise _error(exc) from exc
    except PipelineBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/batches")
def list_recoveries(request: Request, limit: int = Query(10, ge=1, le=20)) -> dict[str, Any]:
    with _session(request) as session:
        rows = session.scalars(select(AnalysisRecoveryBatch).order_by(
            AnalysisRecoveryBatch.id.desc(),
        ).limit(limit))
        return {"items": [recovery_batch_payload(session, row) for row in rows]}


@router.get("/batches/{batch_id}")
def get_recovery(request: Request, batch_id: int) -> dict[str, Any]:
    with _session(request) as session:
        row = session.get(AnalysisRecoveryBatch, batch_id)
        if row is None:
            raise HTTPException(status_code=404, detail="恢复批次不存在")
        return recovery_batch_payload(session, row)


@router.post("/batches/{batch_id}/resume", status_code=202)
def resume_recovery(request: Request, batch_id: int) -> dict[str, Any]:
    try:
        return request.app.state.coordinator.resume_analysis_recovery(batch_id)
    except (ValueError, LookupError) as exc:
        raise _error(exc) from exc
    except PipelineBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
