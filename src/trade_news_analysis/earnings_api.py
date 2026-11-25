"""Manual order scenario revisions; no external fetch or model invocation."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .services.earnings_bridge import (
    EarningsConflict,
    EarningsScenario,
    get_earnings_scenario,
    save_earnings_scenario,
)

router = APIRouter()


class EarningsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=0)
    expected_evidence_version: int = Field(ge=0)
    expected_input_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    scenario: EarningsScenario


@router.get("/api/v1/research/events/{event_id}/earnings/{security_id}")
def read_earnings(event_id: int, security_id: int, request: Request) -> dict[str, Any]:
    with request.app.state.session_factory() as session:
        try:
            return get_earnings_scenario(session, event_id, security_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc


@router.put("/api/v1/research/events/{event_id}/earnings/{security_id}")
def update_earnings(
    event_id: int, security_id: int, payload: EarningsInput, request: Request,
) -> dict[str, Any]:
    from .services.research_cycle import capture_research_state

    with request.app.state.session_factory() as session:
        try:
            result = save_earnings_scenario(
                session, event_id, security_id, scenario=payload.scenario,
                expected_revision=payload.expected_revision,
                expected_evidence_version=payload.expected_evidence_version,
                expected_input_fingerprint=payload.expected_input_fingerprint,
            )
        except EarningsConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        capture = capture_research_state(
            session, request.app.state.settings, [security_id], reconcile_inputs=False,
        )
        session.commit()
        return {**result, "snapshots": capture["snapshots"],
                "message": "订单情景已保存，已更新相关行动快照。" if capture["snapshots"]
                else "订单情景已保存；当前不在有效自选列表，未新增行动快照。"}
