from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from trade_news_analysis.budget_models import LLMBudgetReservation
from trade_news_analysis.config import Settings
from trade_news_analysis.models import Event, EventSecurityImpact, Security
from trade_news_analysis.services import llm_budget, llm_gateway
from trade_news_analysis.services.analysis import EventAnalyzer, EventPayload
from trade_news_analysis.services.llm_budget import (
    LLMBudget,
    LLMBudgetExceeded,
    LLMBudgetUnavailable,
)

from .test_analysis import VALID_EVENT_PAYLOAD, VALID_IMPACT_PAYLOAD, add_pending_event

# Public GET /api/v1/models/z-ai/glm-5.3-flash/endpoints, checked 2026-11-03.
PUBLIC_ENDPOINT: dict[str, Any] = {
    "status": 0,
    "tag": "wafer/us",
    "context_length": 1048576,
    "max_completion_tokens": 131072,
    "max_prompt_tokens": None,
    "pricing": {
        "prompt": "0.000000044", "completion": "0.0000002",
        "input_cache_read": "0.000000043", "discount": 0,
    },
    "supported_parameters": [
        "reasoning", "include_reasoning", "temperature", "top_p", "top_k", "min_p",
        "presence_penalty", "repetition_penalty", "stop", "seed", "max_tokens", "logit_bias",
        "response_format", "structured_outputs", "tools", "tool_choice", "logprobs",
        "top_logprobs", "reasoning_effort",
    ],
}


@pytest.fixture
def configured(settings: Settings, session: Session) -> Settings:
    return settings.model_copy(update={"llm_api_key": SecretStr("test-key"), "llm_enabled": True})


def _metadata(
    monkeypatch: pytest.MonkeyPatch, endpoints: list[dict[str, Any]] | None = None,
    *, model: str = "z-ai/glm-5.3-flash",
) -> Mock:
    response = httpx.Response(
        200, request=httpx.Request("GET", "https://openrouter.ai/api/v1/models/test/endpoints"),
        json={"data": {"id": model, "endpoints": (
            [copy.deepcopy(PUBLIC_ENDPOINT)] if endpoints is None else endpoints
        )}},
    )
    get = Mock(return_value=response)
    monkeypatch.setattr(llm_gateway.httpx, "get", get)
    return get


def _client(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response],
) -> Mock:
    def factory(**kwargs: Any) -> OpenAI:
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    client = Mock(side_effect=factory)
    monkeypatch.setattr(llm_gateway, "OpenAI", client)
    return client


def _response(
    request: httpx.Request, *, content: str = "{}", cost: Any = 0.002,
    identity: str = "gen-test", include_usage: bool = True,
) -> httpx.Response:
    body: dict[str, Any] = {
        "id": identity, "object": "chat.completion", "created": 0,
        "model": "z-ai/glm-5.3-flash",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    }
    if include_usage:
        body["usage"] = {"prompt_tokens": 5, "completion_tokens": 2,
                         "total_tokens": 7, "cost": cost}
    return httpx.Response(200, request=request, json=body)


def test_public_endpoint_reserves_full_native_capacities(configured: Settings,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    get = _metadata(monkeypatch)
    quote = llm_gateway._load_quote(configured)
    assert quote.provider_tag == "wafer/us"
    assert quote.input_price == Decimal("0.000000044")
    assert quote.output_price == Decimal("0.0000002")
    assert quote.context_length == 1048576
    assert quote.max_completion_tokens == 131072
    assert quote.reserved_micro_usd == 79587
    assert quote.supports_reasoning
    assert get.call_args.args[0] == (
        "https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints"
    )


def test_quote_rejects_unknown_native_output_limit(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = copy.deepcopy(PUBLIC_ENDPOINT)
    endpoint["max_completion_tokens"] = None
    _metadata(monkeypatch, [endpoint])
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway._load_quote(configured)


def test_quote_pins_leaf_without_reducing_reservation_for_discount(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = copy.deepcopy(PUBLIC_ENDPOINT)
    parent.update(tag="baseten/fp8", context_length=1024)
    child = copy.deepcopy(PUBLIC_ENDPOINT)
    child["tag"] = "baseten/fp8/us"
    child["pricing"]["discount"] = 0.5
    _metadata(monkeypatch, [parent, child])
    quote = llm_gateway._load_quote(configured)
    assert quote.provider_tag == "baseten/fp8/us"
    assert quote.reserved_micro_usd == 79587


@pytest.mark.parametrize("field,value", [
    ("prompt", None), ("prompt", True), ("prompt", "NaN"), ("completion", "-1"),
    ("completion", "Infinity"), ("input_cache_read", "0.000000045"),
    ("input_cache_write", "0.00000001"), ("internal_reasoning", "0.00000001"),
    ("request", "0.001"), ("web_search", "0.001"), ("unknown_charge", "0.001"),
    ("overrides", [{"min_prompt_tokens": 1, "prompt": "0.01"}]), ("discount", "1.01"),
])
def test_unbounded_pricing_never_reaches_paid_transport(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, field: str, value: Any,
) -> None:
    endpoint = copy.deepcopy(PUBLIC_ENDPOINT)
    endpoint["pricing"][field] = value
    _metadata(monkeypatch, [endpoint])
    client = Mock()
    monkeypatch.setattr(llm_gateway, "OpenAI", client)
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway.complete(configured, "system", "prompt", purpose="test")
    client.assert_not_called()
    assert LLMBudget(configured).snapshot()["pending_requests"] == 0


@pytest.mark.parametrize("field,value", [
    ("context_length", None), ("context_length", 0), ("context_length", True),
    ("max_completion_tokens", 0), ("max_completion_tokens", False),
    ("max_completion_tokens", -1), ("status", -2), ("status", False),
    ("supported_parameters", ["temperature"]),
])
def test_invalid_endpoint_capacity_or_parameters_are_rejected(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, field: str, value: Any,
) -> None:
    endpoint = copy.deepcopy(PUBLIC_ENDPOINT)
    endpoint[field] = value
    _metadata(monkeypatch, [endpoint])
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway._load_quote(configured)


def test_duplicate_provider_tag_cannot_hide_a_larger_capacity(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    larger = copy.deepcopy(PUBLIC_ENDPOINT)
    larger["context_length"] *= 2
    _metadata(monkeypatch, [copy.deepcopy(PUBLIC_ENDPOINT), larger])
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway._load_quote(configured)


@pytest.mark.parametrize("model", [
    "openrouter/auto", "openrouter/auto-beta", "openrouter/free",
    "~z-ai/glm-flash-latest", "@preset/example", "z-ai/glm-5.3-flash:nitro",
])
def test_dynamic_routes_are_rejected_before_metadata_lookup(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, model: str,
) -> None:
    get = _metadata(monkeypatch)
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway._load_quote(configured.model_copy(update={"llm_model": model}))
    get.assert_not_called()


def test_alias_metadata_cannot_supply_a_quote_for_a_different_model(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata(monkeypatch, model="z-ai/a-different-model")
    with pytest.raises(LLMBudgetUnavailable):
        llm_gateway._load_quote(configured)


@pytest.mark.parametrize("reasoning_supported", [True, False])
def test_gateway_reserves_before_transport_and_settles_actual_cost(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, reasoning_supported: bool,
) -> None:
    endpoint = copy.deepcopy(PUBLIC_ENDPOINT)
    if not reasoning_supported:
        endpoint["supported_parameters"].remove("reasoning")
    _metadata(monkeypatch, [endpoint])
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        snapshot = LLMBudget(configured).snapshot()
        assert snapshot["reserved_micro_usd"] == 79587
        assert snapshot["spent_micro_usd"] == 0
        requests.append(request)
        return _response(request)

    client = _client(monkeypatch, respond)
    assert llm_gateway.complete(configured, "system", "prompt", purpose="test") == "{}"
    assert client.call_args.kwargs["max_retries"] == 0
    payload = json.loads(requests[0].content)
    assert payload["provider"] == {
        "only": ["wafer/us"], "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 0.044, "completion": 0.2, "request": 0},
    }
    assert payload["max_tokens"] == 4096 and payload["temperature"] == 0
    assert payload["plugins"] == []
    if reasoning_supported:
        assert payload["reasoning"] == {"enabled": False}
    else:
        assert "reasoning" not in payload
    snapshot = LLMBudget(configured).snapshot()
    assert snapshot["spent_micro_usd"] == 2000
    assert snapshot["reserved_micro_usd"] == 0


def test_insufficient_budget_blocks_before_creating_client(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata(monkeypatch)
    client = Mock()
    monkeypatch.setattr(llm_gateway, "OpenAI", client)
    configured = configured.model_copy(update={"llm_daily_budget_usd": Decimal("0.07")})
    with pytest.raises(LLMBudgetExceeded):
        llm_gateway.complete(configured, "system", "prompt", purpose="test")
    client.assert_not_called()


def test_paused_model_does_not_read_metadata_or_create_client(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    get = _metadata(monkeypatch)
    client = Mock()
    monkeypatch.setattr(llm_gateway, "OpenAI", client)
    with pytest.raises(RuntimeError, match="暂停"):
        llm_gateway.complete(configured.model_copy(update={"llm_enabled": False}),
                             "system", "prompt", purpose="test")
    get.assert_not_called()
    client.assert_not_called()


@pytest.mark.parametrize("cost", [None, -1, True, "NaN", "Infinity", "missing_usage"])
def test_unconfirmed_cost_keeps_reservation_and_blocks_next_call(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, cost: Any,
) -> None:
    _metadata(monkeypatch)
    client = _client(monkeypatch, lambda request: _response(
        request, cost=cost, include_usage=cost != "missing_usage",
    ))
    for _ in range(2):
        with pytest.raises(LLMBudgetUnavailable):
            llm_gateway.complete(configured, "system", "prompt", purpose="test")
    assert client.call_count == 1
    snapshot = LLMBudget(configured).snapshot()
    assert snapshot["uncertain_requests"] == 1
    assert snapshot["reserved_micro_usd"] == 79587


def test_timeout_does_not_retry_or_refund_an_unknown_bill(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata(monkeypatch)
    requests: list[httpx.Request] = []

    def timeout(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ReadTimeout("simulated timeout", request=request)

    _client(monkeypatch, timeout)
    for _ in range(2):
        with pytest.raises(LLMBudgetUnavailable):
            llm_gateway.complete(configured, "system", "prompt", purpose="test")
    assert len(requests) == 1
    assert LLMBudget(configured).snapshot()["uncertain_requests"] == 1


def test_actual_overrun_is_recorded_and_blocks_further_calls(
    configured: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata(monkeypatch)
    client = _client(monkeypatch, lambda request: _response(request, cost=0.1))
    for _ in range(2):
        with pytest.raises(LLMBudgetUnavailable):
            llm_gateway.complete(configured, "system", "prompt", purpose="test")
    assert client.call_count == 1
    snapshot = LLMBudget(configured).snapshot()
    assert snapshot["spent_micro_usd"] == 100000
    assert snapshot["overrun_requests"] == 1


@pytest.mark.parametrize("limit", ["1", "0.08"])
def test_json_repair_is_separately_reserved_and_both_attempts_are_accounted(
    configured: Settings, monkeypatch: pytest.MonkeyPatch, limit: str,
) -> None:
    configured = configured.model_copy(update={"llm_daily_budget_usd": Decimal(limit)})
    _metadata(monkeypatch)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(
            request,
            content="invalid JSON" if len(requests) == 1 else json.dumps(VALID_EVENT_PAYLOAD),
            cost=0.01, identity=f"gen-test-{len(requests)}",
        )

    _client(monkeypatch, respond)
    analyzer = EventAnalyzer(configured)
    if limit == "1":
        result, _ = analyzer._validated_completion("prompt", EventPayload)
        assert result.canonical_title == VALID_EVENT_PAYLOAD["canonical_title"]
        assert len(requests) == 2
        assert LLMBudget(configured).snapshot()["spent_micro_usd"] == 20000
    else:
        with pytest.raises(LLMBudgetExceeded):
            analyzer._validated_completion("prompt", EventPayload)
        assert len(requests) == 1
        assert LLMBudget(configured).snapshot()["spent_micro_usd"] == 10000


def _two_company_discovery() -> dict[str, Any]:
    payload: dict[str, Any] = copy.deepcopy(VALID_EVENT_PAYLOAD)
    payload["candidates"][1].update({
        "name": "Microsoft Corporation", "symbol": "MSFT",
        "supply_chain_role": "提供配套企业软件服务",
    })
    return payload


def _assert_committed_reservation_and_no_business_write_lock(session: Session) -> str:
    with Session(session.get_bind()) as observer:
        # A separate connection must be able to obtain the SQLite writer lock
        # while the business session holds dirty event attributes before HTTP.
        observer.connection().exec_driver_sql("BEGIN IMMEDIATE")
        reservation = observer.scalars(select(LLMBudgetReservation).where(
            LLMBudgetReservation.status == "reserved",
        )).one()
        assert reservation.reserved_micro_usd == 79587
        purpose = reservation.purpose
        observer.rollback()
    return purpose


def test_event_analysis_with_repair_and_two_companies_uses_committed_budget(
    configured: Settings, session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = add_pending_event(session)
    _metadata(monkeypatch)
    requests: list[httpx.Request] = []
    purposes: list[str] = []
    outputs = [
        "invalid JSON", json.dumps(_two_company_discovery()),
        json.dumps(VALID_IMPACT_PAYLOAD), json.dumps(VALID_IMPACT_PAYLOAD),
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        purposes.append(_assert_committed_reservation_and_no_business_write_lock(session))
        snapshot = LLMBudget(configured).snapshot()
        assert snapshot["spent_micro_usd"] == len(requests) * 2000
        assert snapshot["pending_requests"] == 1
        requests.append(request)
        return _response(request, content=outputs[len(requests) - 1],
                         identity=f"gen-event-{len(requests)}")

    _client(monkeypatch, respond)
    result = EventAnalyzer(configured).analyze_event(session, event)

    assert result.status == "complete", result.error
    assert len(requests) == 4
    assert purposes == [
        "event_discovery", "event_discovery_repair", "impact_analysis", "impact_analysis",
    ]
    impacts = session.scalars(select(EventSecurityImpact).where(
        EventSecurityImpact.event_id == event.id, EventSecurityImpact.is_current.is_(True),
    )).all()
    assert len(impacts) == 2 and all(impact.status == "complete" for impact in impacts)
    assert set(session.scalars(select(Security.symbol).where(
        Security.id.in_([impact.security_id for impact in impacts]),
    ))) == {"AAPL", "MSFT"}
    assert " / AAPL" in json.loads(requests[2].content)["messages"][-1]["content"]
    assert " / MSFT" in json.loads(requests[3].content)["messages"][-1]["content"]
    snapshot = LLMBudget(configured).snapshot()
    assert snapshot["spent_micro_usd"] == 8000
    assert snapshot["reserved_micro_usd"] == 0
    assert snapshot["pending_requests"] == 0
    with Session(session.get_bind()) as observer:
        rows = observer.scalars(select(LLMBudgetReservation)).all()
        assert len(rows) == 4
        assert all(row.status == "settled" and row.actual_micro_usd == 2000 for row in rows)


def test_event_budget_checkpoint_resumes_only_remaining_company_next_day(
    configured: Settings, session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured = configured.model_copy(update={"llm_daily_budget_usd": Decimal("0.13")})
    now = datetime(2026, 11, 3, 4, tzinfo=UTC)
    monkeypatch.setattr(llm_budget, "utc_now", lambda: now)
    event = add_pending_event(session, published_at=now)
    _metadata(monkeypatch)
    requests: list[httpx.Request] = []
    purposes: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        purposes.append(_assert_committed_reservation_and_no_business_write_lock(session))
        requests.append(request)
        payload = _two_company_discovery() if len(requests) == 1 else VALID_IMPACT_PAYLOAD
        return _response(request, content=json.dumps(payload), cost=0.03,
                         identity=f"gen-resume-{len(requests)}")

    _client(monkeypatch, respond)
    with pytest.raises(LLMBudgetExceeded):
        EventAnalyzer(configured).analyze_event(session, event)

    assert len(requests) == 2
    assert purposes == ["event_discovery", "impact_analysis"]
    snapshot = LLMBudget(configured).snapshot()
    assert snapshot["spent_micro_usd"] == 60000
    assert snapshot["remaining_micro_usd"] == 70000
    assert snapshot["pending_requests"] == 0
    event_id = event.id
    with Session(session.get_bind()) as observer:
        persisted = observer.get(Event, event_id)
        assert persisted is not None and persisted.status == "pending"
        checkpoint = json.loads(persisted.raw_response or "{}")["_budget_checkpoint"]
        assert len(checkpoint["impacts"]) == 1
        assert json.loads(checkpoint["discovery_response"])["candidates"][1]["symbol"] == "MSFT"
        assert observer.scalars(select(EventSecurityImpact).where(
            EventSecurityImpact.event_id == event_id,
        )).all() == []

    now += timedelta(days=1)
    # A fresh business session and analyzer exercise the persisted resume path.
    with Session(session.get_bind()) as resumed:
        persisted = resumed.get(Event, event_id)
        assert persisted is not None
        result = EventAnalyzer(configured).analyze_event(resumed, persisted)
        assert result.status == "complete", result.error
        assert "_budget_checkpoint" not in json.loads(result.raw_response or "{}")
        impacts = resumed.scalars(select(EventSecurityImpact).where(
            EventSecurityImpact.event_id == event_id, EventSecurityImpact.is_current.is_(True),
        )).all()
        assert len(impacts) == 2 and all(impact.status == "complete" for impact in impacts)

    assert len(requests) == 3
    assert purposes == ["event_discovery", "impact_analysis", "impact_analysis"]
    assert " / MSFT" in json.loads(requests[-1].content)["messages"][-1]["content"]
    assert LLMBudget(configured).snapshot()["spent_micro_usd"] == 30000
    with Session(session.get_bind()) as observer:
        rows = observer.scalars(select(LLMBudgetReservation)).all()
        assert len(rows) == 3 and sum(row.actual_micro_usd or 0 for row in rows) == 90000
        assert {row.request_day for row in rows} == {"2026-11-03", "2026-11-04"}
