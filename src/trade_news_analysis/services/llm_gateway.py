"""The only paid model transport; reserve dollars durably before sending a request."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from typing import Any

import httpx
from openai import OpenAI

from ..config import Settings
from .llm_budget import LLMBudget, LLMBudgetUnavailable, dollars_to_micros

OPENROUTER_URL = "https://openrouter.ai/api/v1"
_MODEL_ID = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+(?::free)?\Z")


@dataclass(frozen=True)
class Quote:
    provider_tag: str
    input_price: Decimal
    output_price: Decimal
    context_length: int
    max_completion_tokens: int
    reserved_micro_usd: int
    supports_reasoning: bool


def _price(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("Missing price")
    price = Decimal(str(value))
    if not price.is_finite() or price < 0:
        raise ValueError("Invalid price")
    return price


def _capacity(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("Missing capacity")
    return value


def _endpoint_quote(endpoint: dict[str, Any], tags: set[str]) -> Quote:
    tag = endpoint.get("tag")
    if (not isinstance(tag, str) or not tag or type(endpoint.get("status")) is not int
            or endpoint["status"] != 0):
        raise ValueError("Unavailable endpoint")
    # A parent slug also routes to its children; only a leaf pins one advertised capacity.
    if any(other.startswith(tag + "/") for other in tags):
        raise ValueError("Ambiguous endpoint")
    pricing = endpoint["pricing"]
    prompt, completion = _price(pricing["prompt"]), _price(pricing["completion"])
    for name, value in pricing.items():
        if name in {"prompt", "completion"}:
            continue
        if name == "input_cache_read":
            if _price(value) > prompt:
                raise ValueError("Unbounded cache price")
        elif name == "discount":
            if _price(value) > 1:
                raise ValueError("Invalid discount")
        elif name == "overrides":
            if value:
                raise ValueError("Conditional pricing is unsupported")
        elif _price(value) != 0:
            raise ValueError("Additional billing is unsupported")
    context = _capacity(endpoint["context_length"])
    output = _capacity(endpoint["max_completion_tokens"])
    parameters = endpoint.get("supported_parameters", [])
    if not isinstance(parameters, list) or not {"max_tokens", "temperature"} <= set(parameters):
        raise ValueError("Required limits are unsupported")
    # Reserve the advertised native capacities, not a guessed prompt-token count or
    # just the requested output limit (providers differ in reasoning-token handling).
    reserve = (context * prompt + output * completion) * Decimal("1.10")
    return Quote(tag, prompt, completion, context, output, dollars_to_micros(reserve),
                 "reasoning" in parameters)


def _load_quote(settings: Settings) -> Quote:
    model = settings.llm_model
    if (settings.llm_base_url.rstrip("/") != OPENROUTER_URL
            or not _MODEL_ID.fullmatch(model) or model.startswith("openrouter/")):
        raise LLMBudgetUnavailable("预算保护：只允许可核实价格和容量的固定 OpenRouter 模型")
    try:
        response = httpx.get(f"{OPENROUTER_URL}/models/{model}/endpoints",
                             timeout=settings.request_timeout_seconds,
                             follow_redirects=False)
        response.raise_for_status()
        data = response.json()["data"]
        if data["id"] != model:
            raise ValueError("Model alias cannot be budgeted")
        endpoints = data["endpoints"]
        if not isinstance(endpoints, list) or not all(isinstance(item, dict) for item in endpoints):
            raise ValueError("Invalid endpoints")
        tags = {item["tag"] for item in endpoints if isinstance(item.get("tag"), str)}
        quotes = []
        for endpoint in endpoints:
            try:
                if sum(item.get("tag") == endpoint.get("tag") for item in endpoints) != 1:
                    continue
                quote = _endpoint_quote(endpoint, tags)
                if settings.llm_thinking == "enabled" and not quote.supports_reasoning:
                    continue
                quotes.append(quote)
            except (KeyError, TypeError, ValueError, DecimalException):
                continue
        if not quotes:
            raise ValueError("No bounded endpoint")
        return min(quotes, key=lambda item: (item.reserved_micro_usd, item.provider_tag))
    except (httpx.HTTPError, KeyError, TypeError, ValueError, DecimalException):
        raise LLMBudgetUnavailable("预算保护：无法确认模型价格和容量，已停止模型调用") from None


def complete(
    settings: Settings, system: str, prompt: str, *, purpose: str,
    on_send: Callable[[], None] | None = None,
) -> str:
    if not settings.llm_enabled:
        raise RuntimeError("模型调用已暂停：LLM_ENABLED=false")
    if not settings.llm_configured or not settings.llm_api_key:
        raise RuntimeError("LLM未配置：请设置 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL")
    quote = _load_quote(settings)
    budget = LLMBudget(settings)
    reservation = budget.reserve(quote.reserved_micro_usd, model=settings.llm_model,
                                 purpose=purpose)
    extra_body: dict[str, Any] = {
        "provider": {
            "only": [quote.provider_tag], "allow_fallbacks": False, "require_parameters": True,
            "max_price": {"prompt": float(quote.input_price * 1_000_000),
                          "completion": float(quote.output_price * 1_000_000), "request": 0},
        },
        "plugins": [],
    }
    if quote.supports_reasoning:
        extra_body["reasoning"] = {"enabled": settings.llm_thinking == "enabled"}
    try:
        with OpenAI(api_key=settings.llm_api_key.get_secret_value(),
                    base_url=OPENROUTER_URL, timeout=settings.request_timeout_seconds,
                    max_retries=0) as client:
            if on_send:
                on_send()
            response = client.chat.completions.create(
                model=settings.llm_model, temperature=0, extra_body=extra_body,
                max_tokens=min(settings.llm_max_output_tokens, quote.max_completion_tokens),
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
            )
    except Exception:
        budget.mark_uncertain(reservation)
        raise LLMBudgetUnavailable("模型请求费用未确认，已保留预留额度并暂停后续调用") from None
    try:
        if response.usage is None:
            raise ValueError("Missing usage")
        usage = response.usage.model_dump()
        cost = dollars_to_micros(usage.get("cost"))
    except (ValueError, TypeError, DecimalException):
        budget.mark_uncertain(reservation, provider_request_id=response.id)
        raise LLMBudgetUnavailable("模型响应缺少有效费用，已保留预留额度并暂停后续调用") from None
    budget.settle(reservation, cost, provider_request_id=response.id,
                  prompt_tokens=response.usage.prompt_tokens,
                  completion_tokens=response.usage.completion_tokens)
    return response.choices[0].message.content or ""
