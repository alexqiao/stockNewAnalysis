from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI
from pydantic import ValidationError
from sqlalchemy.orm import Session

from trade_news_analysis.config import Settings
from trade_news_analysis.services.analysis import EventAnalyzer
from trade_news_analysis.services.llm_gateway import Quote
from trade_news_analysis.services.x_posts import XPostScreener


@pytest.fixture
def llm_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_THINKING"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=\n", encoding="utf-8")
    values: dict[str, Any] = {"_env_file": env_file}
    return Settings(**values)


def test_openrouter_defaults_leave_model_calls_disabled(llm_settings: Settings) -> None:
    assert llm_settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert llm_settings.llm_model == "z-ai/glm-5.3-flash"
    assert llm_settings.llm_thinking is None
    assert not llm_settings.llm_configured
    assert llm_settings.analysis_max_candidates == 2
    assert llm_settings.llm_daily_budget_usd == Decimal("1")
    assert llm_settings.llm_max_output_tokens == 4096


def test_candidate_limit_can_be_set_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYSIS_MAX_CANDIDATES", "1")
    assert Settings().analysis_max_candidates == 1


@pytest.mark.parametrize("limit", [0, 31])
def test_candidate_limit_rejects_out_of_range_values(limit: int) -> None:
    with pytest.raises(ValidationError):
        Settings(analysis_max_candidates=limit)


@pytest.mark.parametrize("service", ["analysis", "x_posts"])
def test_services_call_openrouter_with_configured_key(
    service: str, settings: Settings, session: Session, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-openrouter-key")
    configured = Settings(database_url=settings.database_url)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": configured.llm_model,
                "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                          "total_tokens": 7, "cost": 0.001},
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "{}"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        def client_factory(**kwargs: Any) -> OpenAI:
            return OpenAI(**kwargs, http_client=http_client)

        quote = Quote("wafer/us", Decimal("0.000000044"), Decimal("0.0000002"),
                      1048576, 131072, 79587, True)
        with (
            patch("trade_news_analysis.services.llm_gateway.OpenAI", side_effect=client_factory),
            patch("trade_news_analysis.services.llm_gateway._load_quote", return_value=quote),
        ):
            if service == "analysis":
                result = EventAnalyzer(configured)._complete("system", "prompt")
            else:
                result = XPostScreener(configured)._complete("prompt")

    assert result == "{}"
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-openrouter-key"
    payload = json.loads(request.content)
    assert payload["model"] == "z-ai/glm-5.3-flash"
    assert payload["messages"][-1] == {"role": "user", "content": "prompt"}
    assert "thinking" not in payload
    assert payload["max_tokens"] == 4096
    assert payload["reasoning"] == {"enabled": False}
    assert payload["provider"]["only"] == ["wafer/us"]


@pytest.mark.parametrize("service", ["analysis", "x_posts"])
def test_services_do_not_create_client_without_key(service: str, llm_settings: Settings) -> None:
    with patch("trade_news_analysis.services.llm_gateway.OpenAI") as client_class:
        with pytest.raises(RuntimeError, match="LLM未配置"):
            if service == "analysis":
                EventAnalyzer(llm_settings)._complete("system", "prompt")
            else:
                XPostScreener(llm_settings)._complete("prompt")
        client_class.assert_not_called()


@pytest.mark.parametrize("limit", ["-0.01", "1.000001", "NaN", "Infinity"])
def test_daily_budget_cannot_exceed_one_dollar_or_be_invalid(limit: str) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_daily_budget_usd=Decimal(limit))


def test_daily_budget_can_be_lowered_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "0.25")
    assert Settings().llm_daily_budget_usd == Decimal("0.25")


@pytest.mark.parametrize("limit", [0, 8193])
def test_output_token_limit_rejects_unbounded_values(limit: int) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_max_output_tokens=limit)
