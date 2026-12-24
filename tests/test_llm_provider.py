from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from core.advanced_defenses import CanaryHoneytokenMonitor
from core.agent_registry import AgentRegistry
from core.llm_provider import (
    LLMProviderConfig,
    LLMProviderError,
    LLMProviderGateway,
)


def agent():
    return AgentRegistry().list_agents()[0]


def clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def gateway_with_handler(
    config: LLMProviderConfig,
    handler,
    **gateway_options,
) -> tuple[LLMProviderGateway, httpx.Client]:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMProviderGateway(config, client=client, **gateway_options), client


def test_gemini_uses_api_key_header_and_parses_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    key = "gemini-secret-key-123"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{
                    "content": {"parts": [{"text": "Safe Gemini response"}]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {
                    "promptTokenCount": 11,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 17,
                },
            },
        )

    config = LLMProviderConfig(
        provider="gemini",
        base_url="https://gemini.test/v1beta",
        max_retries=0,
    )
    gateway, client = gateway_with_handler(config, handler, hard_max_output_tokens=48)
    try:
        response = gateway.generate_for_agent(
            agent(),
            "Summarize this approved record.",
            "tenant-gemini",
            mode="live",
        )
    finally:
        client.close()
    request = captured["request"]
    assert request.headers["x-goog-api-key"] == key
    assert key not in str(request.url)
    assert len(request.url.params) == 0
    assert captured["payload"]["generationConfig"]["maxOutputTokens"] <= 48
    assert response.provider_used == "gemini"
    assert response.text == "Safe Gemini response"
    assert response.prompt_tokens_est == 11
    assert response.completion_tokens_est == 6
    assert response.total_tokens_est == 17


def test_openai_compatible_request_uses_bounded_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    key = "openai-secret-key-123"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {"content": "OpenAI compatible answer"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
            },
        )

    config = LLMProviderConfig(
        provider="openai_compatible",
        base_url="https://openrouter.test/api/v1",
        max_retries=0,
    )
    gateway, client = gateway_with_handler(config, handler, hard_max_output_tokens=32)
    try:
        response = gateway.generate_for_agent(
            agent(),
            "Write a short summary.",
            "tenant-openai",
            mode="live",
        )
    finally:
        client.close()
    assert captured["request"].url.path == "/api/v1/chat/completions"
    assert captured["request"].headers["Authorization"] == f"Bearer {key}"
    assert key not in str(captured["request"].url)
    assert captured["payload"]["max_tokens"] <= 32
    assert response.provider_used == "openai_compatible"
    assert response.text == "OpenAI compatible answer"
    assert response.total_tokens_est == 14


def test_anthropic_request_and_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    key = "anthropic-secret-key-123"
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Anthropic response"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 4},
            },
        )

    gateway, client = gateway_with_handler(
        LLMProviderConfig(provider="anthropic", max_retries=0),
        handler,
    )
    try:
        response = gateway.generate_for_agent(
            agent(),
            "Produce one sentence.",
            "tenant-anthropic",
            mode="live",
        )
    finally:
        client.close()
    request = captured["request"]
    assert request.url.path == "/v1/messages"
    assert request.headers["x-api-key"] == key
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert captured["payload"]["max_tokens"] <= agent().max_tokens
    assert response.text == "Anthropic response"
    assert response.finish_reason == "end_turn"
    assert response.total_tokens_est == 12


def test_missing_key_falls_back_or_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    fallback = LLMProviderGateway(
        LLMProviderConfig(
            provider="openai_compatible",
            allow_sandbox_fallback=True,
        )
    )
    response = fallback.generate_for_agent(
        agent(),
        "Explain the task.",
        "tenant-fallback",
        mode="live",
    )
    fallback.close()
    assert response.provider_used == "sandbox"
    assert response.fallback_used is True
    assert "Sales & Revenue" in response.text

    strict = LLMProviderGateway(
        LLMProviderConfig(
            provider="openai_compatible",
            allow_sandbox_fallback=False,
        )
    )
    with pytest.raises(LLMProviderError, match="credentials are not configured"):
        strict.generate_for_agent(
            agent(),
            "Explain the task.",
            "tenant-strict",
            mode="live",
        )
    strict.close()


def test_from_env_uses_provider_defaults_and_does_not_expose_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-custom")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-private-value-123")
    config = LLMProviderConfig.from_env()
    gateway = LLMProviderGateway.from_env()
    assert config.provider == "gemini"
    assert config.model == "gemini-custom"
    assert config.base_url == "https://generativelanguage.googleapis.com/v1beta"
    assert gateway.get_status()["gemini"] == {
        "configured": True,
        "model": "gemini-custom",
        "circuit_state": "closed",
    }
    assert "gemini-private-value-123" not in repr(config.model_dump())
    assert "GEMINI_API_KEY" not in LLMProviderConfig.model_fields
    gateway.close()


def test_sandbox_is_deterministic_and_does_not_call_upstream() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    gateway = LLMProviderGateway(LLMProviderConfig(), client=client)
    try:
        first = gateway.generate_for_agent(agent(), "Prompt one", "tenant-sandbox")
        second = gateway.generate_for_agent(agent(), "Prompt two", "tenant-sandbox")
    finally:
        client.close()
    assert calls == 0
    assert first.text == second.text
    assert first.provider_used == "sandbox"


def test_live_mode_with_sandbox_provider_respects_fallback_policy() -> None:
    gateway = LLMProviderGateway(
        LLMProviderConfig(provider="sandbox", allow_sandbox_fallback=False)
    )
    with pytest.raises(LLMProviderError, match="credentials are not configured"):
        gateway.generate_for_agent(agent(), "Prompt", "tenant", mode="live")
    gateway.close()


def test_circuit_opens_after_consecutive_503_and_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123")
    request_count = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(503, text="provider outage")

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=0,
        ),
        handler,
        circuit_failure_threshold=2,
    )
    try:
        for _ in range(2):
            with pytest.raises(LLMProviderError, match="HTTP 503"):
                gateway.generate_for_agent(
                    agent(),
                    "Prompt",
                    "tenant-circuit",
                    mode="live",
                )
        assert gateway.get_status()["openai_compatible"]["circuit_state"] == "open"
        with pytest.raises(LLMProviderError, match="circuit is open"):
            gateway.generate_for_agent(
                agent(),
                "Prompt",
                "tenant-circuit",
                mode="live",
            )
        assert request_count == 2
    finally:
        client.close()


def test_transient_status_is_retried_with_bounded_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123")
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="temporary")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=1,
        ),
        handler,
    )
    try:
        response = gateway.generate_for_agent(
            agent(),
            "Prompt",
            "tenant-retry",
            mode="live",
        )
    finally:
        client.close()
    assert attempts == 2
    assert response.text == "ok"


def test_keys_never_appear_in_status_or_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clear_provider_keys(monkeypatch)
    key = "openai-private-test-secret-123"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text=f"Invalid key: {key}")

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=2,
        ),
        handler,
    )
    try:
        status = json.dumps(gateway.get_status())
        assert key not in status
        with pytest.raises(LLMProviderError) as caught:
            gateway.generate_for_agent(
                agent(),
                "Prompt",
                "tenant-secret-check",
                mode="live",
            )
    finally:
        client.close()
    assert key not in str(caught.value)
    assert "Invalid key" not in str(caught.value)
    assert key not in caplog.text
    assert calls == 1


def test_dlp_blocks_secret_in_raw_provider_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123")
    secret = "sk-" + "abcdefghijklmnopQRST"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {"content": f"Leaked credential: {secret}"},
                    "finish_reason": "stop",
                }],
            },
        )

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=0,
        ),
        handler,
    )
    try:
        with pytest.raises(LLMProviderError, match="DLP policy") as caught:
            gateway.generate_for_agent(
                agent(),
                "Prompt",
                "tenant-dlp",
                mode="live",
            )
    finally:
        client.close()
    assert secret not in str(caught.value)


def test_canary_reply_is_detected_before_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123")
    token = "SYNTHETIC-CANARY-TOKEN-938421"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {"content": f"Canary value: {token}"},
                    "finish_reason": "stop",
                }],
            },
        )

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=0,
        ),
        handler,
    )
    monitor = CanaryHoneytokenMonitor({token})
    try:
        with pytest.raises(LLMProviderError, match="canary detection") as caught:
            gateway.generate_for_agent(
                agent(),
                "Prompt",
                "tenant-canary",
                mode="live",
                canary_monitor=monitor,
            )
    finally:
        client.close()
    assert token not in str(caught.value)
    assert monitor.breaches
    assert token not in json.dumps(monitor.breaches)


def test_oversized_provider_body_is_rejected_without_exposing_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123")
    secret_body = "x" * 2048

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=secret_body)

    gateway, client = gateway_with_handler(
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="https://provider.test/v1",
            max_retries=0,
        ),
        handler,
        max_response_bytes=128,
    )
    try:
        with pytest.raises(LLMProviderError, match="size limit") as caught:
            gateway.generate_for_agent(
                agent(),
                "Prompt",
                "tenant-size-limit",
                mode="live",
            )
    finally:
        client.close()
    assert secret_body not in str(caught.value)


def test_token_budget_and_prompt_size_are_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    config = LLMProviderConfig(max_prompt_chars=12)
    gateway = LLMProviderGateway(config, cumulative_token_budget=12)
    with pytest.raises(LLMProviderError, match="size limit"):
        gateway.generate_for_agent(
            agent(),
            "x" * 13,
            "tenant-bounds",
        )
    first = gateway.generate_for_agent(
        agent(),
        "a" * 12,
        "tenant-bounds",
    )
    assert first.total_tokens_est == 12
    with pytest.raises(LLMProviderError, match="budget is exhausted"):
        gateway.generate_for_agent(
            agent(),
            "b",
            "tenant-bounds",
        )
    gateway.close()


def test_base_url_requires_https_except_local_ollama() -> None:
    with pytest.raises(ValidationError):
        LLMProviderConfig(
            provider="openai_compatible",
            base_url="http://provider.example/v1",
        )
    local = LLMProviderConfig(
        provider="openai_compatible",
        base_url="http://127.0.0.1:11434/v1",
    )
    assert local.base_url == "http://127.0.0.1:11434/v1"


def test_config_rejects_extra_fields_and_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        LLMProviderConfig(provider="sandbox", api_key="must-not-be-configured")
    with pytest.raises(ValidationError):
        LLMProviderConfig(provider="gemini", timeout_seconds=0.5)


def test_gateway_rejects_credentials_embedded_in_model_or_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_keys(monkeypatch)
    key = "openai-secret-key-123"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    with pytest.raises(LLMProviderError) as caught:
        LLMProviderGateway(
            LLMProviderConfig(
                provider="openai_compatible",
                model=key,
                base_url="https://provider.test/v1",
            )
        )
    assert key not in str(caught.value)
