from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal, Mapping
from urllib.parse import quote, urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .advanced_defenses import CanaryHoneytokenMonitor
from .agent_registry import AgentConfig
from .dlp_filter import DLPFilter
ProviderName = Literal["sandbox", "gemini", "openai_compatible", "anthropic"]

_DEFAULT_MODELS: dict[str, str] = {
    "sandbox": "sandbox-v1",
    "gemini": "gemini-2.0-flash",
    "openai_compatible": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}
_DEFAULT_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai_compatible": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
_API_KEY_ENV: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai_compatible": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
_TRANSIENT_STATUSES = frozenset({429, 502, 503, 504})


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.rstrip(".").casefold()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class LLMProviderError(RuntimeError):
    """Sanitized provider failure; never includes request credentials or bodies."""

    def __init__(self, message: str) -> None:
        safe_message = str(message)[:240]
        for variable in _API_KEY_ENV.values():
            secret = os.environ.get(variable)
            if secret:
                safe_message = safe_message.replace(secret, "[REDACTED]")
        safe_message = re.sub(
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+",
            "Bearer [REDACTED]",
            safe_message,
        )
        super().__init__(safe_message)


class LLMProviderConfig(BaseModel):
    """Validated provider selection and resource bounds; API keys are not config."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName = "sandbox"
    model: str = Field(default="sandbox-v1", min_length=1, max_length=160)
    base_url: str | None = None
    timeout_seconds: float = Field(default=20.0, ge=1.0, le=60.0)
    max_retries: int = Field(default=2, ge=0, le=2)
    max_prompt_chars: int = Field(default=50000, ge=1, le=500000)
    allow_sandbox_fallback: bool = True

    @field_validator("model")
    @classmethod
    def validate_model_name(cls, model: str) -> str:
        normalized = model.strip()
        if not normalized or any(ord(char) < 32 or ord(char) == 127 for char in normalized):
            raise ValueError("model must be non-empty text without control characters")
        return normalized

    @model_validator(mode="before")
    @classmethod
    def set_provider_defaults(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        data = dict(values)
        provider = data.get("provider", "sandbox")
        if provider not in _DEFAULT_MODELS:
            return data
        data.setdefault("model", _DEFAULT_MODELS[provider])
        if provider != "sandbox":
            data.setdefault("base_url", _DEFAULT_BASE_URLS[provider])
        return data

    @model_validator(mode="after")
    def validate_base_url(self) -> LLMProviderConfig:
        if self.base_url is None:
            return self
        try:
            parsed = urlsplit(self.base_url)
            hostname = parsed.hostname
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("base_url is invalid") from exc
        if (
            hostname is None
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path.endswith(" ")
        ):
            raise ValueError("base_url must not contain credentials, query, or fragment")
        if parsed.scheme == "https":
            return self
        if (
            self.provider == "openai_compatible"
            and parsed.scheme == "http"
            and _is_loopback_host(hostname)
        ):
            return self
        raise ValueError("remote provider base_url must use HTTPS")

    @classmethod
    def from_env(cls) -> LLMProviderConfig:
        provider = os.getenv("LLM_PROVIDER", "sandbox").strip().lower()
        if provider not in _DEFAULT_MODELS:
            raise LLMProviderError("Invalid LLM_PROVIDER configuration")
        values: dict[str, Any] = {"provider": provider}
        model = os.getenv("LLM_MODEL")
        if model and model.strip():
            values["model"] = model.strip()
        base_url = os.getenv("LLM_BASE_URL")
        if base_url and base_url.strip():
            values["base_url"] = base_url.strip()
        try:
            return cls.model_validate(values)
        except ValidationError:
            raise LLMProviderError("Invalid LLM provider configuration") from None


class LLMResponse(BaseModel):
    """Normalized, DLP-clean result from a provider or deterministic sandbox."""

    model_config = ConfigDict(extra="forbid")

    provider_used: str
    model_used: str
    text: str
    prompt_tokens_est: int = Field(ge=0)
    completion_tokens_est: int = Field(ge=0)
    total_tokens_est: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    fallback_used: bool
    truncated: bool
    finish_reason: str


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: float | None = None
    half_open_in_flight: bool = False


class LLMProviderGateway:
    """Bounded multi-provider LLM client with output security scanning."""

    HARD_MAX_OUTPUT_TOKENS = 4096
    DEFAULT_CUMULATIVE_TOKEN_BUDGET = 100_000
    DEFAULT_MAX_RESPONSE_BYTES = 1_048_576

    def __init__(
        self,
        config: LLMProviderConfig | None = None,
        *,
        client: httpx.Client | None = None,
        circuit_failure_threshold: int = 3,
        circuit_cooldown_seconds: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        hard_max_output_tokens: int = HARD_MAX_OUTPUT_TOKENS,
        cumulative_token_budget: int = DEFAULT_CUMULATIVE_TOKEN_BUDGET,
    ) -> None:
        if circuit_failure_threshold < 1:
            raise ValueError("circuit_failure_threshold must be positive")
        if circuit_cooldown_seconds <= 0 or circuit_cooldown_seconds > 600:
            raise ValueError("circuit_cooldown_seconds must be in (0, 600]")
        if max_response_bytes < 1 or max_response_bytes > 16 * 1024 * 1024:
            raise ValueError("max_response_bytes must be in [1, 16 MiB]")
        if hard_max_output_tokens < 1 or hard_max_output_tokens > 32768:
            raise ValueError("hard_max_output_tokens must be in [1, 32768]")
        if cumulative_token_budget < 1:
            raise ValueError("cumulative_token_budget must be positive")

        self.config = config or LLMProviderConfig.from_env()
        self._api_keys = {
            provider: self._read_api_key(env_name)
            for provider, env_name in _API_KEY_ENV.items()
        }
        configured_strings = [self.config.model, self.config.base_url or ""]
        if any(
            secret and any(secret in value for value in configured_strings)
            for secret in self._api_keys.values()
        ):
            raise LLMProviderError("Provider configuration must not contain credentials")
        self._owns_client = client is None
        if client is None:
            self._client = httpx.Client(
                timeout=self.config.timeout_seconds,
                follow_redirects=False,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        else:
            self._client = client
            self._client.follow_redirects = False
        self._circuit_failure_threshold = circuit_failure_threshold
        self._circuit_cooldown_seconds = circuit_cooldown_seconds
        self._max_response_bytes = max_response_bytes
        self._hard_max_output_tokens = hard_max_output_tokens
        self._cumulative_token_budget = cumulative_token_budget
        self._circuits: dict[str, _Circuit] = {
            provider: _Circuit()
            for provider in _API_KEY_ENV
        }
        self._lock = threading.RLock()
        self._token_usage: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._reserved_tokens: dict[tuple[str, str], int] = {}
        self._max_usage_keys = 100_000
        self._default_dlp = DLPFilter()

    @staticmethod
    def _read_api_key(env_name: str) -> str | None:
        candidate = os.environ.get(env_name)
        if candidate is None:
            return None
        value = candidate.strip()
        if (
            len(value) < 8
            or len(value) > 4096
            or any(ord(char) < 33 or ord(char) == 127 for char in value)
        ):
            return None
        return value

    @classmethod
    def from_env(cls, **kwargs: Any) -> LLMProviderGateway:
        return cls(LLMProviderConfig.from_env(), **kwargs)

    def __enter__(self) -> LLMProviderGateway:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def get_status(self) -> dict[str, dict[str, str | bool]]:
        statuses: dict[str, dict[str, str | bool]] = {}
        now = time.monotonic()
        for provider in ("sandbox", "gemini", "openai_compatible", "anthropic"):
            if provider == "sandbox":
                configured = True
                model = (
                    self.config.model
                    if self.config.provider == "sandbox"
                    else _DEFAULT_MODELS["sandbox"]
                )
                circuit_state = "closed"
            else:
                configured = self._api_keys.get(provider) is not None
                model = (
                    self.config.model
                    if self.config.provider == provider
                    else _DEFAULT_MODELS[provider]
                )
                circuit = self._circuits[provider]
                if circuit.opened_at is None:
                    circuit_state = "closed"
                elif now - circuit.opened_at >= self._circuit_cooldown_seconds:
                    circuit_state = "half_open"
                else:
                    circuit_state = "open"
            statuses[provider] = {
                "configured": configured,
                "model": model,
                "circuit_state": circuit_state,
            }
        return statuses

    def get_token_usage(self, tenant_id: str, agent_id: str) -> int:
        with self._lock:
            return self._token_usage.get((tenant_id, agent_id), 0)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, math.ceil(len(text) / 4))

    @staticmethod
    def _nonnegative_int(value: Any, fallback: int) -> int:
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1_000_000_000:
            return value
        return fallback

    @staticmethod
    def _safe_finish_reason(value: Any) -> str:
        if not isinstance(value, str):
            return "other"
        normalized = value.casefold()
        allowed = {
            "stop": "stop",
            "end_turn": "end_turn",
            "length": "length",
            "max_tokens": "max_tokens",
            "max_tokens_reached": "max_tokens_reached",
            "content_filter": "content_filter",
            "safety": "safety",
            "tool_calls": "tool_calls",
        }
        return allowed.get(normalized, "other")

    def _reserve_budget(
        self,
        key: tuple[str, str],
        prompt_tokens: int,
        requested_completion_tokens: int,
    ) -> tuple[int, int]:
        with self._lock:
            if key not in self._token_usage and len(self._token_usage) >= self._max_usage_keys:
                raise LLMProviderError("Token accounting capacity is exhausted")
            used = self._token_usage.get(key, 0)
            reserved = self._reserved_tokens.get(key, 0)
            remaining = self._cumulative_token_budget - used - reserved
            available_completion = min(
                requested_completion_tokens,
                remaining - prompt_tokens,
            )
            if available_completion < 1:
                raise LLMProviderError("Tenant and agent token budget is exhausted")
            reservation = prompt_tokens + available_completion
            self._reserved_tokens[key] = reserved + reservation
            return available_completion, reservation

    def _settle_budget(
        self,
        key: tuple[str, str],
        reservation: int,
        actual_tokens: int | None,
    ) -> None:
        with self._lock:
            outstanding = self._reserved_tokens.get(key, 0)
            remaining_reservations = max(0, outstanding - reservation)
            if remaining_reservations:
                self._reserved_tokens[key] = remaining_reservations
            else:
                self._reserved_tokens.pop(key, None)
            if actual_tokens is None:
                return
            current = self._token_usage.get(key, 0)
            if actual_tokens > self._cumulative_token_budget - current - remaining_reservations:
                self._token_usage[key] = self._cumulative_token_budget
                raise LLMProviderError("Provider response exceeded token budget")
            self._token_usage[key] = current + actual_tokens
            self._token_usage.move_to_end(key)

    def _circuit_enter(self, provider: str) -> bool:
        now = time.monotonic()
        with self._lock:
            circuit = self._circuits[provider]
            if circuit.opened_at is None:
                return False
            if now - circuit.opened_at < self._circuit_cooldown_seconds:
                raise LLMProviderError("Provider circuit is open")
            if circuit.half_open_in_flight:
                raise LLMProviderError("Provider circuit is half-open")
            circuit.half_open_in_flight = True
            return True

    def _circuit_success(self, provider: str) -> None:
        with self._lock:
            circuit = self._circuits[provider]
            circuit.failures = 0
            circuit.opened_at = None
            circuit.half_open_in_flight = False

    def _circuit_failure(self, provider: str) -> None:
        with self._lock:
            circuit = self._circuits[provider]
            circuit.failures += 1
            circuit.half_open_in_flight = False
            if circuit.failures >= self._circuit_failure_threshold:
                circuit.opened_at = time.monotonic()

    def _endpoint_and_payload(
        self,
        provider: str,
        model: str,
        prompt: str,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        base_url = (self.config.base_url or _DEFAULT_BASE_URLS.get(provider, "")).rstrip("/")
        if provider == "gemini":
            endpoint = f"{base_url}/models/{quote(model, safe='')}:generateContent"
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "temperature": 0,
                },
            }
            return endpoint, payload, {
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_keys["gemini"] or "",
            }
        if provider == "openai_compatible":
            endpoint = f"{base_url}/chat/completions"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
            }
            return endpoint, payload, {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_keys['openai_compatible'] or ''}",
            }
        if provider == "anthropic":
            endpoint = f"{base_url}/v1/messages"
            payload = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
            return endpoint, payload, {
                "Content-Type": "application/json",
                "x-api-key": self._api_keys["anthropic"] or "",
                "anthropic-version": "2023-06-01",
            }
        raise LLMProviderError("Unsupported provider")

    def _read_bounded_body(self, response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > self._max_response_bytes:
                raise LLMProviderError("Provider response exceeded size limit")
            chunks.append(chunk)
        return b"".join(chunks)

    def _extract_response(
        self,
        provider: str,
        data: Mapping[str, Any],
        prompt: str,
    ) -> tuple[str, int, int, int, str]:
        prompt_estimate = self._estimate_tokens(prompt)
        if provider == "gemini":
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], Mapping):
                raise LLMProviderError("Provider returned an invalid response")
            content = candidates[0].get("content", {})
            parts = content.get("parts", []) if isinstance(content, Mapping) else []
            text = "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part, Mapping) and isinstance(part.get("text", ""), str)
            )
            finish = self._safe_finish_reason(candidates[0].get("finishReason", "stop"))
            usage = data.get("usageMetadata", {})
            usage = usage if isinstance(usage, Mapping) else {}
            prompt_tokens = max(
                self._nonnegative_int(usage.get("promptTokenCount"), prompt_estimate),
                prompt_estimate,
            )
            completion_estimate = self._estimate_tokens(text) if text else 0
            completion_tokens = max(
                self._nonnegative_int(
                    usage.get("candidatesTokenCount"),
                    completion_estimate,
                ),
                completion_estimate,
            )
            total_tokens = max(
                self._nonnegative_int(
                    usage.get("totalTokenCount"),
                    prompt_tokens + completion_tokens,
                ),
                prompt_tokens + completion_tokens,
            )
        elif provider == "openai_compatible":
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                raise LLMProviderError("Provider returned an invalid response")
            message = choices[0].get("message", {})
            content = message.get("content", "") if isinstance(message, Mapping) else ""
            if isinstance(content, list):
                text = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, Mapping) and isinstance(part.get("text", ""), str)
                )
            elif isinstance(content, str):
                text = content
            else:
                raise LLMProviderError("Provider returned an invalid response")
            finish = self._safe_finish_reason(choices[0].get("finish_reason") or "stop")
            usage = data.get("usage", {})
            usage = usage if isinstance(usage, Mapping) else {}
            prompt_tokens = max(
                self._nonnegative_int(usage.get("prompt_tokens"), prompt_estimate),
                prompt_estimate,
            )
            completion_estimate = self._estimate_tokens(text) if text else 0
            completion_tokens = max(
                self._nonnegative_int(
                    usage.get("completion_tokens"),
                    completion_estimate,
                ),
                completion_estimate,
            )
            total_tokens = max(
                self._nonnegative_int(
                    usage.get("total_tokens"),
                    prompt_tokens + completion_tokens,
                ),
                prompt_tokens + completion_tokens,
            )
        else:
            content = data.get("content")
            if not isinstance(content, list):
                raise LLMProviderError("Provider returned an invalid response")
            text = "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, Mapping)
                and item.get("type") == "text"
                and isinstance(item.get("text", ""), str)
            )
            finish = self._safe_finish_reason(data.get("stop_reason") or "stop")
            usage = data.get("usage", {})
            usage = usage if isinstance(usage, Mapping) else {}
            prompt_tokens = max(
                self._nonnegative_int(usage.get("input_tokens"), prompt_estimate),
                prompt_estimate,
            )
            completion_estimate = self._estimate_tokens(text) if text else 0
            completion_tokens = max(
                self._nonnegative_int(usage.get("output_tokens"), completion_estimate),
                completion_estimate,
            )
            total_tokens = prompt_tokens + completion_tokens

        if not text:
            raise LLMProviderError("Provider returned an empty response")
        return text, prompt_tokens, completion_tokens, total_tokens, finish[:80]

    def _call_provider(
        self,
        provider: str,
        model: str,
        prompt: str,
        max_tokens: int,
    ) -> tuple[str, int, int, int, str]:
        url, payload, headers = self._endpoint_and_payload(
            provider,
            model,
            prompt,
            max_tokens,
        )
        for attempt in range(self.config.max_retries + 1):
            try:
                with self._client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                ) as response:
                    status = response.status_code
                    if status in _TRANSIENT_STATUSES and attempt < self.config.max_retries:
                        continue
                    if status < 200 or status >= 300:
                        raise LLMProviderError(
                            f"Provider request failed (HTTP {status})"
                        )
                    body = self._read_bounded_body(response)
                try:
                    data = json.loads(body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise LLMProviderError("Provider returned an invalid response") from None
                if not isinstance(data, Mapping):
                    raise LLMProviderError("Provider returned an invalid response")
                return self._extract_response(provider, data, prompt)
            except LLMProviderError:
                raise
            except (httpx.TimeoutException, httpx.RequestError, OSError):
                raise LLMProviderError("Provider request failed or timed out") from None
        raise LLMProviderError("Provider request failed")

    def _scan_output(
        self,
        text: str,
        tenant_id: str,
        agent_id: str,
        dlp_filter: DLPFilter,
        canary_monitor: CanaryHoneytokenMonitor | None,
    ) -> str:
        if canary_monitor is not None and canary_monitor.inspect(
            text,
            f"{tenant_id}:{agent_id}",
        ):
            raise LLMProviderError("Provider response blocked by canary detection")
        result = dlp_filter.scan_text(text)
        if result.blocked:
            raise LLMProviderError("Provider response blocked by DLP policy")
        return result.sanitized_text

    def generate_for_agent(
        self,
        agent: AgentConfig,
        safe_prompt: str,
        tenant_id: str,
        mode: str = "sandbox",
        dlp_filter: DLPFilter | None = None,
        canary_monitor: CanaryHoneytokenMonitor | None = None,
    ) -> LLMResponse:
        """Generate for an enabled agent, enforce budgets, and scan raw output."""
        if not isinstance(agent, AgentConfig):
            raise LLMProviderError("A validated AgentConfig is required")
        if not agent.enabled:
            raise LLMProviderError("Agent is disabled")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise LLMProviderError("tenant_id is required")
        if len(tenant_id) > 256 or any(
            ord(char) < 32 or ord(char) == 127 for char in tenant_id
        ):
            raise LLMProviderError("tenant_id is invalid")
        if not isinstance(safe_prompt, str) or not safe_prompt.strip():
            raise LLMProviderError("Prompt must be non-empty text")
        if len(safe_prompt) > self.config.max_prompt_chars:
            raise LLMProviderError("Prompt exceeds configured size limit")
        try:
            safe_prompt.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            raise LLMProviderError("Prompt must be valid UTF-8 text") from None
        if mode not in {"sandbox", "live"}:
            raise LLMProviderError("Unsupported generation mode")

        provider = self.config.provider if mode == "live" else "sandbox"
        fallback_used = False
        api_key = self._api_keys.get(provider)
        if mode == "live" and provider == "sandbox":
            if not self.config.allow_sandbox_fallback:
                raise LLMProviderError("Live provider credentials are not configured")
            fallback_used = True
            model = _DEFAULT_MODELS["sandbox"]
        elif mode == "sandbox":
            model = (
                self.config.model
                if self.config.provider == "sandbox"
                else _DEFAULT_MODELS["sandbox"]
            )
        elif api_key is None:
            if not self.config.allow_sandbox_fallback:
                raise LLMProviderError("Live provider credentials are not configured")
            provider = "sandbox"
            model = _DEFAULT_MODELS["sandbox"]
            fallback_used = True
        else:
            model = self.config.model

        prompt_tokens_est = self._estimate_tokens(safe_prompt)
        output_limit = min(
            agent.max_tokens,
            self._hard_max_output_tokens,
        )
        usage_key = (tenant_id, agent.agent_id)
        max_tokens, reservation = self._reserve_budget(
            usage_key,
            prompt_tokens_est,
            output_limit,
        )
        started = time.monotonic()
        raw_text = ""
        finish_reason = "stop"
        actual_prompt_tokens = prompt_tokens_est
        actual_completion_tokens = 0
        actual_total_tokens = prompt_tokens_est
        breaker_half_open = False
        try:
            if provider == "sandbox":
                raw_text = (
                    f"As {agent.name} in {agent.department}, I can help with "
                    f"{agent.description}"
                )
                if len(raw_text) > max_tokens * 4:
                    raw_text = raw_text[: max_tokens * 4]
                    finish_reason = "length"
                actual_completion_tokens = self._estimate_tokens(raw_text)
                actual_total_tokens = prompt_tokens_est + actual_completion_tokens
            else:
                breaker_half_open = self._circuit_enter(provider)
                (
                    raw_text,
                    actual_prompt_tokens,
                    actual_completion_tokens,
                    actual_total_tokens,
                    finish_reason,
                ) = self._call_provider(provider, model, safe_prompt, max_tokens)
                self._circuit_success(provider)

            if actual_completion_tokens > max_tokens:
                raise LLMProviderError("Provider response exceeded token limit")
            self._settle_budget(
                usage_key,
                reservation,
                actual_total_tokens,
            )
        except LLMProviderError:
            self._settle_budget(usage_key, reservation, None)
            if provider != "sandbox" and (
                self._circuits[provider].opened_at is None
                or breaker_half_open
            ):
                self._circuit_failure(provider)
            raise

        if dlp_filter is None:
            dlp_filter = self._default_dlp
        clean_text = self._scan_output(
            raw_text,
            tenant_id,
            agent.agent_id,
            dlp_filter,
            canary_monitor,
        )
        latency_ms = (time.monotonic() - started) * 1000
        return LLMResponse(
            provider_used=provider,
            model_used=model,
            text=clean_text,
            prompt_tokens_est=actual_prompt_tokens,
            completion_tokens_est=actual_completion_tokens,
            total_tokens_est=actual_total_tokens,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            truncated=finish_reason in {
                "length",
                "max_tokens",
                "max_tokens_reached",
            },
            finish_reason=finish_reason,
        )
