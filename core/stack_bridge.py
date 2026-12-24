from __future__ import annotations

import importlib.util
import ipaddress
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

from .advanced_defenses import CanaryHoneytokenMonitor, EgressAndDNSGuard
from .dlp_filter import DLPFilter
from .models import DLPViolationError, SessionContext, ToolPolicyError
from .tool_inspector import ToolCallRequest, ToolInspector


class StackBridgeError(RuntimeError):
    """Sanitized failure in a local or optional enterprise stack integration."""

    def __init__(self, message: str, *, code: str = "STACK_BRIDGE_ERROR") -> None:
        super().__init__(message)
        self.code = code


class EnterpriseStackBridge:
    """Locally probes optional projects and runs bounded, DLP-checked LLM failover."""

    TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        stack_config: str | Path | None = None,
        catalog_config: str | Path | None = None,
        env_path: str | Path | None = None,
        dlp_filter: DLPFilter | None = None,
        canary_monitor: CanaryHoneytokenMonitor | None = None,
        tool_inspector: ToolInspector | None = None,
        http_client: httpx.Client | None = None,
        egress_guard: EgressAndDNSGuard | None = None,
        approval_verifier: Any | None = None,
        max_response_bytes: int = 1_048_576,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.root = Path(root or Path(__file__).resolve().parent.parent).resolve()
        self.stack_config_path = Path(stack_config or self.root / "config" / "enterprise_github_stack.json")
        self.catalog_config_path = Path(catalog_config or self.root / "config" / "free_llm_catalog.json")
        self.env_path = Path(env_path or self.root / ".env")
        self.dlp_filter = dlp_filter or DLPFilter()
        self.canary_monitor = canary_monitor or CanaryHoneytokenMonitor()
        self.tool_inspector = tool_inspector or ToolInspector()
        self.egress_guard = egress_guard or EgressAndDNSGuard(set())
        self.approval_verifier = approval_verifier
        self.max_response_bytes = max(1024, min(max_response_bytes, 8 * 1024 * 1024))
        self.cooldown_seconds = max(1.0, min(cooldown_seconds, 3600.0))
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(20.0, connect=3.0),
            follow_redirects=False,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        self._owns_client = http_client is None
        self._lock = threading.RLock()
        self._cooldowns: dict[str, float] = {}
        self._last_failures: dict[str, str] = {}
        self._stack_config = self._read_json(self.stack_config_path, "projects")
        self._catalog = self._read_json(self.catalog_config_path, "providers")
        self._env_values = self._read_provider_env()
        projects = self._stack_config.get("projects")
        providers = self._catalog.get("providers")
        if not isinstance(projects, list) or len(projects) != 18:
            raise StackBridgeError("Stack definition must contain exactly 18 projects")
        if not isinstance(providers, list) or not providers:
            raise StackBridgeError("Free LLM provider catalog is invalid")
        ids = [item.get("id") for item in projects if isinstance(item, dict)]
        if len(ids) != 18 or len(set(ids)) != 18:
            raise StackBridgeError("Stack project IDs must be unique")

    def _read_provider_env(self) -> dict[str, str]:
        allowed: set[str] = set()
        for item in self._catalog["providers"]:
            for key in ("api_key_env", "base_url_env", "model_env"):
                name = item.get(key)
                if isinstance(name, str) and name.isidentifier():
                    allowed.add(name)
        values: dict[str, str] = {}
        try:
            lines = self.env_path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return values
        except OSError:
            raise StackBridgeError("Provider environment file is unreadable") from None
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            name = name.strip()
            if name not in allowed:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if "\x00" not in value and len(value) <= 8192:
                values[name] = value
        return values

    def _read_json(self, path: Path, expected_key: str) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise StackBridgeError("Enterprise stack configuration could not be loaded") from None
        if not isinstance(data, dict) or not isinstance(data.get(expected_key), list):
            raise StackBridgeError("Enterprise stack configuration has an invalid schema")
        return data

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    @staticmethod
    def _probe_port(host: str, port: int, timeout: float = 0.2) -> bool:
        if host not in {"127.0.0.1", "::1", "localhost"} or not 1 <= port <= 65535:
            return False
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def _probe_project(self, project: Mapping[str, Any]) -> tuple[bool, str]:
        probe = project.get("probe")
        if not isinstance(probe, Mapping):
            return False, "invalid probe configuration"
        kind = probe.get("kind")
        if kind == "port":
            host = str(probe.get("host", ""))
            port = probe.get("port")
            available = isinstance(port, int) and self._probe_port(host, port)
            return available, "local port reachable" if available else "local port unavailable"
        if kind == "cli":
            command = probe.get("command")
            available = isinstance(command, str) and shutil.which(command) is not None
            return available, "CLI found in PATH" if available else "CLI unavailable"
        if kind == "python":
            module = probe.get("module")
            try:
                available = isinstance(module, str) and importlib.util.find_spec(module) is not None
            except (ImportError, ValueError, ModuleNotFoundError):
                available = False
            return available, "Python package installed" if available else "Python package unavailable"
        if kind == "repo":
            relative = probe.get("path")
            if not isinstance(relative, str):
                return False, "repository path invalid"
            resolved = (self.root / relative).resolve()
            if self.root not in resolved.parents:
                return False, "repository path outside workspace"
            available = resolved.is_dir() and (resolved / ".git").exists()
            return available, "repository checkout found" if available else "repository checkout unavailable"
        return False, "unsupported probe type"

    def get_status(self) -> dict[str, Any]:
        projects: list[dict[str, Any]] = []
        for project in self._stack_config["projects"]:
            available, detail = self._probe_project(project)
            projects.append({
                "id": project["id"],
                "pillar": project["pillar"],
                "repository": project["repository"],
                "available": available,
                "detail": detail,
            })
        providers = self._provider_status()
        return {
            "projects": projects,
            "project_count": len(projects),
            "available_count": sum(1 for project in projects if project["available"]),
            "free_llm": providers,
        }

    def _safe_provider_url(self, url: str, approved_base: str) -> bool:
        try:
            parsed = urlsplit(url)
            approved = urlsplit(approved_base)
            hostname = parsed.hostname
            approved_hostname = approved.hostname
            port = parsed.port
            approved_port = approved.port
        except ValueError:
            return False
        if not hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            return False
        if parsed.scheme == "https":
            return (
                approved.scheme == "https"
                and hostname.casefold() == (approved_hostname or "").casefold()
                and port == approved_port
            )
        if parsed.scheme != "http" or hostname.casefold() not in {"localhost", "127.0.0.1", "::1"}:
            return False
        try:
            return ipaddress.ip_address(hostname).is_loopback and hostname == approved_hostname and port == approved_port
        except ValueError:
            return hostname == "localhost" and hostname == approved_hostname and port == approved_port

    def _resolved_provider(self, item: Mapping[str, Any]) -> tuple[str, str, str | None] | None:
        base_env = item.get("base_url_env")
        base = os.getenv(str(base_env), self._env_values.get(str(base_env), str(item.get("default_base_url", ""))))
        key_env = item.get("api_key_env")
        api_key = (
            os.getenv(str(key_env), self._env_values.get(str(key_env), ""))
            if isinstance(key_env, str)
            else None
        )
        if item.get("kind") != "ollama" and (not api_key or len(api_key.strip()) < 8):
            return None
        if not self._safe_provider_url(base, str(item.get("default_base_url", ""))):
            return None
        model_env = str(item.get("model_env"))
        model = os.getenv(model_env, self._env_values.get(model_env, str(item.get("default_model", ""))))
        if not model or any(ord(char) < 32 for char in model):
            return None
        return base.rstrip("/"), model, api_key.strip() if api_key else None

    def _provider_status(self) -> list[dict[str, Any]]:
        result = []
        with self._lock:
            cooldowns = dict(self._cooldowns)
        now = time.monotonic()
        for item in self._catalog["providers"]:
            resolved = self._resolved_provider(item)
            cool_until = cooldowns.get(str(item["id"]), 0.0)
            result.append({
                "id": item["id"],
                "configured": resolved is not None,
                "available": resolved is not None and cool_until <= now,
                "cooling_down": cool_until > now,
                "model": resolved[1] if resolved else str(item.get("default_model", "")),
            })
        return result

    def _payload(self, kind: str, base: str, model: str, prompt: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        if kind == "ollama":
            return f"{base}/api/generate", {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": 0},
            }
        return f"{base}/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }

    def generate(
        self,
        prompt: str,
        *,
        tenant_id: str,
        agent_id: str,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 40000:
            raise StackBridgeError("Prompt is empty or exceeds the size limit")
        if not tenant_id or not agent_id or not 1 <= max_tokens <= 4096:
            raise StackBridgeError("Tenant, agent, or token limit is invalid")
        clean_prompt = self.dlp_filter.guard_output(prompt, action_override="block")
        if self.canary_monitor.inspect(clean_prompt, tenant_id):
            raise StackBridgeError("Prompt blocked by canary detection", code="CANARY_BLOCKED")
        now = time.monotonic()
        for item in self._catalog["providers"]:
            provider_id = str(item["id"])
            with self._lock:
                if self._cooldowns.get(provider_id, 0.0) > now:
                    continue
            resolved = self._resolved_provider(item)
            if resolved is None:
                continue
            base, model, api_key = resolved
            url, payload = self._payload(str(item["kind"]), base, model, clean_prompt, max_tokens)
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            try:
                with self._client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status_code in self.TRANSIENT_STATUSES:
                        with self._lock:
                            self._cooldowns[provider_id] = time.monotonic() + self.cooldown_seconds
                            self._last_failures[provider_id] = f"HTTP {response.status_code}"
                        continue
                    if response.status_code < 200 or response.status_code >= 300:
                        with self._lock:
                            self._last_failures[provider_id] = f"HTTP {response.status_code}"
                        continue
                    chunks: list[bytes] = []
                    size = 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > self.max_response_bytes:
                            raise StackBridgeError("LLM response exceeded size limit")
                        chunks.append(chunk)
                data = json.loads(b"".join(chunks))
                if not isinstance(data, Mapping):
                    raise StackBridgeError("LLM response schema is invalid")
                if item["kind"] == "ollama":
                    text = data.get("response")
                else:
                    choices = data.get("choices")
                    message = choices[0].get("message", {}) if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
                    text = message.get("content") if isinstance(message, Mapping) else None
                if not isinstance(text, str) or not text:
                    raise StackBridgeError("LLM provider returned no text")
                if self.canary_monitor.inspect(text, f"{tenant_id}:{agent_id}"):
                    raise StackBridgeError("LLM response blocked by canary detection", code="CANARY_BLOCKED")
                scanned = self.dlp_filter.scan_text(text)
                if scanned.blocked or scanned.findings:
                    raise StackBridgeError("LLM response blocked by DLP", code="DLP_BLOCKED")
                with self._lock:
                    self._cooldowns.pop(provider_id, None)
                    self._last_failures.pop(provider_id, None)
                return {
                    "provider": provider_id,
                    "model": model,
                    "text": scanned.sanitized_text,
                }
            except StackBridgeError:
                raise
            except (httpx.HTTPError, OSError, json.JSONDecodeError):
                with self._lock:
                    self._cooldowns[provider_id] = time.monotonic() + self.cooldown_seconds
                    self._last_failures[provider_id] = "connection or response failure"
        raise StackBridgeError("No configured Free LLM provider is available", code="NO_PROVIDER")

    def inspect_desktop_action(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        session: SessionContext,
        approval_id: str,
    ) -> dict[str, Any]:
        """Validate a tool call and require explicit human approval before execution."""
        try:
            request = ToolCallRequest(tool_name=tool_name, arguments=dict(arguments))
        except Exception:
            raise ToolPolicyError("Desktop/browser tool request is invalid") from None
        if (
            self.approval_verifier is None
            or not isinstance(session, SessionContext)
            or session.role != "admin"
            or not approval_id
            or len(approval_id) > 256
            or not self.approval_verifier(session, approval_id, tool_name, arguments)
        ):
            raise ToolPolicyError("Desktop/browser action requires administrator approval")
        result = self.tool_inspector.inspect_tool_call(request, session)
        if not result.allowed:
            raise ToolPolicyError("Desktop/browser action violates tool policy")
        return result.model_dump(mode="json")
