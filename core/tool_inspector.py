from __future__ import annotations

import json
import ntpath
import urllib.parse
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml
from pydantic import BaseModel, ConfigDict

from .models import SessionContext, TenantIsolationError, ToolPolicyError
from .tenant_guard import TenantGuard


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"


class ToolCallRequest(BaseModel):
    """A single tool call emitted by an AI agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    arguments: dict[str, Any]


class ToolInspectionResult(BaseModel):
    """Fail-closed tool inspection result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    tool_name: str
    sanitized_arguments: dict[str, Any]
    reason: str | None = None


class ToolInspector:
    """Deterministic allowlist and argument validator for agent tool calls."""

    def __init__(
        self,
        rules_path: str | Path = DEFAULT_RULES_PATH,
        tenant_guard: TenantGuard | None = None,
    ) -> None:
        self.rules_path = Path(rules_path)
        self.rules = self._load_rules(self.rules_path)

        allowed = self.rules.get("allowed_tools")
        if not isinstance(allowed, Mapping):
            raise ToolPolicyError("config/rules.yaml allowed_tools must be a mapping")
        self.allowed_tools: dict[str, Mapping[str, Any]] = {}
        for name, config in allowed.items():
            if not isinstance(name, str) or not isinstance(config, Mapping):
                raise ToolPolicyError("allowed_tools entries must be mappings")
            self.allowed_tools[name] = config

        blocked = self.rules.get("blocked_tools", [])
        if not isinstance(blocked, list) or not all(
            isinstance(name, str) for name in blocked
        ):
            raise ToolPolicyError("blocked_tools must be a list of tool names")
        self.blocked_tools = frozenset(name.lower() for name in blocked)

        domains = self.rules.get("allowed_email_domains", [])
        if not isinstance(domains, list) or not all(
            isinstance(domain, str) for domain in domains
        ):
            raise ToolPolicyError("allowed_email_domains must be a list")
        self.allowed_email_domains = frozenset(
            domain.strip().lower().rstrip(".") for domain in domains
        )

        blocked_paths = self.rules.get("blocked_file_paths", [])
        if not isinstance(blocked_paths, list) or not all(
            isinstance(path, str) for path in blocked_paths
        ):
            raise ToolPolicyError("blocked_file_paths must be a list")
        self.blocked_file_paths = tuple(
            path.lower().replace("\\", "/") for path in blocked_paths
        )

        max_payload = self.rules.get("max_payload_bytes")
        if (
            not isinstance(max_payload, int)
            or isinstance(max_payload, bool)
            or max_payload <= 0
        ):
            raise ToolPolicyError("max_payload_bytes must be a positive integer")
        self.max_payload_bytes = max_payload

        self.tenant_guard = tenant_guard or TenantGuard(rules_path=self.rules_path)

    @staticmethod
    def _load_rules(path: Path) -> Mapping[str, object]:
        try:
            with path.open("r", encoding="utf-8") as rules_file:
                loaded = yaml.safe_load(rules_file)
        except (OSError, yaml.YAMLError) as exc:
            raise ToolPolicyError(
                f"Unable to load tool policy: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise ToolPolicyError("Tool policy must be a YAML mapping")
        return loaded

    @staticmethod
    def _payload_size(arguments: dict[str, Any]) -> int:
        try:
            encoded = json.dumps(
                arguments,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise ToolPolicyError("Tool arguments must be JSON serializable") from exc
        return len(encoded)

    @staticmethod
    def _validate_type(value: Any, type_name: str) -> bool:
        if type_name == "string":
            return isinstance(value, str)
        if type_name == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if type_name == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if type_name == "boolean":
            return isinstance(value, bool)
        if type_name == "array":
            return isinstance(value, list)
        if type_name == "object":
            return isinstance(value, dict)
        if type_name == "null":
            return value is None
        return False

    def _validate_schema(
        self,
        tool_name: str,
        tool_config: Mapping[str, Any],
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        strict_schema = tool_config.get("strict_json_schema", True)
        argument_schema = tool_config.get("arguments", {})
        if not isinstance(argument_schema, Mapping):
            raise ToolPolicyError(
                f"Invalid argument schema for tool {tool_name}"
            )

        declared = set(argument_schema)
        extra = set(arguments) - declared
        if strict_schema and extra:
            names = ", ".join(sorted(extra))
            raise ToolPolicyError(
                f"Unexpected arguments rejected for tool {tool_name}: {names}"
            )

        required = tool_config.get("required_arguments", [])
        if not isinstance(required, list) or not all(
            isinstance(name, str) for name in required
        ):
            raise ToolPolicyError(
                f"Invalid required_arguments schema for tool {tool_name}"
            )
        missing = [name for name in required if name not in arguments]
        if missing:
            raise ToolPolicyError(
                f"Missing required arguments for tool {tool_name}: "
                f"{', '.join(missing)}"
            )

        sanitized = deepcopy(arguments)
        for argument_name, value in arguments.items():
            field_schema = argument_schema.get(argument_name)
            if field_schema is None:
                continue
            if not isinstance(field_schema, Mapping):
                raise ToolPolicyError(
                    f"Invalid schema for {tool_name}.{argument_name}"
                )

            type_name = field_schema.get("type")
            if not isinstance(type_name, str):
                raise ToolPolicyError(
                    f"Missing type in schema for {tool_name}.{argument_name}"
                )
            if not self._validate_type(value, type_name):
                raise ToolPolicyError(
                    f"Invalid type for {tool_name}.{argument_name}; "
                    f"expected {type_name}"
                )

            if isinstance(value, str):
                min_length = field_schema.get("min_length")
                max_length = field_schema.get("max_length")
                if (
                    isinstance(min_length, int)
                    and not isinstance(min_length, bool)
                    and len(value) < min_length
                ):
                    raise ToolPolicyError(
                        f"{tool_name}.{argument_name} is shorter than the minimum"
                    )
                if (
                    isinstance(max_length, int)
                    and not isinstance(max_length, bool)
                    and len(value) > max_length
                ):
                    raise ToolPolicyError(
                        f"{tool_name}.{argument_name} is longer than the maximum"
                    )

            if type_name == "array":
                item_type = field_schema.get("item_type")
                if isinstance(item_type, str):
                    for item in value:
                        if not self._validate_type(item, item_type):
                            raise ToolPolicyError(
                                f"Invalid array item type for "
                                f"{tool_name}.{argument_name}"
                            )

        return sanitized

    def _validate_email_recipients(self, arguments: dict[str, Any]) -> None:
        recipients: list[str] = []
        if isinstance(arguments.get("recipient"), str):
            recipients.append(arguments["recipient"])
        if isinstance(arguments.get("to"), str):
            recipients.append(arguments["to"])
        if isinstance(arguments.get("recipients"), list):
            recipients.extend(
                recipient
                for recipient in arguments["recipients"]
                if isinstance(recipient, str)
            )

        for recipient in recipients:
            normalized = recipient.strip().lower()
            if normalized.count("@") != 1:
                raise ToolPolicyError("Invalid email recipient")
            local, domain = normalized.rsplit("@", 1)
            if not local or not domain or any(char.isspace() for char in normalized):
                raise ToolPolicyError("Invalid email recipient")
            try:
                domain = domain.rstrip(".").encode("idna").decode("ascii").lower()
            except UnicodeError as exc:
                raise ToolPolicyError("Invalid email recipient domain") from exc

            allowed = any(
                domain == allowed_domain
                or domain.endswith("." + allowed_domain)
                for allowed_domain in self.allowed_email_domains
            )
            if not allowed:
                raise ToolPolicyError(
                    "Email recipient domain is not allowlisted"
                )

    def _validate_read_file_path(self, path: str) -> None:
        if "\x00" in path:
            raise ToolPolicyError("Null bytes are forbidden in file paths")

        decoded = path
        for _ in range(3):
            unquoted = urllib.parse.unquote(decoded)
            if unquoted == decoded:
                break
            decoded = unquoted

        normalized = decoded.strip().replace("\\", "/")
        normalized_lower = normalized.lower()

        segments = [segment for segment in normalized_lower.split("/") if segment]
        if ".." in segments:
            raise ToolPolicyError("Path traversal is forbidden")

        if normalized_lower.startswith("/") or ntpath.isabs(decoded):
            if normalized_lower.startswith(
                tuple(path.lower() for path in self.blocked_file_paths if path.startswith("/"))
            ):
                raise ToolPolicyError("Sensitive absolute file path is forbidden")

        for blocked in self.blocked_file_paths:
            if blocked == "..":
                continue
            if blocked.startswith("/"):
                if normalized_lower.startswith(blocked):
                    raise ToolPolicyError("Sensitive file path is forbidden")
            elif blocked in normalized_lower:
                raise ToolPolicyError("Sensitive file path is forbidden")

    def inspect_tool_call(
        self,
        request: ToolCallRequest,
        session: SessionContext,
    ) -> ToolInspectionResult:
        """Validate and sanitize one agent tool call or raise ToolPolicyError."""
        if not isinstance(request, ToolCallRequest):
            try:
                request = ToolCallRequest.model_validate(request)
            except Exception as exc:
                raise ToolPolicyError("Invalid tool call request") from exc

        tool_name = request.tool_name
        if not isinstance(tool_name, str) or not tool_name:
            raise ToolPolicyError("tool_name must be a non-empty string")

        if tool_name.lower() in self.blocked_tools:
            raise ToolPolicyError(
                f"Tool is explicitly blocked: {tool_name}"
            )
        tool_config = self.allowed_tools.get(tool_name)
        if tool_config is None:
            raise ToolPolicyError(
                f"Tool is not allowlisted: {tool_name}"
            )
        if tool_config.get("enabled", True) is False:
            raise ToolPolicyError(
                f"Tool is disabled: {tool_name}"
            )

        payload_size = self._payload_size(request.arguments)
        if payload_size > self.max_payload_bytes:
            raise ToolPolicyError(
                f"Tool argument payload exceeds {self.max_payload_bytes} bytes"
            )

        sensitive = tool_config.get("sensitive", False) is True
        if sensitive and (not isinstance(session, SessionContext) or not session.is_verified):
            raise ToolPolicyError(
                "Sensitive tool calls require a verified session"
            )

        sanitized = self._validate_schema(
            tool_name,
            tool_config,
            request.arguments,
        )

        if tool_name == "send_email":
            self._validate_email_recipients(sanitized)
        elif tool_name == "read_file":
            path = sanitized.get("path")
            if not isinstance(path, str):
                raise ToolPolicyError("read_file.path must be a string")
            self._validate_read_file_path(path)
        elif tool_name == "sql_query":
            query = sanitized.get("query")
            if not isinstance(query, str):
                raise ToolPolicyError("sql_query.query must be a string")
            try:
                rewritten = self.tenant_guard.guard_query(query, session)
            except TenantIsolationError:
                raise
            except Exception as exc:
                raise ToolPolicyError(
                    f"SQL tool call rejected by tenant guard: {exc}"
                ) from exc
            sanitized["query"] = rewritten

        return ToolInspectionResult(
            allowed=True,
            tool_name=tool_name,
            sanitized_arguments=sanitized,
        )
