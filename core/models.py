from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SessionContext(BaseModel):
    """Verified identity and tenant binding for one agent/database operation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(..., min_length=1)
    is_verified: bool = False
    role: Literal["agent", "user", "admin", "service"] = "agent"
    session_id: str = Field(..., min_length=1)


class SecurityViolationError(Exception):
    """Base exception raised when an untrusted operation violates policy."""

    def __init__(self, message: str, *, code: str = "SECURITY_VIOLATION") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class TenantIsolationError(SecurityViolationError):
    """Raised when SQL or tenant context violates mandatory isolation policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="TENANT_ISOLATION_VIOLATION")


class AuthenticationError(SecurityViolationError):
    """Raised when authentication, session verification, or recovery is denied."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="AUTHENTICATION_ERROR")


class PromptInjectionError(SecurityViolationError):
    """Raised when untrusted data or agent communication violates policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="PROMPT_INJECTION_VIOLATION")


class RateLimitError(SecurityViolationError):
    """Raised when inter-agent or security-sensitive communication exceeds limits."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="RATE_LIMIT_VIOLATION")


class ToolPolicyError(SecurityViolationError):
    """Raised when an agent tool call violates the strict tool policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="TOOL_POLICY_VIOLATION")


class DLPViolationError(SecurityViolationError):
    """Raised when output or payload data violates deterministic DLP policy."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="DLP_VIOLATION")


class KillSwitchError(SecurityViolationError):
    """Raised when global, tenant, session, or IP enforcement is active."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="KILL_SWITCH_VIOLATION")


class ReplayAttackError(SecurityViolationError):
    """Raised when request replay or nonce-window validation fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="REPLAY_ATTACK_VIOLATION")


class RequestValidationError(SecurityViolationError):
    """Raised when HTTP or request payload structure is invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="REQUEST_VALIDATION_ERROR")
