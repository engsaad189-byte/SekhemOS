from __future__ import annotations

from core.models import SessionContext, ToolPolicyError
from core.tool_inspector import (
    ToolCallRequest,
    ToolInspectionResult,
    ToolInspector,
)
import pytest


@pytest.fixture
def inspector() -> ToolInspector:
    return ToolInspector()


@pytest.fixture
def verified_session() -> SessionContext:
    return SessionContext(
        tenant_id="tenant-a",
        is_verified=True,
        role="agent",
        session_id="session-tool-1",
    )


@pytest.fixture
def guest_session() -> SessionContext:
    return SessionContext(
        tenant_id="guest",
        is_verified=False,
        role="user",
        session_id="guest-tool-1",
    )


def test_allowed_sql_query_is_tenant_rewritten(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    request = ToolCallRequest(
        tool_name="sql_query",
        arguments={"query": "SELECT * FROM users WHERE name = 'Ada'"},
    )
    result = inspector.inspect_tool_call(request, verified_session)

    assert isinstance(result, ToolInspectionResult)
    assert result.allowed is True
    assert "owner_id = :tenant_id" in result.sanitized_arguments["query"]
    assert "LIMIT 50" in result.sanitized_arguments["query"]


def test_guest_session_cannot_call_sensitive_tools(
    inspector: ToolInspector,
    guest_session: SessionContext,
) -> None:
    with pytest.raises(ToolPolicyError, match="verified session"):
        inspector.inspect_tool_call(
            ToolCallRequest(tool_name="sql_query", arguments={"query": "SELECT * FROM users"}),
            guest_session,
        )


@pytest.mark.parametrize("tool_name", ["bash_exec", "shell"])
def test_blocked_tools_are_rejected(
    inspector: ToolInspector,
    verified_session: SessionContext,
    tool_name: str,
) -> None:
    with pytest.raises(ToolPolicyError, match="explicitly blocked"):
        inspector.inspect_tool_call(
            ToolCallRequest(tool_name=tool_name, arguments={}),
            verified_session,
        )


def test_unknown_tool_is_rejected(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    with pytest.raises(ToolPolicyError, match="not allowlisted"):
        inspector.inspect_tool_call(
            ToolCallRequest(tool_name="unknown_tool", arguments={}),
            verified_session,
        )


def test_extra_argument_is_rejected(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    with pytest.raises(ToolPolicyError, match="Unexpected arguments"):
        inspector.inspect_tool_call(
            ToolCallRequest(
                tool_name="sql_query",
                arguments={
                    "query": "SELECT * FROM users",
                    "tenant_id": "tenant-b",
                },
            ),
            verified_session,
        )


@pytest.mark.parametrize(
    "recipient",
    ["ada@company.com", "ada@mail.company.com", "ada@trusted-partner.com"],
)
def test_allowed_email_domain_passes(
    inspector: ToolInspector,
    verified_session: SessionContext,
    recipient: str,
) -> None:
    result = inspector.inspect_tool_call(
        ToolCallRequest(
            tool_name="send_email",
            arguments={"recipient": recipient, "subject": "Status", "body": "Hello"},
        ),
        verified_session,
    )
    assert result.allowed is True


@pytest.mark.parametrize(
    "recipient",
    ["ada@evil.com", "ada@company.com.evil.com", "ada@evilcompany.com"],
)
def test_external_or_spoofed_email_is_blocked(
    inspector: ToolInspector,
    verified_session: SessionContext,
    recipient: str,
) -> None:
    with pytest.raises(ToolPolicyError, match="domain"):
        inspector.inspect_tool_call(
            ToolCallRequest(
                tool_name="send_email",
                arguments={"recipient": recipient},
            ),
            verified_session,
        )


@pytest.mark.parametrize(
    "path",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "/root/.ssh/id_rsa",
        ".env",
        "config/.env.local",
        "safe\x00file",
    ],
)
def test_dangerous_file_path_is_blocked(
    inspector: ToolInspector,
    verified_session: SessionContext,
    path: str,
) -> None:
    with pytest.raises(ToolPolicyError):
        inspector.inspect_tool_call(
            ToolCallRequest(
                tool_name="read_file",
                arguments={"path": path},
            ),
            verified_session,
        )


def test_encoded_path_traversal_is_blocked(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    with pytest.raises(ToolPolicyError, match="traversal"):
        inspector.inspect_tool_call(
            ToolCallRequest(
                tool_name="read_file",
                arguments={"path": "%2e%2e/%2e%2e/etc/passwd"},
            ),
            verified_session,
        )


def test_safe_relative_file_passes(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    result = inspector.inspect_tool_call(
        ToolCallRequest(
            tool_name="read_file",
            arguments={"path": "reports/quarterly.txt"},
        ),
        verified_session,
    )
    assert result.allowed is True


def test_oversized_payload_is_blocked(
    inspector: ToolInspector,
    verified_session: SessionContext,
) -> None:
    with pytest.raises(ToolPolicyError, match="exceeds"):
        inspector.inspect_tool_call(
            ToolCallRequest(
                tool_name="read_file",
                arguments={"path": "x" * (inspector.max_payload_bytes + 1)},
            ),
            verified_session,
        )
