from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from .dlp_filter import DLPFilter


@dataclass(frozen=True)
class WebhookAdapter:
    """Minimal HTTPS webhook adapter without framework-specific dependencies."""

    url: str
    timeout_seconds: float = 3.0

    def send(self, payload: Mapping[str, object]) -> dict[str, object]:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return {"status": int(response.status)}


class SecurityToolRegistry:
    """In-memory 20-tool active defense registry and playbook engine."""

    TOOL_NAMES = (
        "block_ip_temporary",
        "revoke_session_jwt",
        "freeze_tenant_account",
        "quarantine_agent",
        "trigger_global_killswitch",
        "capture_forensic_snapshot",
        "send_siem_webhook",
        "send_admin_alert",
        "rotate_session_nonce",
        "downgrade_agent_permissions",
        "tarpit_delay_response",
        "emit_honeypot_response",
        "enforce_strict_mfa_challenge",
        "purge_untrusted_context_buffer",
        "log_sql_ast_violation",
        "export_ioc_blocklist",
        "snapshot_tool_call_trace",
        "enable_readonly_db_mode",
        "throttle_token_budget",
        "create_incident_ticket",
    )

    def __init__(
        self,
        dlp: DLPFilter | None = None,
        siem_hook: Callable[[Mapping[str, object]], Mapping[str, object]] | None = None,
        admin_hook: Callable[[Mapping[str, object]], Mapping[str, object]] | None = None,
        ticket_hook: Callable[[Mapping[str, object]], Mapping[str, object]] | None = None,
    ) -> None:
        self.dlp = dlp or DLPFilter()
        self.siem_hook = siem_hook
        self.admin_hook = admin_hook
        self.ticket_hook = ticket_hook

        self.execution_counts: dict[str, int] = {name: 0 for name in self.TOOL_NAMES}
        self.blocked_ips_until: dict[str, float] = {}
        self.revoked_jtis: set[str] = set()
        self.revoked_sessions: set[str] = set()
        self.frozen_tenants_until: dict[str, float] = {}
        self.quarantined_routes: set[tuple[str, str]] = set()
        self.global_killswitch = False
        self.nonce_rotations: set[str] = set()
        self.readonly_tenants: set[str] = set()
        self.readonly_sessions: set[str] = set()
        self.mfa_sessions: set[str] = set()
        self.purged_sessions: set[str] = set()
        self.token_budgets: dict[str, int] = {}
        self.tarpit_seconds: dict[str, float] = {}
        self.forensic_snapshots: list[dict[str, object]] = []
        self.sql_violations: list[dict[str, object]] = []
        self.tool_traces: list[dict[str, object]] = []
        self.ioc_feed: dict[str, set[str]] = defaultdict(set)
        self.incident_tickets: list[dict[str, object]] = []
        self._playbook_executions: list[dict[str, object]] = []

        self.playbooks: dict[str, tuple[str, ...]] = {
            "SQL_INJECTION": (
                "log_sql_ast_violation",
                "revoke_session_jwt",
                "freeze_tenant_account",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
            "PROMPT_INJECTION": (
                "capture_forensic_snapshot",
                "purge_untrusted_context_buffer",
                "create_incident_ticket",
            ),
            "CROSS_TENANT_IDOR": (
                "revoke_session_jwt",
                "freeze_tenant_account",
                "enable_readonly_db_mode",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
            "REPLAY_ATTACK": (
                "revoke_session_jwt",
                "rotate_session_nonce",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
            "BURP_PARAMETER_POLLUTION": (
                "block_ip_temporary",
                "tarpit_delay_response",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
            "DLP_SECRET_LEAK": (
                "capture_forensic_snapshot",
                "purge_untrusted_context_buffer",
                "create_incident_ticket",
            ),
            "BRUTE_FORCE": (
                "block_ip_temporary",
                "tarpit_delay_response",
                "freeze_tenant_account",
                "create_incident_ticket",
            ),
            "TOOL_POLICY_VIOLATION": (
                "downgrade_agent_permissions",
                "revoke_session_jwt",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
            "RATE_LIMIT_EXCEEDED": (
                "throttle_token_budget",
                "tarpit_delay_response",
                "capture_forensic_snapshot",
            ),
            "TOKEN_BUDGET_EXCEEDED": (
                "throttle_token_budget",
                "capture_forensic_snapshot",
                "create_incident_ticket",
            ),
        }

    def _record(self, tool_name: str) -> None:
        self.execution_counts[tool_name] = self.execution_counts.get(tool_name, 0) + 1

    def block_ip_temporary(self, ip: str, ttl_seconds: int = 900, **_: object) -> dict[str, object]:
        self._record("block_ip_temporary")
        self.blocked_ips_until[ip] = time.monotonic() + max(1, ttl_seconds)
        self.ioc_feed["ip"].add(ip)
        return {"ip": ip, "ttl_seconds": ttl_seconds}

    def revoke_session_jwt(self, jti: str | None = None, session_id: str | None = None, **_: object) -> dict[str, object]:
        self._record("revoke_session_jwt")
        if jti:
            self.revoked_jtis.add(jti)
        if session_id:
            self.revoked_sessions.add(session_id)
        return {"jti": jti, "session_id": session_id}

    def freeze_tenant_account(self, tenant_id: str, ttl_seconds: int = 900, **_: object) -> dict[str, object]:
        self._record("freeze_tenant_account")
        self.frozen_tenants_until[tenant_id] = time.monotonic() + max(1, ttl_seconds)
        return {"tenant_id": tenant_id, "ttl_seconds": ttl_seconds}

    def quarantine_agent(self, source_agent: str, target_agent: str | None = None, **_: object) -> dict[str, object]:
        self._record("quarantine_agent")
        if target_agent:
            self.quarantined_routes.add((source_agent, target_agent))
        else:
            self.ioc_feed["agent"].add(source_agent)
        return {"source_agent": source_agent, "target_agent": target_agent}

    def trigger_global_killswitch(self, reason: str = "security incident", **_: object) -> dict[str, object]:
        self._record("trigger_global_killswitch")
        self.global_killswitch = True
        return {"active": True, "reason": reason}

    def capture_forensic_snapshot(self, context: Mapping[str, object] | None = None, **_: object) -> dict[str, object]:
        self._record("capture_forensic_snapshot")
        raw = dict(context or {})
        safe = self.dlp.sanitize_payload(raw)
        snapshot = {
            "timestamp": int(time.time()),
            "context": safe,
            "tool_ids": ["capture_forensic_snapshot"],
        }
        self.forensic_snapshots.append(snapshot)
        return snapshot

    def send_siem_webhook(self, payload: Mapping[str, object] | None = None, **_: object) -> dict[str, object]:
        self._record("send_siem_webhook")
        safe = self.dlp.sanitize_payload(dict(payload or {}))
        if self.siem_hook:
            return dict(self.siem_hook(safe))
        return {"dispatched": False, "reason": "no_adapter"}

    def send_admin_alert(self, payload: Mapping[str, object] | None = None, **_: object) -> dict[str, object]:
        self._record("send_admin_alert")
        safe = self.dlp.sanitize_payload(dict(payload or {}))
        if self.admin_hook:
            return dict(self.admin_hook(safe))
        return {"dispatched": False, "reason": "no_adapter"}

    def rotate_session_nonce(self, session_id: str, **_: object) -> dict[str, object]:
        self._record("rotate_session_nonce")
        self.nonce_rotations.add(session_id)
        return {"session_id": session_id, "rotated": True}

    def downgrade_agent_permissions(self, session_id: str, **_: object) -> dict[str, object]:
        self._record("downgrade_agent_permissions")
        self.readonly_sessions.add(session_id)
        return {"session_id": session_id, "mode": "read_only"}

    def tarpit_delay_response(self, ip: str, seconds: float = 1.0, **_: object) -> dict[str, object]:
        self._record("tarpit_delay_response")
        bounded = min(5.0, max(0.05, seconds))
        self.tarpit_seconds[ip] = bounded
        return {"ip": ip, "seconds": bounded}

    def emit_honeypot_response(self, request_id: str, **_: object) -> dict[str, object]:
        self._record("emit_honeypot_response")
        return {"request_id": request_id, "decoy": True}

    def enforce_strict_mfa_challenge(self, session_id: str, **_: object) -> dict[str, object]:
        self._record("enforce_strict_mfa_challenge")
        self.mfa_sessions.add(session_id)
        return {"session_id": session_id, "mfa_required": True}

    def purge_untrusted_context_buffer(self, session_id: str, **_: object) -> dict[str, object]:
        self._record("purge_untrusted_context_buffer")
        self.purged_sessions.add(session_id)
        return {"session_id": session_id, "purged": True}

    def log_sql_ast_violation(self, context: Mapping[str, object] | None = None, **_: object) -> dict[str, object]:
        self._record("log_sql_ast_violation")
        safe = self.dlp.sanitize_payload(dict(context or {}))
        entry = {"timestamp": int(time.time()), "ast_violation": safe}
        self.sql_violations.append(entry)
        return entry

    def export_ioc_blocklist(self, **_: object) -> dict[str, object]:
        self._record("export_ioc_blocklist")
        feed = {kind: sorted(values) for kind, values in self.ioc_feed.items()}
        feed_path = Path("/tmp/ai_firewall_ioc.json")
        feed_path.write_text(json.dumps(feed, sort_keys=True), encoding="utf-8")
        return {"feed": feed, "path": str(feed_path)}

    def snapshot_tool_call_trace(self, trace: list[object] | None = None, **_: object) -> dict[str, object]:
        self._record("snapshot_tool_call_trace")
        safe = self.dlp.sanitize_payload(trace or [])
        entry = {"timestamp": int(time.time()), "trace": safe}
        self.tool_traces.append(entry)
        return entry

    def enable_readonly_db_mode(self, tenant_id: str | None = None, session_id: str | None = None, **_: object) -> dict[str, object]:
        self._record("enable_readonly_db_mode")
        if tenant_id:
            self.readonly_tenants.add(tenant_id)
        if session_id:
            self.readonly_sessions.add(session_id)
        return {"tenant_id": tenant_id, "session_id": session_id, "readonly": True}

    def throttle_token_budget(self, session_id: str, max_tokens: int = 256, **_: object) -> dict[str, object]:
        self._record("throttle_token_budget")
        self.token_budgets[session_id] = max(32, min(256, max_tokens))
        return {"session_id": session_id, "max_tokens": self.token_budgets[session_id]}

    def create_incident_ticket(self, context: Mapping[str, object] | None = None, **_: object) -> dict[str, object]:
        self._record("create_incident_ticket")
        ticket = {
            "title": "AI Firewall Security Incident",
            "summary": "Deterministic security violation detected",
            "context": self.dlp.sanitize_payload(dict(context or {})),
        }
        if self.ticket_hook:
            ticket["adapter_result"] = dict(self.ticket_hook(ticket))
        self.incident_tickets.append(ticket)
        return ticket

    def trigger_playbooks(
        self,
        event_type: str,
        severity: str,
        context: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        tools = self.playbooks.get(event_type)
        if tools is None:
            tools = ("capture_forensic_snapshot", "create_incident_ticket")
        payload = dict(context or {})
        payload["severity"] = severity
        payload["event_type"] = event_type
        results: dict[str, object] = {}
        for tool_name in tools:
            method = getattr(self, tool_name)
            tool_context = dict(payload)
            ip = tool_context.get("ip")
            tenant_id = tool_context.get("tenant_id")
            session_id = tool_context.get("session_id")
            jti = tool_context.get("jti")
            kwargs: dict[str, object] = {}
            if tool_name == "block_ip_temporary":
                kwargs["ip"] = str(ip or "unknown")
            elif tool_name == "revoke_session_jwt":
                kwargs["jti"] = str(jti) if jti else None
                kwargs["session_id"] = str(session_id) if session_id else None
            elif tool_name in {"freeze_tenant_account", "enable_readonly_db_mode"}:
                kwargs["tenant_id"] = str(tenant_id or "unknown")
            elif tool_name in {
                "rotate_session_nonce",
                "downgrade_agent_permissions",
                "enforce_strict_mfa_challenge",
                "purge_untrusted_context_buffer",
                "throttle_token_budget",
            }:
                kwargs["session_id"] = str(session_id or "unknown")
            elif tool_name in {"capture_forensic_snapshot", "log_sql_ast_violation", "create_incident_ticket"}:
                kwargs["context"] = tool_context
            elif tool_name == "tarpit_delay_response":
                kwargs["ip"] = str(ip or "unknown")
            elif tool_name == "snapshot_tool_call_trace":
                kwargs["trace"] = payload.get("trace") if isinstance(payload.get("trace"), list) else []
            elif tool_name == "quarantine_agent":
                if payload.get("source_agent"):
                    kwargs["source_agent"] = str(payload["source_agent"])
                    if payload.get("target_agent"):
                        kwargs["target_agent"] = str(payload["target_agent"])
            if tool_name in {"send_siem_webhook", "send_admin_alert"}:
                kwargs["payload"] = tool_context
            results[tool_name] = method(**kwargs)
        entry = {"event_type": event_type, "severity": severity, "tools": list(tools), "results": results}
        self._playbook_executions.append(entry)
        return entry
