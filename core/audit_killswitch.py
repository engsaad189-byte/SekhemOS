from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Mapping

from .dlp_filter import DLPFilter
from .models import KillSwitchError, ReplayAttackError


class AuditKillSwitch:
    """Sanitized append-only audit log, replay cache, and kill-switch engine."""

    def __init__(
        self,
        dlp: DLPFilter | None = None,
        audit_log_path: str | Path = "/tmp/ai_firewall_audit.jsonl",
        replay_window_seconds: int = 300,
        ring_capacity: int = 500,
        violation_threshold: int = 5,
    ) -> None:
        self.dlp = dlp or DLPFilter()
        self.audit_log_path = Path(audit_log_path)
        self.replay_window_seconds = replay_window_seconds
        self.ring_capacity = ring_capacity
        self.violation_threshold = violation_threshold
        self._ring: deque[dict[str, object]] = deque(maxlen=ring_capacity)
        self._nonce_cache: dict[str, float] = {}
        self._global_active = False
        self._tenant_locks: dict[str, float] = {}
        self._session_locks: dict[str, float] = {}
        self._ip_locks: dict[str, float] = {}
        self._violation_windows: dict[tuple[str, str], list[float]] = {}
        self._lock = threading.RLock()
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def check_request_nonce(
        self,
        nonce: str | None,
        timestamp: str | None,
        *,
        now: float | None = None,
    ) -> None:
        if not isinstance(nonce, str) or len(nonce) < 16 or len(nonce) > 128:
            raise ReplayAttackError("Missing or invalid request nonce")
        if not isinstance(timestamp, str):
            raise ReplayAttackError("Missing or invalid request timestamp")
        try:
            unix_timestamp = int(timestamp)
        except (TypeError, ValueError) as exc:
            raise ReplayAttackError("Missing or invalid request timestamp") from exc

        current = time.time() if now is None else now
        if unix_timestamp > int(current) + 30:
            raise ReplayAttackError("Request timestamp is outside the replay window")
        if unix_timestamp < int(current) - self.replay_window_seconds:
            raise ReplayAttackError("Request timestamp is outside the replay window")

        expires = unix_timestamp + self.replay_window_seconds
        with self._lock:
            stale = [
                cached_nonce
                for cached_nonce, cached_expiry in self._nonce_cache.items()
                if cached_expiry <= current
            ]
            for cached_nonce in stale:
                self._nonce_cache.pop(cached_nonce, None)
            if nonce in self._nonce_cache:
                raise ReplayAttackError("Request nonce replay detected")
            self._nonce_cache[nonce] = expires

    def activate_killswitch(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise KillSwitchError("Kill-switch reason is required")
        with self._lock:
            self._global_active = True
        self.record_event(
            "KILL_SWITCH_ACTIVATED",
            "critical",
            {"reason": reason},
        )

    def deactivate_killswitch(self) -> None:
        with self._lock:
            self._global_active = False
        self.record_event(
            "KILL_SWITCH_DEACTIVATED",
            "high",
            {},
        )

    def is_global_active(self) -> bool:
        with self._lock:
            return self._global_active

    def lock_tenant(self, tenant_id: str, ttl_seconds: int = 900) -> None:
        with self._lock:
            self._tenant_locks[tenant_id] = time.monotonic() + max(1, ttl_seconds)

    def lock_session(self, session_id: str, ttl_seconds: int = 900) -> None:
        with self._lock:
            self._session_locks[session_id] = time.monotonic() + max(1, ttl_seconds)

    def lock_ip(self, ip: str, ttl_seconds: int = 900) -> None:
        with self._lock:
            self._ip_locks[ip] = time.monotonic() + max(1, ttl_seconds)

    def _active_lock(self, mapping: Mapping[str, float], key: str) -> bool:
        with self._lock:
            expires = mapping.get(key)
            if expires is None:
                return False
            if expires <= time.monotonic():
                mapping.pop(key, None)
                return False
            return True

    def check_killswitch(
        self,
        *,
        ip: str | None = None,
        tenant_id: str | None = None,
        session_id: str | None = None,
        allow_global_recovery: bool = False,
    ) -> None:
        if self.is_global_active() and not allow_global_recovery:
            raise KillSwitchError("Global kill switch is active")
        if ip and self._active_lock(self._ip_locks, ip):
            raise KillSwitchError("Source IP is blocked")
        if tenant_id and self._active_lock(self._tenant_locks, tenant_id):
            raise KillSwitchError("Tenant account is locked")
        if session_id and self._active_lock(self._session_locks, session_id):
            raise KillSwitchError("Session is locked")

    def register_violation(
        self,
        scope: str,
        scope_id: str,
        *,
        ip: str | None = None,
        tenant_id: str | None = None,
        session_id: str | None = None,
        severity: str = "high",
        now: float | None = None,
    ) -> bool:
        current = time.monotonic() if now is None else now
        key = (scope, scope_id)
        with self._lock:
            window = self._violation_windows.setdefault(key, [])
            window[:] = [timestamp for timestamp in window if current - timestamp <= 300]
            window.append(current)
            escalated = len(window) >= self.violation_threshold
            if escalated:
                if scope == "global":
                    self._global_active = True
                elif scope == "tenant" and tenant_id:
                    self._tenant_locks[tenant_id] = current + 900
                elif scope == "session" and session_id:
                    self._session_locks[session_id] = current + 900
                elif scope == "ip" and ip:
                    self._ip_locks[ip] = current + 900
        if escalated:
            self.record_event(
                "AUTOMATIC_KILL_SWITCH_ESCALATION",
                "critical",
                {
                    "scope": scope,
                    "ip": ip,
                    "tenant_id": tenant_id,
                    "session_id": session_id,
                    "severity": severity,
                },
            )
        return escalated

    def record_event(
        self,
        event_type: str,
        severity: str,
        context: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        safe_context = self.dlp.sanitize_payload(dict(context or {}))
        entry: dict[str, object] = {
            "timestamp": int(time.time()),
            "event_type": event_type,
            "severity": severity,
            "context": safe_context,
        }
        with self._lock:
            self._ring.append(entry)
            try:
                line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
                with self.audit_log_path.open("a", encoding="utf-8") as audit_file:
                    audit_file.write(line + "\n")
            except OSError:
                # The bounded ring remains usable if disk logging is unavailable.
                pass
        return entry

    def recent_entries(self, limit: int = 100) -> list[dict[str, object]]:
        safe_limit = max(1, min(limit, self.ring_capacity))
        with self._lock:
            entries = list(self._ring)[-safe_limit:]
        return [dict(entry) for entry in entries]
