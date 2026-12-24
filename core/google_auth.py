from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .auth_gate import AuthGate
from .models import AuthenticationError


class GoogleOAuthError(RuntimeError):
    """Sanitized OAuth error that never includes upstream response content."""


class GoogleOAuthPKCE:
    REDIRECT_URI = "http://127.0.0.1:8000/auth/google/callback"
    AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
    TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
    USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"
    _ENV_NAMES = frozenset({"GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"})

    def __init__(
        self,
        auth_gate: AuthGate,
        *,
        env_path: str | Path | None = None,
        client: httpx.Client | None = None,
        state_ttl_seconds: int = 600,
        max_pending_states: int = 2000,
    ) -> None:
        if not 30 <= state_ttl_seconds <= 1800 or max_pending_states < 1:
            raise ValueError("OAuth state limits are invalid")
        self.auth_gate = auth_gate
        self.env_path = Path(env_path or Path(__file__).resolve().parent.parent / ".env")
        file_values = self._read_env_file(self.env_path)
        self.client_id = os.getenv("GOOGLE_CLIENT_ID", file_values.get("GOOGLE_CLIENT_ID", "")).strip()
        self.client_secret = os.getenv("GOOGLE_CLIENT_SECRET", file_values.get("GOOGLE_CLIENT_SECRET", "")).strip()
        self.configured = bool(self.client_id and self.client_secret)
        self.state_ttl_seconds = state_ttl_seconds
        self.max_pending_states = max_pending_states
        self._states: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._consumed: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.RLock()
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(8.0, connect=3.0),
            follow_redirects=False,
        )
        self._owns_client = client is None

    @classmethod
    def _read_env_file(cls, path: Path) -> dict[str, str]:
        values: dict[str, str] = {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return values
        except OSError:
            raise GoogleOAuthError("OAuth environment file is unreadable") from None
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            name = name.strip()
            if name not in cls._ENV_NAMES:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if "\x00" not in value and len(value) <= 4096:
                values[name] = value
        return values

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def get_status(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "provider": "google",
            "redirect_uri": self.REDIRECT_URI,
            "local_dev_mode": not self.configured,
        }

    def begin_login(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "configured": False,
                "local_dev_mode": True,
                "authorization_url": None,
            }
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).decode("ascii").rstrip("=")
        expires_at = time.monotonic() + self.state_ttl_seconds
        with self._lock:
            self._purge_locked()
            while len(self._states) >= self.max_pending_states:
                self._states.popitem(last=False)
            self._states[state] = (verifier, expires_at)
        query = urlencode({
            "client_id": self.client_id,
            "redirect_uri": self.REDIRECT_URI,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "access_type": "online",
            "prompt": "select_account",
        })
        return {
            "configured": True,
            "local_dev_mode": False,
            "authorization_url": f"{self.AUTHORIZATION_ENDPOINT}?{query}",
        }

    def _purge_locked(self) -> None:
        now = time.monotonic()
        for state, (_, expires_at) in list(self._states.items()):
            if expires_at <= now:
                self._states.pop(state, None)
        for state, expires_at in list(self._consumed.items()):
            if expires_at <= now:
                self._consumed.pop(state, None)

    def complete_login(self, code: str, state: str) -> dict[str, str]:
        if not self.configured:
            raise GoogleOAuthError("Google OAuth is not configured")
        if not code or len(code) > 4096 or not state or len(state) > 256:
            raise AuthenticationError("OAuth callback parameters are invalid")
        with self._lock:
            self._purge_locked()
            if state in self._consumed:
                raise AuthenticationError("OAuth state was already used")
            pending = self._states.pop(state, None)
            if pending is None:
                raise AuthenticationError("OAuth state is invalid or expired")
            verifier, expires_at = pending
            if expires_at <= time.monotonic():
                raise AuthenticationError("OAuth state is invalid or expired")
            self._consumed[state] = time.monotonic() + self.state_ttl_seconds
            while len(self._consumed) > self.max_pending_states:
                self._consumed.popitem(last=False)

        try:
            token_response = self._client.post(
                self.TOKEN_ENDPOINT,
                data={
                    "code": code,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": self.REDIRECT_URI,
                    "grant_type": "authorization_code",
                    "code_verifier": verifier,
                },
                headers={"Accept": "application/json"},
            )
            if token_response.status_code != 200:
                raise GoogleOAuthError("Google token exchange failed")
            token_data = token_response.json()
            access_token = token_data.get("access_token") if isinstance(token_data, dict) else None
            if not isinstance(access_token, str) or not access_token or len(access_token) > 8192:
                raise GoogleOAuthError("Google token exchange returned invalid credentials")
            user_response = self._client.get(
                self.USERINFO_ENDPOINT,
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
            )
            if user_response.status_code != 200:
                raise GoogleOAuthError("Google identity verification failed")
            identity = user_response.json()
        except GoogleOAuthError:
            raise
        except (httpx.HTTPError, ValueError):
            raise GoogleOAuthError("Google OAuth request failed") from None

        subject = identity.get("sub") if isinstance(identity, dict) else None
        if (
            not isinstance(subject, str)
            or not subject
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", subject)
            or identity.get("email_verified") is not True
        ):
            raise GoogleOAuthError("Google identity is invalid")
        tenant_id = f"google:{subject}"
        session_id = secrets.token_urlsafe(24)
        try:
            local_token = self.auth_gate.issue_session_token(
                tenant_id=tenant_id,
                role="user",
                session_id=session_id,
            )
        except Exception:
            raise GoogleOAuthError("Local session could not be issued") from None
        return {
            "access_token": local_token,
            "token_type": "Bearer",
            "tenant_id": tenant_id,
            "session_id": session_id,
        }
