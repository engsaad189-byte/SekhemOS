from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import core.auth_gate as auth_module
from core.auth_gate import (
    AuthGate,
    hash_passphrase,
    verify_passphrase,
)
from core.models import AuthenticationError, SessionContext, TenantIsolationError
from core.tenant_guard import TenantGuard


@pytest.fixture
def gate() -> AuthGate:
    return AuthGate()


def test_argon2id_hash_and_valid_verification() -> None:
    hashed = hash_passphrase("correct horse battery staple")
    assert hashed.startswith("$argon2id$")
    assert verify_passphrase("correct horse battery staple", hashed)


def test_argon2id_invalid_verification() -> None:
    hashed = hash_passphrase("correct horse battery staple")
    assert not verify_passphrase("wrong passphrase", hashed)
    assert not verify_passphrase("correct horse battery staple", "not-a-valid-hash")


def test_issue_and_verify_session_token(gate: AuthGate) -> None:
    token = gate.issue_session_token(
        tenant_id="tenant-a",
        role="agent",
        session_id="session-123",
        ttl_seconds=60,
    )
    session = gate.verify_session_token(token)

    assert isinstance(session, SessionContext)
    assert session.tenant_id == "tenant-a"
    assert session.is_verified is True
    assert session.role == "agent"
    assert session.session_id == "session-123"

    rewritten = TenantGuard().guard_query(
        "SELECT * FROM users WHERE name = 'Ada'",
        session,
    )
    assert "owner_id = :tenant_id" in rewritten


def test_tampered_token_is_rejected(gate: AuthGate) -> None:
    token = gate.issue_session_token(
        tenant_id="tenant-a",
        role="user",
        session_id="session-123",
    )
    header, payload, signature = token.split(".")
    replacement = "A" if payload[0] != "A" else "B"
    tampered_payload = replacement + payload[1:]
    tampered = ".".join((header, tampered_payload, signature))
    with pytest.raises(AuthenticationError, match="Invalid or expired"):
        gate.verify_session_token(tampered)


def test_expired_token_is_rejected(gate: AuthGate) -> None:
    token = gate.issue_session_token(
        tenant_id="tenant-a",
        role="agent",
        session_id="session-123",
        ttl_seconds=1,
    )
    time.sleep(1.1)
    with pytest.raises(AuthenticationError, match="Invalid or expired"):
        gate.verify_session_token(token)


def test_alg_none_token_is_rejected(gate: AuthGate) -> None:
    private_key = Ed25519PrivateKey.generate()
    none_token = jwt.encode(
        {
            "tenant_id": "tenant-a",
            "role": "agent",
            "session_id": "session-123",
            "is_verified": True,
            "iat": int(time.time()),
            "nbf": int(time.time()),
            "exp": int(time.time()) + 60,
        },
        key="",
        algorithm="none",
    )
    assert private_key is not None
    with pytest.raises(AuthenticationError, match="Invalid or expired"):
        gate.verify_session_token(none_token)


def test_unverified_guest_is_blocked_by_tenant_guard(gate: AuthGate) -> None:
    guest = gate.create_guest_session("guest-session")
    assert guest.tenant_id == "guest"
    assert guest.is_verified is False
    assert guest.role == "user"

    with pytest.raises(TenantIsolationError, match="not verified"):
        TenantGuard().guard_query("SELECT * FROM users", guest)


def test_recovery_valid_otp_is_successful_and_burned(
    gate: AuthGate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_module.secrets, "randbelow", lambda upper_bound: 123456)
    result = gate.initiate_recovery(
        "tenant-a",
        lambda tenant_id: "registered@example.com",
    )
    assert result["status"] == "recovery_requested"
    assert gate.verify_recovery_otp("tenant-a", "123456") is True
    assert gate.verify_recovery_otp("tenant-a", "123456") is False


def test_recovery_unknown_tenant_is_non_enumerating(gate: AuthGate) -> None:
    result = gate.initiate_recovery(
        "unknown-tenant",
        lambda tenant_id: None,
    )
    assert result == {
        "status": "recovery_requested",
        "expires_in": gate.otp_ttl_seconds,
    }
    assert gate.verify_recovery_otp("unknown-tenant", "123456") is False


def test_recovery_expired_otp(
    gate: AuthGate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_module.secrets, "randbelow", lambda upper_bound: 111111)
    gate.initiate_recovery("tenant-a", lambda tenant_id: "phone")
    record = gate._otp_store["tenant-a"]
    record["expires_at"] = time.time() - 1

    assert gate.verify_recovery_otp("tenant-a", "111111") is False
    assert "tenant-a" not in gate._otp_store


def test_recovery_wrong_otp_increments_attempts(
    gate: AuthGate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_module.secrets, "randbelow", lambda upper_bound: 222222)
    gate.initiate_recovery("tenant-a", lambda tenant_id: "phone")

    assert gate.verify_recovery_otp("tenant-a", "000000") is False
    assert gate._otp_store["tenant-a"]["attempts"] == 1


def test_recovery_three_failures_burn_and_lock(
    gate: AuthGate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_module.secrets, "randbelow", lambda upper_bound: 333333)
    gate.initiate_recovery("tenant-a", lambda tenant_id: "phone")

    assert gate.verify_recovery_otp("tenant-a", "000001") is False
    assert gate.verify_recovery_otp("tenant-a", "000002") is False
    assert gate.verify_recovery_otp("tenant-a", "000003") is False
    assert "tenant-a" not in gate._otp_store
    assert gate.verify_recovery_otp("tenant-a", "333333") is False


def test_recovery_rejects_malformed_otp(
    gate: AuthGate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth_module.secrets, "randbelow", lambda upper_bound: 444444)
    gate.initiate_recovery("tenant-a", lambda tenant_id: "phone")
    assert gate.verify_recovery_otp("tenant-a", "１２３４５６") is False
    assert gate._otp_store["tenant-a"]["attempts"] == 1


def test_passphrase_failure_lockout(gate: AuthGate) -> None:
    hashed = hash_passphrase("correct")

    for _ in range(gate.max_failed_attempts - 1):
        assert gate.verify_tenant_passphrase("tenant-a", "wrong", hashed) is False
    assert gate.verify_tenant_passphrase("tenant-a", "wrong", hashed) is False

    with pytest.raises(AuthenticationError, match="temporarily locked"):
        gate.verify_tenant_passphrase("tenant-a", "correct", hashed)


def test_successful_passphrase_resets_attempts(gate: AuthGate) -> None:
    hashed = hash_passphrase("correct")
    assert gate.verify_tenant_passphrase("tenant-a", "wrong", hashed) is False
    assert gate.verify_tenant_passphrase("tenant-a", "correct", hashed) is True
    assert gate._failed_attempts.get("tenant-a", 0) == 0
