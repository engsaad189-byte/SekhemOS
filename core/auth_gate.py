from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from typing import Callable, Literal, Mapping

import jwt
import yaml
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .models import AuthenticationError, SessionContext


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"


def _decode_pem(value: str) -> str:
    return value.replace("\\n", "\n")


def hash_passphrase(plain: str) -> str:
    """Hash a passphrase using Argon2id with secure, explicit parameters."""
    if not isinstance(plain, str) or not plain:
        raise AuthenticationError("Passphrase must be a non-empty string")
    hasher = PasswordHasher(
        time_cost=3,
        memory_cost=65536,
        parallelism=2,
        hash_len=32,
        salt_len=16,
    )
    return hasher.hash(plain)


def verify_passphrase(plain: str, hashed: str) -> bool:
    """Constant-time Argon2 verification; malformed hashes return False."""
    if not isinstance(plain, str) or not isinstance(hashed, str):
        return False
    hasher = PasswordHasher(
        time_cost=3,
        memory_cost=65536,
        parallelism=2,
        hash_len=32,
        salt_len=16,
    )
    try:
        return hasher.verify(hashed, plain)
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


class AuthGate:
    """Zero-trust passphrase and cryptographic session authentication gate."""

    def __init__(
        self,
        rules_path: str | Path = DEFAULT_RULES_PATH,
        *,
        private_key: Ed25519PrivateKey | None = None,
        public_key: Ed25519PublicKey | None = None,
    ) -> None:
        self.rules_path = Path(rules_path)
        self.rules = self._load_rules(self.rules_path)
        auth_rules = self.rules.get("auth")
        if not isinstance(auth_rules, Mapping):
            raise AuthenticationError("config/rules.yaml auth section is invalid")

        otp_rules = auth_rules.get("otp_recovery")
        if not isinstance(otp_rules, Mapping):
            raise AuthenticationError("config/rules.yaml otp_recovery section is invalid")

        self.jwt_ttl_seconds = self._positive_int(auth_rules, "jwt_ttl_seconds", 900)
        self.max_failed_attempts = self._positive_int(
            auth_rules, "max_failed_attempts", 5
        )
        self.lockout_seconds = self._positive_int(
            auth_rules, "lockout_seconds", 900
        )
        self.otp_ttl_seconds = self._positive_int(
            otp_rules, "ttl_seconds", 300
        )
        self.otp_max_attempts = self._positive_int(
            otp_rules, "max_attempts", 3
        )

        self._password_hasher = PasswordHasher(
            time_cost=3,
            memory_cost=65536,
            parallelism=2,
            hash_len=32,
            salt_len=16,
        )
        self._failed_attempts: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}
        self._otp_store: dict[str, dict[str, object]] = {}
        self._otp_verify_times: dict[str, float] = {}

        self._private_key, self._public_key = self._load_or_generate_keys(
            private_key,
            public_key,
        )

    @staticmethod
    def _load_rules(path: Path) -> Mapping[str, object]:
        try:
            with path.open("r", encoding="utf-8") as rules_file:
                loaded = yaml.safe_load(rules_file)
        except (OSError, yaml.YAMLError) as exc:
            raise AuthenticationError(
                f"Unable to load authentication rules: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise AuthenticationError("Authentication rules must be a YAML mapping")
        return loaded

    @staticmethod
    def _positive_int(mapping: Mapping[str, object], key: str, default: int) -> int:
        value = mapping.get(key, default)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise AuthenticationError(
                f"Authentication rule {key} must be a positive integer"
            )
        return value

    def _load_or_generate_keys(
        self,
        private_key: Ed25519PrivateKey | None,
        public_key: Ed25519PublicKey | None,
    ) -> tuple[Ed25519PrivateKey, Ed25519PublicKey]:
        if private_key is not None:
            resolved_public = public_key or private_key.public_key()
            return private_key, resolved_public

        private_pem = os.getenv("AUTH_ED25519_PRIVATE_KEY")
        public_pem = os.getenv("AUTH_ED25519_PUBLIC_KEY")
        private_path = os.getenv("AUTH_ED25519_PRIVATE_KEY_PATH")
        public_path = os.getenv("AUTH_ED25519_PUBLIC_KEY_PATH")

        if private_pem:
            private = serialization.load_pem_private_key(
                _decode_pem(private_pem).encode("utf-8"),
                password=None,
            )
            if not isinstance(private, Ed25519PrivateKey):
                raise AuthenticationError("Configured private key is not Ed25519")
            resolved_public = (
                serialization.load_pem_public_key(
                    _decode_pem(public_pem).encode("utf-8")
                )
                if public_pem
                else private.public_key()
            )
            if not isinstance(resolved_public, Ed25519PublicKey):
                raise AuthenticationError("Configured public key is not Ed25519")
            return private, resolved_public

        if private_path:
            private = serialization.load_pem_private_key(
                Path(private_path).read_bytes(),
                password=None,
            )
            if not isinstance(private, Ed25519PrivateKey):
                raise AuthenticationError("Configured private key is not Ed25519")
            if public_key is not None:
                return private, public_key
            if public_path:
                resolved_public = serialization.load_pem_public_key(
                    Path(public_path).read_bytes()
                )
            elif public_pem:
                resolved_public = serialization.load_pem_public_key(
                    _decode_pem(public_pem).encode("utf-8")
                )
            else:
                resolved_public = private.public_key()
            if not isinstance(resolved_public, Ed25519PublicKey):
                raise AuthenticationError("Configured public key is not Ed25519")
            return private, resolved_public

        if public_key is not None:
            generated_private = Ed25519PrivateKey.generate()
            return generated_private, public_key

        generated_private = Ed25519PrivateKey.generate()
        return generated_private, generated_private.public_key()

    def issue_session_token(
        self,
        *,
        tenant_id: str,
        role: Literal["agent", "user", "admin", "service"],
        session_id: str,
        ttl_seconds: int | None = None,
    ) -> str:
        """Issue an EdDSA JWT for an explicitly verified identity."""
        if not tenant_id or tenant_id == "guest":
            raise AuthenticationError("Guest or empty tenants cannot mint verified sessions")
        if not session_id:
            raise AuthenticationError("session_id is required")

        lifetime = self.jwt_ttl_seconds if ttl_seconds is None else ttl_seconds
        if (
            not isinstance(lifetime, int)
            or isinstance(lifetime, bool)
            or lifetime <= 0
        ):
            raise AuthenticationError("Token TTL must be a positive integer")

        now = int(time.time())
        claims = {
            "tenant_id": tenant_id,
            "role": role,
            "session_id": session_id,
            "jti": session_id,
            "is_verified": True,
            "iat": now,
            "nbf": now,
            "exp": now + lifetime,
        }
        private_pem = self._private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        try:
            return jwt.encode(claims, private_pem, algorithm="EdDSA")
        except Exception as exc:
            raise AuthenticationError("Unable to sign session token") from exc

    def mint_session_token(
        self,
        session_id: str,
        tenant_id: str,
        role: Literal["agent", "user", "admin", "service"] = "agent",
        ttl_seconds: int | None = None,
    ) -> str:
        """Compatibility convenience signature for proxy integrations."""
        return self.issue_session_token(
            tenant_id=tenant_id,
            role=role,
            session_id=session_id,
            ttl_seconds=ttl_seconds,
        )

    def verify_session_token(self, token: str) -> SessionContext:
        """Strictly verify EdDSA signature and required verified-session claims."""
        if not isinstance(token, str) or not token:
            raise AuthenticationError("Session token is required")

        public_pem = self._public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        try:
            claims = jwt.decode(
                token,
                public_pem,
                algorithms=["EdDSA"],
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_iat": True,
                    "require": [
                        "exp",
                        "iat",
                        "nbf",
                        "tenant_id",
                        "role",
                        "session_id",
                        "is_verified",
                    ],
                },
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid or expired session token") from exc

        if claims.get("is_verified") is not True:
            raise AuthenticationError("Session token is not verified")
        if claims.get("tenant_id") in (None, "", "guest"):
            raise AuthenticationError("Session token has no valid tenant")
        if not isinstance(claims.get("session_id"), str) or not claims["session_id"]:
            raise AuthenticationError("Session token has no valid session_id")

        try:
            return SessionContext(
                tenant_id=claims["tenant_id"],
                is_verified=True,
                role=claims["role"],
                session_id=claims["session_id"],
            )
        except Exception as exc:
            raise AuthenticationError("Session token claims are invalid") from exc

    def create_guest_session(self, session_id: str) -> SessionContext:
        if not isinstance(session_id, str) or not session_id:
            raise AuthenticationError("Guest session_id is required")
        return SessionContext(
            tenant_id="guest",
            is_verified=False,
            role="user",
            session_id=session_id,
        )

    def verify_tenant_passphrase(
        self,
        tenant_id: str,
        plain: str,
        hashed: str,
    ) -> bool:
        """Verify a passphrase with per-tenant failure tracking and lockout."""
        if not isinstance(tenant_id, str) or not tenant_id:
            raise AuthenticationError("tenant_id is required")

        now = time.time()
        locked_until = self._locked_until.get(tenant_id)
        if locked_until is not None:
            if now < locked_until:
                raise AuthenticationError("Authentication temporarily locked")
            del self._locked_until[tenant_id]
            self._failed_attempts.pop(tenant_id, None)

        valid = verify_passphrase(plain, hashed)
        if valid:
            self._failed_attempts.pop(tenant_id, None)
            self._locked_until.pop(tenant_id, None)
            return True

        failures = self._failed_attempts.get(tenant_id, 0) + 1
        self._failed_attempts[tenant_id] = failures
        if failures >= self.max_failed_attempts:
            self._locked_until[tenant_id] = now + self.lockout_seconds
            self._failed_attempts.pop(tenant_id, None)
        return False

    def initiate_recovery(
        self,
        tenant_id: str,
        registered_contact_lookup: Callable[[str], str | None],
    ) -> dict:
        """Generate a recovery OTP only for a pre-registered tenant contact."""
        if not isinstance(tenant_id, str) or not tenant_id:
            raise AuthenticationError("tenant_id is required")
        if not callable(registered_contact_lookup):
            raise AuthenticationError("Registered contact lookup is required")

        generic_result: dict = {
            "status": "recovery_requested",
            "expires_in": self.otp_ttl_seconds,
        }
        try:
            contact = registered_contact_lookup(tenant_id)
        except Exception as exc:
            raise AuthenticationError("Recovery lookup failed") from exc

        if not isinstance(contact, str) or not contact:
            return generic_result

        otp = f"{secrets.randbelow(1_000_000):06d}"
        record = {
            "hash": self._password_hasher.hash(otp),
            "expires_at": time.time() + self.otp_ttl_seconds,
            "attempts": 0,
        }
        self._otp_store[tenant_id] = record
        self._otp_verify_times.pop(tenant_id, None)

        # Delivery to `contact` is deliberately outside this component's public API.
        # Integrations must send the OTP through an approved channel and never echo it.
        return generic_result

    def verify_recovery_otp(self, tenant_id: str, submitted_otp: str) -> bool:
        """Verify a 6-digit OTP with TTL, attempt limits, and single-use burn."""
        if not isinstance(tenant_id, str) or not tenant_id:
            raise AuthenticationError("tenant_id is required")

        now = time.time()
        record = self._otp_store.get(tenant_id)
        if record is None:
            return False
        if now >= float(record["expires_at"]):
            self._otp_store.pop(tenant_id, None)
            return False

        locked_until = self._locked_until.get(tenant_id)
        if locked_until is not None:
            if now < locked_until:
                return False
            del self._locked_until[tenant_id]

        valid_format = (
            isinstance(submitted_otp, str)
            and len(submitted_otp) == 6
            and submitted_otp.isascii()
            and submitted_otp.isdigit()
        )
        valid = False
        if valid_format:
            try:
                valid = self._password_hasher.verify(
                    str(record["hash"]),
                    submitted_otp,
                )
            except (VerifyMismatchError, InvalidHashError, VerificationError):
                valid = False

        if valid:
            self._otp_store.pop(tenant_id, None)
            self._otp_verify_times.pop(tenant_id, None)
            self._failed_attempts.pop(tenant_id, None)
            return True

        record["attempts"] = int(record["attempts"]) + 1
        if int(record["attempts"]) >= self.otp_max_attempts:
            self._otp_store.pop(tenant_id, None)
            self._locked_until[tenant_id] = now + self.lockout_seconds
        return False
