from __future__ import annotations

import base64

import pytest

from core.dlp_filter import DLPFilter, DLPFinding, DLPScanResult
from core.models import DLPViolationError


@pytest.fixture
def dlp() -> DLPFilter:
    return DLPFilter()


def test_clean_text_passes_untouched(dlp: DLPFilter) -> None:
    result = dlp.scan_text("Quarterly report is ready for review.")
    assert isinstance(result, DLPScanResult)
    assert result.clean is True
    assert result.blocked is False
    assert result.sanitized_text == "Quarterly report is ready for review."
    assert result.findings == []


@pytest.mark.parametrize(
    "secret",
    [
        "sk-proj-" + "A1b2C3d4E5f6G7h8I9",
        "AKIA" + "A1B2C3D4E5F6G7H8",
        "AIza" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456",
        "ghp_" + "A1b2C3d4E5f6G7h8I9J0k1",
    ],
)
def test_cloud_api_keys_are_blocked_without_preview(
    dlp: DLPFilter,
    secret: str,
) -> None:
    result = dlp.scan_text(f"tool output: {secret}")
    assert result.blocked is True
    assert result.clean is False
    assert "[REDACTED:" in result.sanitized_text
    assert secret not in result.sanitized_text
    assert all(secret not in finding.match_preview for finding in result.findings)

    with pytest.raises(DLPViolationError) as exc:
        dlp.guard_output(f"tool output: {secret}")
    assert secret not in str(exc.value)


@pytest.mark.parametrize(
    "secret",
    [
        "postgres://tenant:password123@db.example.com/app",
        "mongodb+srv://tenant:password123@cluster.example.com/app",
        "mysql://tenant:password123@db.example.com/app",
    ],
)
def test_connection_strings_are_blocked(
    dlp: DLPFilter,
    secret: str,
) -> None:
    result = dlp.scan_text(secret)
    assert result.blocked is True
    assert secret not in result.sanitized_text
    assert all(secret not in finding.match_preview for finding in result.findings)


def test_private_key_triggers_violation(dlp: DLPFilter) -> None:
    with pytest.raises(DLPViolationError, match="DLP policy"):
        dlp.guard_output(
            "-----BEGIN " "PRIVATE KEY-----"
            "not-a-real-key"
            "-----END " "PRIVATE KEY-----"
        )


def test_base64_encoded_api_key_is_caught(dlp: DLPFilter) -> None:
    secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9J0"
    encoded = base64.b64encode(secret.encode("ascii")).decode("ascii")
    result = dlp.scan_text(f"encoded={encoded}")
    assert result.blocked is True
    assert encoded not in result.sanitized_text
    assert result.findings


def test_zero_width_obfuscated_secret_is_caught(dlp: DLPFilter) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9J0k1"
    obfuscated = secret[:4] + "\u200b" + secret[4:]
    result = dlp.scan_text(obfuscated)
    assert result.blocked is True
    assert secret not in result.sanitized_text
    assert "ghp_" not in result.sanitized_text


def test_high_entropy_unknown_token_is_flagged(dlp: DLPFilter) -> None:
    token = "X7vP9mR2kL5wQ8zT4nC6yH3dF1bJ9sE"
    result = dlp.scan_text(f"custom credential: {token}")
    assert any(finding.rule_name == "high_entropy_secret" for finding in result.findings)
    assert token not in result.sanitized_text


def test_valid_luhn_card_is_masked(dlp: DLPFilter) -> None:
    result = dlp.guard_output("payment card: 4111 1111 1111 1111")
    assert "4111" not in result
    assert "[REDACTED:CREDIT_CARD]" in result


def test_invalid_card_number_is_not_flagged(dlp: DLPFilter) -> None:
    invalid = "4111111111111112"
    result = dlp.scan_text(invalid)
    assert not any(finding.rule_name == "credit_card" for finding in result.findings)


def test_nested_payload_is_sanitized_without_mutation(dlp: DLPFilter) -> None:
    original = {
        "response": [
            {"email": "ada@company.com", "secret": "password=SuperSecret123"},
            ("safe", "sk-proj-" + "ABC123DEF456GHI789JK"),
        ]
    }
    snapshot = repr(original)
    sanitized = dlp.sanitize_payload(original)

    assert repr(original) == snapshot
    assert isinstance(sanitized, dict)
    assert isinstance(sanitized["response"], list)
    assert "ada@" not in repr(sanitized)
    assert "SuperSecret123" not in repr(sanitized)
    assert "ABC123DEF456GHI789JK" not in repr(sanitized)


def test_oversized_input_fails_closed(dlp: DLPFilter) -> None:
    oversized = "x" * (dlp.max_scan_length + 1)
    result = dlp.scan_text(oversized)
    assert result.clean is False
    assert result.blocked is True
    assert result.sanitized_text == "[REDACTED:MAX_SCAN_LENGTH]"
    assert oversized not in result.sanitized_text
    with pytest.raises(DLPViolationError, match="DLP policy"):
        dlp.guard_output(oversized)


def test_email_pii_is_partially_masked(dlp: DLPFilter) -> None:
    result = dlp.scan_text("Contact ada@example.com for details.")
    assert "ada@example.com" not in result.sanitized_text
    assert "a***@example.com" in result.sanitized_text


def test_phone_pii_is_masked(dlp: DLPFilter) -> None:
    phone = "+1 202 555 0123"
    result = dlp.scan_text(f"Call {phone}")
    assert phone not in result.sanitized_text
    assert "***-***-" in result.sanitized_text


def test_cross_tenant_email_hook_masks_non_allowed_email(dlp: DLPFilter) -> None:
    result = dlp.scan_text(
        "Send to stranger@external.com",
        allowed_tenant_emails={"ada@company.com"},
    )
    assert "stranger@external.com" not in result.sanitized_text
    assert "[REDACTED:CROSS_TENANT_PII]" in result.sanitized_text
