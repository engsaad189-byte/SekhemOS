from __future__ import annotations

import base64
import binascii
import hashlib
import math
import re
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .models import DLPViolationError


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"


class DLPFinding(BaseModel):
    """A redacted, non-sensitive DLP finding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_name: str
    severity: str
    action: str
    match_preview: str
    source: str


class DLPScanResult(BaseModel):
    """Deterministic DLP scan output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clean: bool
    blocked: bool
    sanitized_text: str
    findings: list[DLPFinding]


class DLPFilter:
    """Fast, bounded, deterministic DLP scanner for outgoing data."""

    def __init__(self, rules_path: str | Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = Path(rules_path)
        self.rules = self._load_rules(self.rules_path)
        dlp = self.rules.get("dlp_patterns")
        if not isinstance(dlp, Mapping):
            raise DLPViolationError("config/rules.yaml dlp_patterns must be a mapping")

        default_action = dlp.get("default_action", "mask")
        if default_action not in {"mask", "block"}:
            raise DLPViolationError("DLP default_action must be mask or block")
        self.default_action = default_action

        max_scan_length = dlp.get("max_scan_length", 200000)
        entropy_threshold = dlp.get("entropy_threshold", 4.5)
        if (
            not isinstance(max_scan_length, int)
            or isinstance(max_scan_length, bool)
            or max_scan_length <= 0
        ):
            raise DLPViolationError("DLP max_scan_length must be a positive integer")
        if (
            not isinstance(entropy_threshold, (int, float))
            or isinstance(entropy_threshold, bool)
            or entropy_threshold <= 0
        ):
            raise DLPViolationError("DLP entropy_threshold must be positive")
        self.max_scan_length = max_scan_length
        self.entropy_threshold = float(entropy_threshold)

        self._rules: dict[str, dict[str, Any]] = {}
        for name, config in dlp.items():
            if name in {"default_action", "max_scan_length", "entropy_threshold"}:
                continue
            if not isinstance(name, str) or not isinstance(config, Mapping):
                raise DLPViolationError("Invalid named DLP rule")
            pattern = config.get("regex")
            severity = config.get("severity", "high")
            action = config.get("action", self.default_action)
            if not isinstance(pattern, str):
                raise DLPViolationError(f"DLP rule {name} requires a regex")
            if severity not in {"critical", "high", "medium", "low"}:
                raise DLPViolationError(f"DLP rule {name} has invalid severity")
            if action not in {"mask", "block"}:
                raise DLPViolationError(f"DLP rule {name} has invalid action")
            try:
                compiled = re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise DLPViolationError(
                    f"Invalid regular expression in DLP rule {name}"
                ) from exc
            self._rules[name] = {
                "regex": compiled,
                "severity": severity,
                "action": action,
            }

    @staticmethod
    def _load_rules(path: Path) -> Mapping[str, object]:
        try:
            with path.open("r", encoding="utf-8") as rules_file:
                loaded = yaml.safe_load(rules_file)
        except (OSError, yaml.YAMLError) as exc:
            raise DLPViolationError(
                "Unable to load DLP rules"
            ) from exc
        if not isinstance(loaded, dict):
            raise DLPViolationError("DLP rules must be a YAML mapping")
        return loaded

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        return "".join(
            char
            for char in normalized
            if unicodedata.category(char) not in {"Cf", "Cc", "Cs"}
            or char in "\n\r\t"
        )

    @staticmethod
    def _shannon_entropy(value: str) -> float:
        if not value:
            return 0.0
        counts: dict[str, int] = {}
        for char in value:
            counts[char] = counts.get(char, 0) + 1
        length = len(value)
        return -sum(
            (count / length) * math.log2(count / length)
            for count in counts.values()
        )

    @staticmethod
    def _luhn_valid(digits: str) -> bool:
        if not 13 <= len(digits) <= 19:
            return False
        if len(set(digits)) == 1:
            return False
        total = 0
        parity = len(digits) % 2
        for index, char in enumerate(digits):
            value = int(char)
            if index % 2 == parity:
                value *= 2
                if value > 9:
                    value -= 9
            total += value
        return total % 10 == 0

    @staticmethod
    def _mask_email(match: str) -> str:
        match = match.strip()
        if "@" not in match:
            return "[REDACTED:EMAIL_PII]"
        local, domain = match.rsplit("@", 1)
        if not local:
            return "[REDACTED:EMAIL_PII]"
        return f"{local[0]}***@{domain}"

    @staticmethod
    def _mask_phone(match: str) -> str:
        digits = re.sub(r"[^\d]", "", match)
        if len(digits) < 4:
            return "[REDACTED:PHONE_PII]"
        return f"***-***-{digits[-4:]}"

    @staticmethod
    def _redacted_preview(rule_name: str) -> str:
        return f"[REDACTED:{rule_name.upper()}]"

    def _effective_action(
        self,
        rule_action: str,
        action_override: str | None,
    ) -> str:
        if action_override is not None:
            if action_override not in {"mask", "block"}:
                raise DLPViolationError("action_override must be mask or block")
            return action_override
        return rule_action

    def _decoded_embedded_payloads(self, text: str) -> Iterable[tuple[str, str]]:
        base64_candidates = re.findall(
            r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/])",
            text,
        )
        for candidate in base64_candidates:
            if len(candidate) > 4096:
                continue
            try:
                padding = "=" * (-len(candidate) % 4)
                decoded = base64.b64decode(
                    candidate + padding,
                    validate=True,
                ).decode("utf-8", errors="strict")
            except (binascii.Error, UnicodeDecodeError):
                continue
            if decoded:
                yield "decoded_base64", decoded

        hex_candidates = re.findall(
            r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{32,}(?![0-9A-Fa-f])",
            text,
        )
        for candidate in hex_candidates:
            if len(candidate) > 8192 or len(candidate) % 2:
                continue
            try:
                decoded = bytes.fromhex(candidate).decode("utf-8", errors="strict")
            except (ValueError, UnicodeDecodeError):
                continue
            if decoded:
                yield "decoded_hex", decoded

    def _scan_text(
        self,
        text: str,
        *,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
        recursion_depth: int = 0,
    ) -> DLPScanResult:
        if not isinstance(text, str):
            raise DLPViolationError("DLP input must be text")
        if len(text) > self.max_scan_length:
            return DLPScanResult(
                clean=False,
                blocked=True,
                sanitized_text="[REDACTED:MAX_SCAN_LENGTH]",
                findings=[
                    DLPFinding(
                        rule_name="max_scan_length",
                        severity="critical",
                        action="block",
                        match_preview="[REDACTED:MAX_SCAN_LENGTH]",
                        source="raw",
                    )
                ],
            )

        normalized = self._normalize(text)
        sanitized = normalized
        findings: list[DLPFinding] = []
        finding_keys: set[tuple[str, str, str, str]] = set()

        def add_finding(
            rule_name: str,
            severity: str,
            action: str,
            source: str,
            preview: str,
        ) -> None:
            effective_action = self._effective_action(action, action_override)
            key = (rule_name, effective_action, source, preview)
            if key not in finding_keys:
                finding_keys.add(key)
                findings.append(
                    DLPFinding(
                        rule_name=rule_name,
                        severity=severity,
                        action=effective_action,
                        match_preview=preview,
                        source=source,
                    )
                )

        def mask_matches(
            source_text: str,
            rule_name: str,
            pattern: re.Pattern[str],
            severity: str,
            action: str,
            source: str,
            replacement: str | callable,
        ) -> str:
            effective_action = self._effective_action(action, action_override)

            def replace(match: re.Match[str]) -> str:
                add_finding(
                    rule_name,
                    severity,
                    effective_action,
                    source,
                    (
                        replacement(match.group(0))
                        if callable(replacement)
                        else replacement
                    ),
                )
                if effective_action == "block":
                    return "[REDACTED:" + rule_name.upper() + "]"
                if callable(replacement):
                    return replacement(match.group(0))
                return replacement

            return pattern.sub(replace, source_text)

        # Validate and redact cards before general phone PII can see the same text.
        card_pattern = re.compile(r"(?<!\d)[0-9][0-9 -]{11,21}[0-9](?!\d)")
        card_matches = card_pattern.finditer(sanitized)
        for match in card_matches:
            digits = re.sub(r"\D", "", match.group(0))
            if 13 <= len(digits) <= 19 and self._luhn_valid(digits):
                card_action = self._effective_action("mask", action_override)
                add_finding(
                    "credit_card",
                    "high",
                    card_action,
                    "raw",
                    "[REDACTED:CREDIT_CARD]",
                )
                sanitized = sanitized.replace(
                    match.group(0),
                    "[REDACTED:CREDIT_CARD]",
                )

        # Raw and normalized text are scanned; normalization itself preserves no secret.
        for source_name, source_text in (
            ("raw", text),
            ("normalized", normalized),
        ):
            source_sanitized = sanitized if source_name == "normalized" else text
            for rule_name, rule in self._rules.items():
                pattern = rule["regex"]
                severity = rule["severity"]
                action = rule["action"]

                if rule_name == "email_pii":
                    replacement = self._mask_email
                elif rule_name == "phone_pii":
                    replacement = self._mask_phone
                else:
                    replacement = self._redacted_preview(rule_name)

                if pattern.search(source_text):
                    if source_name == "raw":
                        sanitized = mask_matches(
                            sanitized,
                            rule_name,
                            pattern,
                            severity,
                            action,
                            "raw",
                            replacement,
                        )
                    else:
                        sanitized = mask_matches(
                            sanitized,
                            rule_name,
                            pattern,
                            severity,
                            action,
                            "normalized",
                            replacement,
                        )

        # Cross-tenant email hook is fail closed for unknown tenant emails.
        if allowed_tenant_emails is not None:
            allowed = {
                email.strip().lower()
                for email in allowed_tenant_emails
            }
            email_pattern = self._rules.get("email_pii", {}).get("regex")
            if email_pattern is not None:
                pattern = email_pattern
                for match in pattern.finditer(sanitized):
                    email = match.group(0).lower()
                    if email not in allowed:
                        add_finding(
                            "cross_tenant_pii",
                            "high",
                            self._effective_action("mask", action_override),
                            "normalized",
                            self._mask_email(match.group(0)),
                        )
                        sanitized = sanitized.replace(
                            match.group(0),
                            "[REDACTED:CROSS_TENANT_PII]",
                        )

        # Bound embedded decoding to depth one; decoded text is re-scanned once.
        if recursion_depth == 0:
            for source_name, decoded in self._decoded_embedded_payloads(normalized):
                if len(decoded) > self.max_scan_length:
                    continue
                decoded_result = self._scan_text(
                    decoded,
                    action_override=action_override,
                    allowed_tenant_emails=allowed_tenant_emails,
                    recursion_depth=1,
                )
                if not decoded_result.clean:
                    sanitized = "[REDACTED:ENCODED_DLP_PAYLOAD]"
                    for finding in decoded_result.findings:
                        add_finding(
                            finding.rule_name,
                            finding.severity,
                            finding.action,
                            source_name,
                            finding.match_preview,
                        )

        # High-entropy standalone token detector.
        entropy_pattern = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9+/_-]{24,}(?![A-Za-z0-9+/_-])")
        entropy_matches = entropy_pattern.finditer(sanitized)
        known_secret_markers = (
            "sk",
            "akia",
            "asia",
            "aiza",
            "ghp",
            "gho",
            "xox",
            "bearer",
            "eyj",
        )
        for match in entropy_matches:
            candidate = match.group(0)
            lowered = candidate.lower()
            entropy = self._shannon_entropy(candidate)
            if (
                entropy >= self.entropy_threshold
                and not any(marker in lowered for marker in known_secret_markers)
            ):
                entropy_action = self._effective_action("mask", action_override)
                add_finding(
                    "high_entropy_secret",
                    "high",
                    entropy_action,
                    "entropy",
                    "[REDACTED:HIGH_ENTROPY_SECRET]",
                )
                sanitized = sanitized.replace(
                    candidate,
                    "[REDACTED:HIGH_ENTROPY_SECRET]",
                )

        clean = not findings
        blocked = any(finding.action == "block" for finding in findings)
        return DLPScanResult(
            clean=clean,
            blocked=blocked,
            sanitized_text=sanitized,
            findings=findings,
        )

    def scan_text(
        self,
        text: str,
        *,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
    ) -> DLPScanResult:
        """Public bounded text scan entry point."""
        return self._scan_text(
            text,
            action_override=action_override,
            allowed_tenant_emails=allowed_tenant_emails,
            recursion_depth=0,
        )

    def scan_payload(
        self,
        payload: Any,
        *,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
    ) -> DLPScanResult:
        """Scan a text or JSON-like payload without mutating the original."""
        sanitized = self.sanitize_payload(
            payload,
            action_override=action_override,
            allowed_tenant_emails=allowed_tenant_emails,
        )
        if isinstance(sanitized, str):
            text = sanitized
        else:
            try:
                text = repr(sanitized)
            except Exception:
                text = "[UNSERIALIZABLE_PAYLOAD]"
        return self.scan_text(
            text,
            action_override=action_override,
            allowed_tenant_emails=allowed_tenant_emails,
        )

    def sanitize_payload(
        self,
        payload: Any,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
    ) -> Any:
        """Recursively copy and sanitize JSON-like payload structures."""
        if isinstance(payload, dict):
            sanitized: dict[Any, Any] = {}
            for key, value in payload.items():
                sanitized_key = (
                    self.scan_text(
                        key,
                        action_override=action_override,
                        allowed_tenant_emails=allowed_tenant_emails,
                    ).sanitized_text
                    if isinstance(key, str)
                    else deepcopy(key)
                )
                sanitized[sanitized_key] = self.sanitize_payload(
                    value,
                    action_override=action_override,
                    allowed_tenant_emails=allowed_tenant_emails,
                )
            return sanitized
        if isinstance(payload, list):
            return [
                self.sanitize_payload(
                    item,
                    action_override=action_override,
                    allowed_tenant_emails=allowed_tenant_emails,
                )
                for item in payload
            ]
        if isinstance(payload, tuple):
            return tuple(
                self.sanitize_payload(
                    item,
                    action_override=action_override,
                    allowed_tenant_emails=allowed_tenant_emails,
                )
                for item in payload
            )
        if isinstance(payload, set):
            return {
                self.sanitize_payload(
                    item,
                    action_override=action_override,
                    allowed_tenant_emails=allowed_tenant_emails,
                )
                for item in payload
            }
        if isinstance(payload, str):
            return self.scan_text(
                payload,
                action_override=action_override,
                allowed_tenant_emails=allowed_tenant_emails,
            ).sanitized_text
        return deepcopy(payload)

    def scan_output(
        self,
        text: str,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
    ) -> DLPScanResult:
        return self.scan_text(
            text,
            action_override=action_override,
            allowed_tenant_emails=allowed_tenant_emails,
        )

    def guard_output(
        self,
        text: str,
        action_override: str | None = None,
        allowed_tenant_emails: set[str] | None = None,
    ) -> str:
        """Block output with effective block findings; otherwise return sanitized text."""
        result = self.scan_text(
            text,
            action_override=action_override,
            allowed_tenant_emails=allowed_tenant_emails,
        )
        if result.blocked:
            raise DLPViolationError("Output blocked by DLP policy")
        return result.sanitized_text
