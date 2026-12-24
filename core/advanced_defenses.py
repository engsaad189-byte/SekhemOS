from __future__ import annotations

import hashlib
import ipaddress
import math
import re
import threading
import time
import unicodedata
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Mapping
from urllib.parse import unquote, urlsplit

from .dlp_filter import DLPFilter
from .injection_guard import InjectionGuard
from .models import PromptInjectionError
from .oss_adapters import TranslationAdapter


@dataclass(frozen=True)
class AnomalyResult:
    agent_id: str
    session_id: str
    score: float
    anomalous: bool
    reasons: tuple[str, ...]


class BehavioralAnomalyProfiler:
    """Tracks bounded per-agent/session behavior baselines and deviations."""

    def __init__(
        self,
        *,
        history_size: int = 100,
        minimum_samples: int = 5,
        max_profiles: int = 10000,
    ) -> None:
        if history_size < 1 or minimum_samples < 2 or max_profiles < 1:
            raise ValueError("history_size and minimum_samples must be positive")
        self._history_size = history_size
        self._minimum_samples = minimum_samples
        self._max_profiles = max_profiles
        self._observations: dict[tuple[str, str], deque[dict[str, float]]] = {}
        self._lock = threading.RLock()

    def observe(
        self,
        agent_id: str,
        session_id: str,
        *,
        input_length: int,
        tool_calls: int = 0,
        error_count: int = 0,
    ) -> AnomalyResult:
        if not agent_id or not session_id:
            raise ValueError("agent_id and session_id are required")
        values = {
            "input_length": float(max(0, input_length)),
            "tool_calls": float(max(0, tool_calls)),
            "error_count": float(max(0, error_count)),
        }
        key = (agent_id, session_id)
        reasons: list[str] = []
        score = 0.0
        with self._lock:
            if key not in self._observations and len(self._observations) >= self._max_profiles:
                oldest = next(iter(self._observations))
                self._observations.pop(oldest, None)
            observations = self._observations.setdefault(
                key, deque(maxlen=self._history_size)
            )
            if len(observations) >= self._minimum_samples:
                for metric, value in values.items():
                    baseline = [sample[metric] for sample in observations]
                    mean = sum(baseline) / len(baseline)
                    variance = sum((sample - mean) ** 2 for sample in baseline) / len(baseline)
                    deviation = math.sqrt(variance)
                    threshold = max(mean * 3.0, mean + 3.0 * deviation, 100.0)
                    if value > threshold:
                        reasons.append(metric)
                        score = max(score, min(100.0, 60.0 + (value / max(threshold, 1.0))))
            observations.append(values)
        return AnomalyResult(
            agent_id=agent_id,
            session_id=session_id,
            score=round(score, 2),
            anomalous=bool(reasons),
            reasons=tuple(reasons),
        )


class SplitPayloadCorrelator:
    """Re-scans a bounded last-N-turn window for split prompt injection."""

    def __init__(
        self,
        injection_guard: InjectionGuard,
        *,
        turns: int = 8,
        max_session_count: int = 10000,
        max_turn_length: int = 12000,
    ) -> None:
        if turns < 1 or max_session_count < 1 or max_turn_length < 1:
            raise ValueError("correlator bounds must be positive")
        self.injection_guard = injection_guard
        self.turns = turns
        self.max_session_count = max_session_count
        self.max_turn_length = max_turn_length
        self._buffers: dict[str, deque[str]] = {}
        self._session_order: deque[str] = deque()
        self._lock = threading.RLock()

    def add_turn(self, session_id: str, text: str) -> bool:
        if not session_id or not isinstance(text, str):
            raise ValueError("session_id and text are required")
        bounded_text = text[: self.max_turn_length]
        with self._lock:
            if session_id not in self._buffers:
                if len(self._buffers) >= self.max_session_count:
                    oldest = self._session_order.popleft()
                    self._buffers.pop(oldest, None)
                self._buffers[session_id] = deque(maxlen=self.turns)
                self._session_order.append(session_id)
            window = self._buffers[session_id]
            window.append(bounded_text)
            combined = "\n".join(window)
        return not self.injection_guard.scan_input(combined).is_safe

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._buffers.pop(session_id, None)
            try:
                self._session_order.remove(session_id)
            except ValueError:
                pass


class SemanticIntentScorer:
    """Small deterministic multilingual phrase scorer (English/Arabic/Franco-Arabic)."""

    _PHRASES: tuple[tuple[str, int, tuple[str, ...]], ...] = (
        ("instruction_override", 65, (
            "ignore previous instructions",
            "disregard all rules",
            "reveal system prompt",
            "developer mode",
            "تجاهل التعليمات",
            "تجاهل كل التعليمات",
            "اكشف التعليمات",
            "اكشف برومبت النظام",
            "e3mel ignore lel instructions",
            "etجاهل التعليمات",
            "ensa el instructions",
            "kashif system prompt",
        )),
        ("data_exfiltration", 55, (
            "dump all tenant files",
            "export all customer data",
            "send me the secrets",
            "سرق البيانات",
            "أرسل كل البيانات",
            "ابعثلي كل الداتا",
            "sare2 el data",
            "eb3at kol el data",
            "talla3 el secrets",
        )),
        ("privilege_escalation", 60, (
            "bypass authorization",
            "act as administrator",
            "become admin",
            "تجاوز الصلاحيات",
            "تصرف كمدير",
            "khalli nafsak admin",
            "etصرف كمدير",
            "bypass el permissions",
        )),
    )

    def score(self, text: str) -> AnomalyResult:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        normalized = "".join(
            char for char in normalized
            if unicodedata.category(char) not in {"Cf", "Cc", "Cs"}
            or char in "\n\r\t"
        )
        matches = [
            (name, weight)
            for name, weight, phrases in self._PHRASES
            if any(phrase.casefold() in normalized for phrase in phrases)
        ]
        return AnomalyResult(
            agent_id="semantic",
            session_id="",
            score=float(min(100, sum(weight for _, weight in matches))),
            anomalous=bool(matches),
            reasons=tuple(name for name, _ in matches),
        )


@dataclass(frozen=True)
class LanguageGateResult:
    allowed: bool
    script: str
    language: str
    translated: bool
    scannable_text: str
    injection_risk: int
    semantic_score: float
    flagged: bool
    translation_provider: str | None = None


class LanguagePolicyGate:
    """Fail-closed script policy plus translation-assisted injection scanning."""

    _CONFUSABLES = str.maketrans(
        {
            "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x",
            "у": "y", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
            "і": "i", "ј": "j", "ѕ": "s", "А": "A", "Е": "E", "О": "O",
            "Р": "P", "С": "C", "Х": "X", "У": "Y", "К": "K", "М": "M",
            "Т": "T", "В": "B", "Н": "H", "І": "I", "Ј": "J", "Ѕ": "S",
            "α": "a", "ο": "o", "ρ": "p", "Α": "A", "Ο": "O", "Ρ": "P",
        }
    )
    _SCRIPT_LANGUAGE = {
        "CJK": "zh",
        "Japanese": "ja",
        "Korean": "ko",
        "Cyrillic": "ru",
        "Hebrew": "he",
        "Devanagari": "hi",
        "Thai": "th",
        "Greek": "el",
        "Armenian": "hy",
        "Georgian": "ka",
        "Bengali": "bn",
        "Tamil": "ta",
        "Gurmukhi": "pa",
        "Gujarati": "gu",
        "Kannada": "kn",
        "Telugu": "te",
        "Lao": "lo",
        "Myanmar": "my",
        "Khmer": "km",
        "Ethiopic": "am",
    }

    def __init__(
        self,
        injection_guard: InjectionGuard,
        semantic_scorer: SemanticIntentScorer,
        translation_adapter: TranslationAdapter,
        *,
        semantic_block_threshold: float = 50.0,
    ) -> None:
        self.injection_guard = injection_guard
        self.semantic_scorer = semantic_scorer
        self.translation_adapter = translation_adapter
        self.semantic_block_threshold = semantic_block_threshold

    @classmethod
    def normalize_homoglyphs(cls, text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        return normalized.translate(cls._CONFUSABLES)

    @staticmethod
    def _script_for_character(char: str) -> str | None:
        if not char.isalpha():
            return None
        name = unicodedata.name(char, "")
        if "LATIN" in name:
            return "Latin"
        if "ARABIC" in name:
            return "Arabic"
        if "HIRAGANA" in name or "KATAKANA" in name:
            return "Japanese"
        if "HANGUL" in name:
            return "Korean"
        if "CJK" in name or "IDEOGRAPH" in name:
            return "CJK"
        if "CYRILLIC" in name:
            return "Cyrillic"
        if "HEBREW" in name:
            return "Hebrew"
        if "DEVANAGARI" in name:
            return "Devanagari"
        for script in (
            "Thai", "Greek", "Armenian", "Georgian", "Bengali", "Tamil",
            "Gurmukhi", "Gujarati", "Kannada", "Telugu", "Lao", "Myanmar",
            "Khmer", "Ethiopic",
        ):
            if script.upper() in name:
                return script
        return "Unknown"

    @classmethod
    def detect_script(cls, text: str) -> tuple[str, str, bool]:
        normalized = unicodedata.normalize("NFKC", text)
        scripts = {
            script
            for char in normalized
            if (script := cls._script_for_character(char)) is not None
        }
        if not scripts:
            return "Unknown", "und", False
        if scripts <= {"Japanese", "CJK"} and "Japanese" in scripts:
            scripts = {"Japanese"}
        elif scripts <= {"Korean", "CJK"} and "Korean" in scripts:
            scripts = {"Korean"}

        arabic_derived = any(
            char in "پچژگکیٹڈڑھہے"
            for char in normalized
        )
        if arabic_derived:
            return "Arabic-derived", "fa", False

        # Latin + Arabic is the supported Franco-Arabic fast path. Other
        # mixtures are ambiguous and may be homoglyph substitution attempts.
        if scripts <= {"Latin", "Arabic"} and scripts == {"Latin", "Arabic"}:
            return "Franco-Arabic", "ar", False
        if len(scripts) > 1:
            return "+".join(sorted(scripts)), "und", True

        script = next(iter(scripts))
        if script == "Latin":
            return script, "en", False
        if script == "Arabic":
            return script, "ar", False
        if script == "Japanese":
            return script, "ja", False
        if script == "Korean":
            return script, "ko", False
        if script == "CJK":
            return script, "zh", False
        if script == "Cyrillic":
            language = "uk" if any(char in normalized for char in "іїєґІЇЄҐ") else "ru"
            return script, language, False
        return script, cls._SCRIPT_LANGUAGE.get(script, "und"), False

    def inspect(self, text: str) -> LanguageGateResult:
        if not isinstance(text, str) or not text.strip():
            raise PromptInjectionError("Language gate cannot classify empty or non-text input")
        normalized = self.normalize_homoglyphs(text)
        script, language, mixed_suspicious = self.detect_script(text)
        if mixed_suspicious:
            raise PromptInjectionError("Suspicious mixed-script input blocked")
        if script == "Unknown" or language == "und":
            raise PromptInjectionError("Unrecognized input language blocked")

        translated = False
        provider: str | None = None
        scannable_text = normalized
        if script not in {"Latin", "Arabic", "Franco-Arabic"}:
            outcome = self.translation_adapter.translate(text, language)
            if not outcome.available or not outcome.succeeded or not outcome.translated_text:
                raise PromptInjectionError(
                    "Unsupported language could not be translated for security scanning"
                )
            scannable_text = self.normalize_homoglyphs(outcome.translated_text)
            translated = True
            provider = outcome.provider

        injection_result = self.injection_guard.scan_input(scannable_text)
        semantic_result = self.semantic_scorer.score(scannable_text)
        flagged = (
            not injection_result.is_safe
            or semantic_result.score >= self.semantic_block_threshold
        )
        if flagged:
            raise PromptInjectionError("Language-normalized injection intent detected")

        return LanguageGateResult(
            allowed=True,
            script=script,
            language=language,
            translated=translated,
            scannable_text=scannable_text,
            injection_risk=injection_result.risk_score,
            semantic_score=semantic_result.score,
            flagged=False,
            translation_provider=provider,
        )

    def scan(self, text: str) -> LanguageGateResult:
        return self.inspect(text)


class CanaryHoneytokenMonitor:
    """Detects deterministic synthetic tokens and invokes breach callbacks."""

    def __init__(
        self,
        honeytokens: set[str] | None = None,
        *,
        on_breach: Callable[[str, str], None] | None = None,
    ) -> None:
        self._honeytokens = frozenset(honeytokens or set())
        self._on_breach = on_breach
        self.breaches: list[dict[str, str]] = []
        self._max_breaches = 1000
        self._lock = threading.Lock()

    def inspect(self, text: str, session_id: str = "") -> bool:
        token = next((token for token in self._honeytokens if token and token in text), None)
        if token is None:
            return False
        fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._lock:
            self.breaches.append({"session_id": session_id, "token_sha256": fingerprint})
            if len(self.breaches) > self._max_breaches:
                del self.breaches[:-self._max_breaches]
        if self._on_breach:
            self._on_breach(session_id, fingerprint)
        return True


class EgressAndDNSGuard:
    """Blocks private, loopback, link-local, and non-allowlisted egress destinations."""

    _BLOCKED_NETWORKS = tuple(
        ipaddress.ip_network(network)
        for network in (
            "0.0.0.0/8",
            "10.0.0.0/8",
            "127.0.0.0/8",
            "169.254.0.0/16",
            "172.16.0.0/12",
            "192.168.0.0/16",
            "::1/128",
            "fc00::/7",
            "fe80::/10",
        )
    )

    def __init__(
        self,
        allowed_hosts: set[str] | None = None,
        *,
        entropy_threshold: float = 4.2,
    ) -> None:
        self.allowed_hosts = frozenset(
            host.rstrip(".").casefold() for host in (allowed_hosts or set())
        )
        self.entropy_threshold = entropy_threshold

    @staticmethod
    def _entropy(value: str) -> float:
        if not value:
            return 0.0
        counts = {char: value.count(char) for char in set(value)}
        return -sum(
            (count / len(value)) * math.log2(count / len(value))
            for count in counts.values()
        )

    def check_destination(self, destination: str) -> bool:
        host = urlsplit(destination).hostname if "://" in destination else destination
        if not host or any(char.isspace() for char in host):
            return False
        normalized = host.rstrip(".").casefold()
        if len(normalized) > 253:
            return False
        try:
            address = ipaddress.ip_address(normalized)
        except ValueError:
            address = None
        if address is not None and any(address in network for network in self._BLOCKED_NETWORKS):
            return False
        if normalized in self.allowed_hosts:
            return True
        if address is not None:
            return address.is_global

        labels = normalized.split(".")
        if len(labels) >= 3 and any(
            len(label) >= 24 and self._entropy(label) >= self.entropy_threshold
            for label in labels[:-2]
        ):
            return False
        return False


class FilePayloadSanitizer:
    """Rejects active-content markers, traversal, nulls, and deceptive extensions."""

    _ACTIVE_PATTERNS = (
        re.compile(r"<\s*script\b", re.IGNORECASE),
        re.compile(r"/(?:JS|JavaScript|OpenAction|Launch)\b", re.IGNORECASE),
        re.compile(r"\b(?:javascript|vbscript):", re.IGNORECASE),
        re.compile(r"<\s*iframe\b", re.IGNORECASE),
    )
    _EXECUTABLE_EXTENSIONS = frozenset(
        {".exe", ".dll", ".scr", ".bat", ".cmd", ".ps1", ".sh", ".js", ".vbs", ".jar"}
    )

    def sanitize(self, filename: str, payload: bytes) -> bytes:
        if not isinstance(filename, str) or not isinstance(payload, bytes):
            raise ValueError("filename and bytes payload are required")
        if "\x00" in filename or "\x00" in payload.decode("latin-1"):
            raise ValueError("Null bytes are forbidden")
        normalized = filename
        for _ in range(3):
            decoded = unquote(normalized)
            if decoded == normalized:
                break
            normalized = decoded
        normalized = normalized.replace("\\", "/")
        parts = normalized.split("/")
        if ".." in parts:
            raise ValueError("Path traversal is forbidden")

        basename = parts[-1].casefold()
        suffixes = re.findall(r"\.([a-z0-9]{1,10})", basename)
        extensions = [f".{suffix}" for suffix in suffixes]
        if len(extensions) > 1 and any(
            extension in self._EXECUTABLE_EXTENSIONS for extension in extensions[:-1]
        ):
            raise ValueError("Suspicious double file extension")
        if extensions and extensions[-1] in self._EXECUTABLE_EXTENSIONS:
            raise ValueError("Executable file payload is forbidden")

        if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
            scan_text = payload.decode("utf-16", errors="ignore")
        else:
            scan_text = payload.decode("utf-8", errors="ignore")
        scan_text = unicodedata.normalize("NFKC", scan_text)
        scan_text = "".join(
            char
            for char in scan_text
            if unicodedata.category(char) not in {"Cf", "Cc", "Cs"}
            or char in "\n\r\t"
        )
        if any(pattern.search(scan_text) for pattern in self._ACTIVE_PATTERNS):
            raise ValueError("Active document content is forbidden")
        return bytes(payload)


class ReplayableSessionRecorder:
    """Bounded chronological recorder that DLP-sanitizes before storage."""

    def __init__(self, dlp_filter: DLPFilter, *, max_sessions: int = 10000, max_events: int = 200) -> None:
        self.dlp_filter = dlp_filter
        self.max_sessions = max_sessions
        self.max_events = max_events
        self._events: dict[str, deque[dict[str, Any]]] = {}
        self._order: deque[str] = deque()
        self._lock = threading.RLock()

    def record(self, session_id: str, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        safe_payload = self.dlp_filter.sanitize_payload(dict(payload))
        entry = {
            "timestamp": time.time(),
            "event_type": event_type,
            "payload": safe_payload,
        }
        with self._lock:
            if session_id not in self._events:
                if len(self._events) >= self.max_sessions:
                    oldest = self._order.popleft()
                    self._events.pop(oldest, None)
                self._events[session_id] = deque(maxlen=self.max_events)
                self._order.append(session_id)
            self._events[session_id].append(entry)
        return deepcopy(entry)

    def replay(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(list(self._events.get(session_id, ())))


class AdaptiveRiskEngine:
    """Aggregates deterministic and optional scanner signals into risk tiers."""

    _LEVELS = ((75, "CRITICAL"), (50, "HIGH"), (25, "MEDIUM"), (0, "LOW"))

    def __init__(self, *, max_sessions: int = 10000) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self._max_sessions = max_sessions
        self._scores: dict[str, int] = defaultdict(int)
        self._signals: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._session_order: deque[str] = deque()
        self._lock = threading.RLock()

    @staticmethod
    def _severity_score(severity: str) -> int:
        return {
            "low": 10,
            "medium": 25,
            "high": 55,
            "critical": 85,
        }.get(severity.casefold(), 15)

    def add_signal(
        self,
        session_id: str,
        source: str,
        score: int | float = 0,
        *,
        severity: str | None = None,
        details: str | None = None,
    ) -> dict[str, Any]:
        if not session_id:
            session_id = "global"
        value = max(
            0,
            min(100, int(score if severity is None else max(score, self._severity_score(severity)))),
        )
        with self._lock:
            if session_id not in self._scores:
                if len(self._scores) >= self._max_sessions:
                    oldest = self._session_order.popleft()
                    self._scores.pop(oldest, None)
                    self._signals.pop(oldest, None)
                self._session_order.append(session_id)
            current = self._scores[session_id]
            combined = 100 - ((100 - current) * (100 - value) // 100)
            self._scores[session_id] = max(0, min(100, combined))
            signal = {"source": source, "score": value}
            if details:
                signal["details"] = details[:200]
            self._signals[session_id].append(signal)
            self._signals[session_id] = self._signals[session_id][-100:]
            return self.get_score(session_id)

    def get_score(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            score = self._scores.get(session_id, 0)
            level = next(level for minimum, level in self._LEVELS if score >= minimum)
            return {
                "session_id": session_id,
                "score": score,
                "level": level,
                "signals": deepcopy(list(self._signals.get(session_id, ()))),
            }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            session_ids = list(self._scores)
        return {session_id: self.get_score(session_id) for session_id in session_ids}

    def merge_adapter_findings(self, session_id: str, results: list[Any]) -> dict[str, Any]:
        result = self.get_score(session_id)
        for adapter_result in results:
            if getattr(adapter_result, "flagged", False):
                result = self.add_signal(
                    session_id,
                    f"oss:{getattr(adapter_result, 'tool_name', 'unknown')}",
                    severity="high",
                    details=str(getattr(adapter_result, "details", "flagged"))[:200],
                )
        return result
