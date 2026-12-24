from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class AdapterResult:
    tool_name: str
    available: bool
    flagged: bool
    details: str


@dataclass(frozen=True)
class TranslationOutcome:
    translated_text: str | None
    available: bool
    succeeded: bool
    provider: str


class TranslationAdapter:
    """Bounded plugin adapter for local or explicitly configured translation."""

    def __init__(
        self,
        *,
        backend: Callable[[str, str, str], str] | None = None,
        endpoint: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 2.0,
        preferred_backend: str = "auto",
        allow_argos: bool = True,
        allow_deep_translator: bool = False,
    ) -> None:
        if timeout_seconds <= 0 or timeout_seconds > 10:
            raise ValueError("translation timeout must be greater than 0 and at most 10 seconds")
        self.timeout_seconds = timeout_seconds
        self.backend = backend
        if preferred_backend not in {
            "auto",
            "argostranslate",
            "deep_translator",
            "https_endpoint",
        }:
            raise ValueError("unsupported translation backend")
        self.preferred_backend = preferred_backend
        self.api_key = api_key
        self.endpoint = endpoint.strip() if endpoint else None
        if self.endpoint:
            parsed = urlsplit(self.endpoint)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ValueError("translation endpoint must be an HTTPS URL without userinfo")
        self._argos_available = (
            allow_argos and importlib.util.find_spec("argostranslate") is not None
        )
        self._deep_translator_available = (
            allow_deep_translator
            and importlib.util.find_spec("deep_translator") is not None
        )
        if self.backend:
            self._provider = "custom"
        elif preferred_backend == "https_endpoint":
            self._provider = "https_endpoint" if self.endpoint else None
        elif preferred_backend == "argostranslate":
            self._provider = "argostranslate" if self._argos_available else None
        elif preferred_backend == "deep_translator":
            self._provider = "deep_translator" if self._deep_translator_available else None
        elif self.endpoint:
            self._provider = "https_endpoint"
        elif self._argos_available:
            self._provider = "argostranslate"
        elif self._deep_translator_available:
            self._provider = "deep_translator"
        else:
            self._provider = None
        self.available = self._provider is not None

    def get_status(self) -> dict[str, object]:
        provider = self._provider or "unavailable"
        return {
            "available": self.available,
            "provider": provider,
            "timeout_seconds": self.timeout_seconds,
        }

    def _translate_argos(self, text: str, source_language: str) -> str:
        package = importlib.import_module("argostranslate.translate")
        languages = package.get_installed_languages()
        source = next(
            (language for language in languages if language.code == source_language),
            None,
        )
        target = next((language for language in languages if language.code == "en"), None)
        if source is None or target is None:
            raise RuntimeError("translation pair is not installed")
        translation = source.get_translation(target)
        return translation.translate(text)

    def _translate_deep(self, text: str, source_language: str) -> str:
        module = importlib.import_module("deep_translator")
        translator = module.GoogleTranslator(source=source_language, target="en")
        return translator.translate(text)

    def _translate_endpoint(self, text: str, source_language: str) -> str:
        assert self.endpoint is not None
        payload = json.dumps(
            {
                "text": text,
                "source_language": source_language,
                "target_language": "en",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout_seconds) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError("translation endpoint rejected request")
            raw = response.read(256 * 1024 + 1)
        if len(raw) > 256 * 1024:
            raise RuntimeError("translation response exceeds size limit")
        decoded = json.loads(raw.decode("utf-8"))
        translated = decoded.get("translated_text") or decoded.get("translation")
        if not isinstance(translated, str) or not translated.strip():
            raise RuntimeError("translation response has no translated text")
        return translated

    def translate(
        self,
        text: str,
        source_language: str,
    ) -> TranslationOutcome:
        if not self.available:
            return TranslationOutcome(None, False, False, "unavailable")

        if self._provider == "custom" and self.backend:
            provider = "custom"
            operation = lambda: self.backend(text, source_language, "en")
        elif self._provider == "https_endpoint":
            provider = "https_endpoint"
            operation = lambda: self._translate_endpoint(text, source_language)
        elif self._provider == "argostranslate":
            provider = "argostranslate"
            operation = lambda: self._translate_argos(text, source_language)
        elif self._provider == "deep_translator":
            provider = "deep_translator"
            operation = lambda: self._translate_deep(text, source_language)
        else:
            return TranslationOutcome(None, False, False, "unavailable")

        succeeded, result = _bounded_call(operation, self.timeout_seconds)
        if (
            not succeeded
            or not isinstance(result, str)
            or not result.strip()
            or len(result) > 200000
        ):
            return TranslationOutcome(None, True, False, provider)
        return TranslationOutcome(result, True, True, provider)


def _bounded_call(
    function: Callable[[], Any],
    timeout_seconds: float,
) -> tuple[bool, Any]:
    result_queue: Queue[tuple[bool, Any]] = Queue(maxsize=1)

    def run() -> None:
        try:
            result_queue.put((True, function()))
        except Exception as exc:
            result_queue.put((False, type(exc).__name__))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        return result_queue.get(timeout=timeout_seconds)
    except Empty:
        return False, "timeout"


class LLMGuardAdapter:
    def __init__(self, timeout_seconds: float = 2.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.available = importlib.util.find_spec("llm_guard") is not None

    def scan_text(self, text: str) -> AdapterResult:
        if not self.available:
            return AdapterResult("llm_guard", False, False, "optional package unavailable")

        def scan() -> bool:
            from llm_guard import scan_prompt
            from llm_guard.input_scanners import PromptInjection

            scanners = [PromptInjection()]
            sanitized_prompt, results_valid, results_score = scan_prompt(scanners, text)
            return not results_valid or any(score >= 0.5 for score in results_score.values())

        succeeded, result = _bounded_call(scan, self.timeout_seconds)
        if not succeeded:
            return AdapterResult("llm_guard", True, False, f"scanner error: {result}")
        return AdapterResult("llm_guard", True, bool(result), "prompt scanner completed")


class PresidioAdapter:
    def __init__(self, timeout_seconds: float = 2.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.available = (
            importlib.util.find_spec("presidio_analyzer") is not None
            and importlib.util.find_spec("presidio_anonymizer") is not None
        )

    def scan_text(self, text: str) -> AdapterResult:
        if not self.available:
            return AdapterResult("presidio", False, False, "optional packages unavailable")

        def scan() -> bool:
            analyzer_module = importlib.import_module("presidio_analyzer")
            analyzer = analyzer_module.AnalyzerEngine()
            return bool(analyzer.analyze(text=text, language="en"))

        succeeded, result = _bounded_call(scan, self.timeout_seconds)
        if not succeeded:
            return AdapterResult("presidio", True, False, f"scanner error: {result}")
        return AdapterResult("presidio", True, bool(result), "entity analyzer completed")


class YaraAdapter:
    def __init__(self, timeout_seconds: float = 2.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._module = None
        try:
            self._module = importlib.import_module("yara")
        except ImportError:
            pass
        self.available = self._module is not None

    def scan_bytes(self, payload: bytes) -> AdapterResult:
        if not self.available:
            return AdapterResult("yara", False, False, "optional package unavailable")

        def scan() -> bool:
            rules = self._module.compile(
                source=(
                    'rule suspicious_script_markers { strings: '
                    '$a = "<script" nocase $b = "/JavaScript" nocase '
                    '$c = "/OpenAction" nocase condition: any of them }'
                )
            )
            return bool(rules.match(data=payload))

        succeeded, result = _bounded_call(scan, self.timeout_seconds)
        if not succeeded:
            return AdapterResult("yara", True, False, f"scanner error: {result}")
        return AdapterResult("yara", True, bool(result), "payload rule scan completed")


class GitleaksAdapter:
    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.binary = shutil.which("gitleaks")
        self.available = self.binary is not None

    def scan_text(self, text: str) -> AdapterResult:
        if not self.available or self.binary is None:
            return AdapterResult("gitleaks", False, False, "binary unavailable")

        try:
            with tempfile.TemporaryDirectory(prefix="firewall-gitleaks-") as directory:
                root = Path(directory)
                (root / "input.txt").write_text(text, encoding="utf-8")
                report_path = root / "report.json"
                completed = subprocess.run(
                    [
                        self.binary,
                        "dir",
                        str(root),
                        "--no-banner",
                        "--report-format",
                        "json",
                        "--report-path",
                        str(report_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                if completed.returncode not in {0, 1}:
                    return AdapterResult(
                        "gitleaks",
                        True,
                        False,
                        "scanner returned an operational error",
                    )
                report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
                return AdapterResult(
                    "gitleaks",
                    True,
                    bool(report),
                    "secret scan completed",
                )
        except subprocess.TimeoutExpired:
            return AdapterResult("gitleaks", True, False, "scanner timeout")
        except (OSError, ValueError):
            return AdapterResult("gitleaks", True, False, "scanner operational error")


class PrometheusMetricsAdapter:
    def __init__(self) -> None:
        self._prometheus = None
        try:
            self._prometheus = importlib.import_module("prometheus_client")
        except ImportError:
            pass
        self.available = self._prometheus is not None
        self._counters: dict[str, Any] = {}
        self._registry = (
            self._prometheus.CollectorRegistry() if self.available else None
        )
        self._risk_gauge = None
        self._risk_sessions: set[str] = set()

    def increment(self, metric: str, amount: float = 1.0) -> AdapterResult:
        if not self.available:
            return AdapterResult(
                "prometheus_client", False, False, "optional package unavailable"
            )
        try:
            counter = self._counters.get(metric)
            if counter is None:
                safe_name = "".join(
                    char if char.isalnum() or char == "_" else "_"
                    for char in metric
                )
                counter = self._prometheus.Counter(
                    f"firewall_{safe_name}_total",
                    f"Firewall {metric} count",
                    registry=self._registry,
                )
                self._counters[metric] = counter
            counter.inc(amount)
            return AdapterResult("prometheus_client", True, False, "metric incremented")
        except (ValueError, TypeError):
            return AdapterResult("prometheus_client", True, False, "metric update error")

    def set_risk_score(self, session_id: str, score: int) -> AdapterResult:
        if not self.available:
            return AdapterResult(
                "prometheus_client", False, False, "optional package unavailable"
            )
        try:
            if self._risk_gauge is None:
                self._risk_gauge = self._prometheus.Gauge(
                    "firewall_risk_score",
                    "Current firewall risk score",
                    ["session"],
                    registry=self._registry,
                )
            label = session_id[:64]
            if label not in self._risk_sessions and len(self._risk_sessions) >= 10000:
                label = "overflow"
            self._risk_sessions.add(label)
            self._risk_gauge.labels(session=label).set(score)
            return AdapterResult("prometheus_client", True, False, "risk score exported")
        except (ValueError, TypeError):
            return AdapterResult("prometheus_client", True, False, "metric update error")


class OSSAdapterManager:
    """Runs optional OSS detectors alongside custom deterministic protections."""

    def __init__(
        self,
        *,
        llm_guard: LLMGuardAdapter | None = None,
        presidio: PresidioAdapter | None = None,
        yara: YaraAdapter | None = None,
        gitleaks: GitleaksAdapter | None = None,
        prometheus: PrometheusMetricsAdapter | None = None,
    ) -> None:
        self.llm_guard = llm_guard or LLMGuardAdapter()
        self.presidio = presidio or PresidioAdapter()
        self.yara = yara or YaraAdapter()
        self.gitleaks = gitleaks or GitleaksAdapter()
        self.prometheus = prometheus or PrometheusMetricsAdapter()

    def get_status(self) -> dict[str, dict[str, object]]:
        adapters = (
            ("llm_guard", self.llm_guard),
            ("presidio", self.presidio),
            ("yara", self.yara),
            ("gitleaks", self.gitleaks),
            ("prometheus_client", self.prometheus),
        )
        return {
            name: {
                "available": bool(adapter.available),
                "active": bool(adapter.available),
                "fallback": not bool(adapter.available),
            }
            for name, adapter in adapters
        }

    def scan_text(self, text: str) -> list[AdapterResult]:
        return [
            self.llm_guard.scan_text(text),
            self.presidio.scan_text(text),
            self.gitleaks.scan_text(text),
        ]

    def scan_bytes(self, payload: bytes) -> list[AdapterResult]:
        return [self.yara.scan_bytes(payload)]

    @staticmethod
    def flagged_results(results: list[AdapterResult]) -> list[AdapterResult]:
        return [result for result in results if result.available and result.flagged]
