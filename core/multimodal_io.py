from __future__ import annotations

import base64
import io
import importlib.util
import os
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from pydantic import BaseModel, ConfigDict

from .advanced_defenses import (
    AdaptiveRiskEngine,
    CanaryHoneytokenMonitor,
    LanguagePolicyGate,
    SemanticIntentScorer,
)
from .dlp_filter import DLPFilter
from .injection_guard import InjectionGuard
from .models import DLPViolationError, PromptInjectionError


class IOPermissions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mic_enabled: bool = False
    camera_enabled: bool = False
    screen_enabled: bool = False
    browser_enabled: bool = False


class MultimodalIOError(RuntimeError):
    """Sanitized multimodal processing or permission failure."""


class MultimodalIO:
    MAX_AUDIO_BYTES = 512 * 1024
    MAX_FRAME_BYTES = 12 * 1024 * 1024

    def __init__(
        self,
        *,
        language_gate: LanguagePolicyGate,
        injection_guard: InjectionGuard,
        semantic_scorer: SemanticIntentScorer,
        risk_engine: AdaptiveRiskEngine,
        dlp_filter: DLPFilter,
        canary_monitor: CanaryHoneytokenMonitor,
        frame_processor: Callable[[bytes, str], str] | None = None,
    ) -> None:
        self.language_gate = language_gate
        self.injection_guard = injection_guard
        self.semantic_scorer = semantic_scorer
        self.risk_engine = risk_engine
        self.dlp_filter = dlp_filter
        self.canary_monitor = canary_monitor
        self.frame_processor = frame_processor
        self._permissions: dict[str, IOPermissions] = {}
        self._lock = threading.RLock()

    def get_permissions(self, session_id: str) -> IOPermissions:
        if not session_id:
            raise MultimodalIOError("Verified session is required")
        with self._lock:
            return self._permissions.get(session_id, IOPermissions()).model_copy(deep=True)

    def set_permissions(
        self,
        session_id: str,
        permissions: IOPermissions | Mapping[str, Any],
    ) -> IOPermissions:
        if not session_id:
            raise MultimodalIOError("Verified session is required")
        parsed = (
            permissions
            if isinstance(permissions, IOPermissions)
            else IOPermissions.model_validate(permissions)
        )
        with self._lock:
            self._permissions[session_id] = parsed
        return parsed.model_copy(deep=True)

    def inspect_voice_text(self, text: str, *, session_id: str) -> dict[str, Any]:
        if not self.get_permissions(session_id).mic_enabled:
            raise MultimodalIOError("Microphone permission is disabled")
        if not isinstance(text, str) or not text.strip() or len(text) > 12000:
            raise MultimodalIOError("Voice transcription is invalid or too large")
        if self.canary_monitor.inspect(text, session_id):
            self.risk_engine.add_signal(session_id, "voice_canary", severity="critical")
            raise DLPViolationError("Voice command blocked by canary detection")
        language = self.language_gate.inspect(text)
        injection = self.injection_guard.scan_input(language.scannable_text)
        semantic = self.semantic_scorer.score(language.scannable_text)
        self.risk_engine.add_signal(
            session_id,
            "voice_command",
            max(injection.risk_score, semantic.score, language.semantic_score),
        )
        if not injection.is_safe or semantic.score >= 50:
            raise PromptInjectionError("Voice command blocked by firewall")
        result = self.dlp_filter.scan_text(language.scannable_text)
        if result.blocked or result.findings:
            raise DLPViolationError("Voice command contains sensitive data")
        return {
            "text": result.sanitized_text,
            "language": language.language,
            "translated": language.translated,
            "risk_score": self.risk_engine.get_score(session_id)["score"],
        }

    def transcribe_audio(self, audio: bytes, *, session_id: str) -> str:
        if not self.get_permissions(session_id).mic_enabled:
            raise MultimodalIOError("Microphone permission is disabled")
        if not isinstance(audio, bytes) or not audio or len(audio) > self.MAX_AUDIO_BYTES:
            raise MultimodalIOError("Audio payload is empty or too large")
        if importlib.util.find_spec("faster_whisper") is None:
            raise MultimodalIOError("Local speech recognition is unavailable")
        model_path = Path(os.getenv("FASTER_WHISPER_MODEL", "")).expanduser()
        if not model_path.is_absolute() or not (model_path / "model.bin").is_file():
            raise MultimodalIOError("A local speech model directory is not configured")
        try:
            from faster_whisper import WhisperModel
            import numpy as np

            model = WhisperModel(str(model_path), device="cpu", compute_type="int8")
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getnchannels() not in {1, 2} or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                    raise MultimodalIOError("Audio format is not supported")
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
                if wav.getnchannels() == 2:
                    samples = samples.reshape(-1, 2).mean(axis=1).astype(np.int16)
                audio_data = samples.astype(np.float32) / 32768.0
            segments, _ = model.transcribe(audio_data, vad_filter=True)
            text = " ".join(segment.text for segment in segments)
        except MultimodalIOError:
            raise
        except Exception:
            raise MultimodalIOError("Local speech recognition failed") from None
        if not text.strip() or len(text) > 12000:
            raise MultimodalIOError("Audio transcription is invalid")
        return text

    def process_frame(
        self,
        frame: bytes,
        *,
        kind: Literal["camera", "screen"],
        session_id: str,
    ) -> dict[str, Any]:
        if kind not in {"camera", "screen"}:
            raise MultimodalIOError("Image source kind is invalid")
        permissions = self.get_permissions(session_id)
        enabled = permissions.camera_enabled if kind == "camera" else permissions.screen_enabled
        if not enabled:
            raise MultimodalIOError(f"{kind.title()} permission is disabled")
        if self.frame_processor is None:
            raise MultimodalIOError("No approved local vision adapter is available")
        if not isinstance(frame, bytes) or not frame or len(frame) > self.MAX_FRAME_BYTES:
            raise MultimodalIOError("Image payload is empty or too large")
        try:
            description = self.frame_processor(frame, kind)
        except Exception:
            raise MultimodalIOError("Local vision processing failed") from None
        if not isinstance(description, str) or len(description) > 20000:
            raise MultimodalIOError("Vision adapter returned invalid output")
        if self.canary_monitor.inspect(description, session_id):
            raise DLPViolationError("Vision output blocked by canary detection")
        try:
            language = self.language_gate.inspect(description)
            injection = self.injection_guard.scan_input(language.scannable_text)
            semantic = self.semantic_scorer.score(language.scannable_text)
        except PromptInjectionError:
            self.risk_engine.add_signal(session_id, "vision_injection", severity="high")
            raise PromptInjectionError("Vision output blocked by firewall") from None
        self.risk_engine.add_signal(
            session_id,
            "vision_description",
            max(injection.risk_score, semantic.score, language.semantic_score),
        )
        if not injection.is_safe or semantic.score >= 50:
            raise PromptInjectionError("Vision output blocked by firewall")
        scan = self.dlp_filter.scan_text(language.scannable_text)
        if scan.blocked:
            raise DLPViolationError("Vision output blocked by DLP")
        return {"description": scan.sanitized_text, "kind": kind}

    @staticmethod
    def decode_audio_base64(encoded: str) -> bytes:
        if not isinstance(encoded, str) or len(encoded) > (MultimodalIO.MAX_AUDIO_BYTES * 4 // 3 + 16):
            raise MultimodalIOError("Audio payload exceeds size limit")
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (ValueError, base64.binascii.Error):
            raise MultimodalIOError("Audio payload encoding is invalid") from None
        if not decoded or len(decoded) > MultimodalIO.MAX_AUDIO_BYTES:
            raise MultimodalIOError("Audio payload is empty or too large")
        return decoded
