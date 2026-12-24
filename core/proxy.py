from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError as FastAPIRequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .audit_killswitch import AuditKillSwitch
from .advanced_defenses import (
    AdaptiveRiskEngine,
    BehavioralAnomalyProfiler,
    CanaryHoneytokenMonitor,
    EgressAndDNSGuard,
    FilePayloadSanitizer,
    LanguagePolicyGate,
    ReplayableSessionRecorder,
    SemanticIntentScorer,
    SplitPayloadCorrelator,
)
from .agent_registry import AgentRegistry, CompanyType
from .company_orchestrator import (
    CompanyOrchestrator,
    WorkflowRunResult,
)
from .llm_provider import (
    LLMProviderError,
    LLMProviderGateway,
)
from .auth_gate import AuthGate, verify_passphrase
from .dlp_filter import DLPFilter
from .injection_guard import InjectionGuard
from .google_auth import GoogleOAuthError, GoogleOAuthPKCE
from .mission_engine import (
    BrowserResearchAdapter,
    MissionEngine,
    MissionError,
    MissionRequest,
    ResearchAdapter,
)
from .multimodal_io import IOPermissions, MultimodalIO, MultimodalIOError
from .models import (
    AuthenticationError,
    DLPViolationError,
    KillSwitchError,
    PromptInjectionError,
    ReplayAttackError,
    RequestValidationError,
    SecurityViolationError,
    SessionContext,
    TenantIsolationError,
    ToolPolicyError,
)
from .response_tools import SecurityToolRegistry
from .oss_adapters import OSSAdapterManager, TranslationAdapter
from .tenant_guard import TenantGuard
from .tool_inspector import (
    ToolCallRequest,
    ToolInspectionResult,
    ToolInspector,
)
from .stack_bridge import EnterpriseStackBridge


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"


def _read_env_setting(name: str, env_path: Path) -> str:
    environment_value = os.getenv(name)
    if environment_value is not None:
        return environment_value
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ""
    except OSError:
        raise RequestValidationError("Local environment file is unreadable") from None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() != name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if "\x00" in value or len(value) > 8192:
            raise RequestValidationError("Local environment value is invalid")
        return value
    return ""


class AuthTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    passphrase: str = Field(min_length=8)


class AgentMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    source_agent: str | None = None
    target_agent: str | None = None
    conversation_depth: int | None = Field(default=None, ge=0)


class AgentToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]


class AdminKillSwitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["activate", "deactivate"]
    reason: str = Field(default="administrator action", min_length=1, max_length=500)


class AgentPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=160)
    department: str | None = Field(default=None, min_length=1, max_length=100)
    company_type: CompanyType | None = None
    description: str | None = Field(default=None, min_length=1, max_length=1000)
    system_prompt: str | None = Field(default=None, min_length=1, max_length=12000)
    enabled: bool | None = None
    allowed_tools: list[str] | None = Field(default=None, max_length=20)
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] | None = None
    strict_language_gate: bool | None = None
    dlp_mode: Literal["mask", "block"] | None = None
    max_tokens: int | None = Field(default=None, ge=128, le=32768)

    @field_validator("allowed_tools")
    @classmethod
    def validate_allowed_tools(cls, tools: list[str] | None) -> list[str] | None:
        if tools is None:
            return tools
        if any(not tool or len(tool) > 100 for tool in tools):
            raise ValueError("tool names must be non-empty and at most 100 characters")
        if len(tools) != len(set(tools)):
            raise ValueError("allowed_tools cannot contain duplicates")
        return tools

    @model_validator(mode="after")
    def reject_explicit_nulls(self) -> AgentPatchRequest:
        if any(getattr(self, field_name) is None for field_name in self.model_fields_set):
            raise ValueError("Agent patch fields cannot be null")
        return self


class AgentToggleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class AgentPresetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_type: CompanyType


class AgentTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=12000)
    mode: Literal["sandbox", "live"] = "sandbox"


class CompanyWorkflowRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(min_length=1, max_length=100)
    objective: str = Field(min_length=1, max_length=12000)
    mode: Literal["sandbox", "live"] = "sandbox"
    auto_approve: bool = False


class CompanyRunDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    approved_by: str = Field(min_length=1, max_length=200)


class IOPermissionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    permissions: IOPermissions


class MissionRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    industry: Literal["real_estate", "recruiting", "ecommerce", "marketing", "sales_b2b", "custom"]
    location: str = Field(min_length=1, max_length=200)
    mission_goal: str = Field(min_length=1, max_length=4000)
    max_results: int = Field(default=20, ge=1, le=100)
    mode: Literal["sandbox", "live"] = "sandbox"


class VoiceCommandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript: str | None = Field(default=None, min_length=1, max_length=12000)
    audio_base64: str | None = Field(default=None, max_length=700_000)
    workflow_id: str | None = Field(default=None, max_length=100)
    mission: MissionRunRequest | None = None

    @model_validator(mode="after")
    def require_one_input_and_action(self) -> VoiceCommandRequest:
        if (self.transcript is None) == (self.audio_base64 is None):
            raise ValueError("Provide exactly one transcript or audio payload")
        if self.workflow_id is not None and self.mission is not None:
            raise ValueError("Choose either a workflow or a mission")
        return self


def create_app(
    rules_path: str | Path = DEFAULT_RULES_PATH,
    *,
    auth_gate: AuthGate | None = None,
    tenant_guard: TenantGuard | None = None,
    injection_guard: InjectionGuard | None = None,
    tool_inspector: ToolInspector | None = None,
    dlp_filter: DLPFilter | None = None,
    audit: AuditKillSwitch | None = None,
    response_registry: SecurityToolRegistry | None = None,
    oss_adapter_manager: OSSAdapterManager | None = None,
    translation_adapter: TranslationAdapter | None = None,
    agent_registry: AgentRegistry | None = None,
    llm_gateway: LLMProviderGateway | None = None,
    company_orchestrator: CompanyOrchestrator | None = None,
    stack_bridge: EnterpriseStackBridge | None = None,
    google_oauth: GoogleOAuthPKCE | None = None,
    multimodal_io: MultimodalIO | None = None,
    mission_engine: MissionEngine | None = None,
    research_adapter: ResearchAdapter | None = None,
    tool_executor: Callable[
        [ToolInspectionResult, SessionContext], Any
    ] | None = None,
    account_passphrases: dict[str, str] | None = None,
    account_roles: Mapping[
        str, Literal["agent", "user", "admin", "service"]
    ] | None = None,
    audit_log_path: str | Path = "/tmp/ai_firewall_audit.jsonl",
) -> FastAPI:
    import yaml

    rules_path = Path(rules_path)
    project_root = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else rules_path.resolve().parent.parent
    )
    env_file = Path(os.getenv("FIREWALL_ENV_FILE", str(project_root / ".env"))).resolve()
    with rules_path.open("r", encoding="utf-8") as rules_file:
        rules = yaml.safe_load(rules_file)
    if not isinstance(rules, dict):
        raise RequestValidationError("Firewall configuration is invalid")

    proxy_rules = rules.get("proxy", {})
    if not isinstance(proxy_rules, dict):
        proxy_rules = {}
    max_body_bytes = int(proxy_rules.get("max_body_bytes", 1048576))
    replay_window = int(proxy_rules.get("replay_window_seconds", 300))
    ip_limit = int(proxy_rules.get("per_ip_max_requests_per_minute", 120))
    tenant_limit = int(proxy_rules.get("per_tenant_max_requests_per_minute", 600))
    session_limit = int(proxy_rules.get("per_session_max_requests_per_minute", 300))

    auth_gate = auth_gate or AuthGate(rules_path=rules_path)
    tenant_guard = tenant_guard or TenantGuard(rules_path=rules_path)
    injection_guard = injection_guard or InjectionGuard(rules_path=rules_path)
    dlp_filter = dlp_filter or DLPFilter(rules_path=rules_path)
    tool_inspector = tool_inspector or ToolInspector(
        rules_path=rules_path,
        tenant_guard=tenant_guard,
    )
    audit = audit or AuditKillSwitch(
        dlp=dlp_filter,
        audit_log_path=audit_log_path,
        replay_window_seconds=replay_window,
        violation_threshold=int(rules.get("kill_switch", {}).get("violation_threshold", 5)),
    )
    response_registry = response_registry or SecurityToolRegistry(dlp=dlp_filter)
    risk_engine = AdaptiveRiskEngine()
    anomaly_profiler = BehavioralAnomalyProfiler()
    split_correlator = SplitPayloadCorrelator(injection_guard)
    semantic_scorer = SemanticIntentScorer()
    injection_rules = rules.get("injection_guard", {})
    translation_rules = (
        injection_rules.get("translation", {})
        if isinstance(injection_rules, dict)
        else {}
    )
    if not isinstance(translation_rules, dict):
        translation_rules = {}
    translation_adapter = translation_adapter or TranslationAdapter(
        endpoint=translation_rules.get("endpoint"),
        api_key=os.getenv("FIREWALL_TRANSLATION_API_KEY"),
        timeout_seconds=float(translation_rules.get("timeout_seconds", 2)),
        preferred_backend=str(translation_rules.get("backend", "auto")),
        allow_argos=bool(translation_rules.get("allow_argostranslate", True)),
        allow_deep_translator=bool(
            translation_rules.get("allow_deep_translator", False)
        ),
    )
    language_gate = LanguagePolicyGate(
        injection_guard,
        semantic_scorer,
        translation_adapter,
    )
    file_sanitizer = FilePayloadSanitizer()
    egress_guard = EgressAndDNSGuard(set())
    session_recorder = ReplayableSessionRecorder(dlp_filter)

    def activate_honeytoken_killswitch(session_id: str, token_hash: str) -> None:
        audit.activate_killswitch("canary honeytoken disclosure")
        response_registry.trigger_global_killswitch(
            reason="canary honeytoken disclosure"
        )
        audit.record_event(
            "CANARY_HONEYTOKEN_BREACH",
            "critical",
            {"session_id": session_id, "token_sha256": token_hash},
        )

    canary_monitor = CanaryHoneytokenMonitor(
        {secrets.token_urlsafe(32)},
        on_breach=activate_honeytoken_killswitch,
    )
    oss_adapter_manager = oss_adapter_manager or OSSAdapterManager()
    agent_registry = agent_registry or AgentRegistry(tool_inspector=tool_inspector)
    llm_gateway = llm_gateway or LLMProviderGateway.from_env()
    company_orchestrator = company_orchestrator or CompanyOrchestrator(
        agent_registry=agent_registry,
        llm_gateway=llm_gateway,
        language_gate=language_gate,
        injection_guard=injection_guard,
        semantic_scorer=semantic_scorer,
        dlp_filter=dlp_filter,
        canary_monitor=canary_monitor,
        risk_engine=risk_engine,
        response_tools=response_registry,
        session_recorder=session_recorder,
    )
    stack_bridge = stack_bridge or EnterpriseStackBridge(
        dlp_filter=dlp_filter,
        canary_monitor=canary_monitor,
        tool_inspector=tool_inspector,
        egress_guard=egress_guard,
        env_path=env_file,
    )
    google_oauth = google_oauth or GoogleOAuthPKCE(auth_gate, env_path=env_file)
    multimodal_io = multimodal_io or MultimodalIO(
        language_gate=language_gate,
        injection_guard=injection_guard,
        semantic_scorer=semantic_scorer,
        risk_engine=risk_engine,
        dlp_filter=dlp_filter,
        canary_monitor=canary_monitor,
    )
    mission_rules = rules.get("mission", {})
    if not isinstance(mission_rules, dict):
        raise RequestValidationError("Mission configuration is invalid")
    mission_enabled = mission_rules.get("enabled", True)
    if not isinstance(mission_enabled, bool):
        raise RequestValidationError("Mission enabled flag is invalid")
    reports_relative = Path(str(mission_rules.get("reports_directory", "reports")))
    if reports_relative.is_absolute() or ".." in reports_relative.parts:
        raise RequestValidationError("Mission report directory must remain inside the project")
    reports_root = (project_root / reports_relative).resolve()
    if reports_root != project_root and project_root not in reports_root.parents:
        raise RequestValidationError("Mission report directory must remain inside the project")
    research_hosts_env = str(mission_rules.get("research_hosts_env", "MISSION_RESEARCH_ALLOWED_HOSTS"))
    research_hosts = {
        host.strip().rstrip(".").casefold()
        for host in _read_env_setting(research_hosts_env, env_file).split(",")
        if host.strip()
    }
    if mission_engine is None:
        browser_adapter = research_adapter
        if browser_adapter is None:
            browser_adapter = BrowserResearchAdapter(
                language_gate=language_gate,
                injection_guard=injection_guard,
                dlp_filter=dlp_filter,
                canary_monitor=canary_monitor,
                allowed_hosts=research_hosts,
                reports_dir=reports_root,
            )
        mission_engine = MissionEngine(
            browser_adapter=browser_adapter,
            stack_bridge=stack_bridge,
            language_gate=language_gate,
            injection_guard=injection_guard,
            dlp_filter=dlp_filter,
            canary_monitor=canary_monitor,
            egress_guard=EgressAndDNSGuard(research_hosts),
            reports_dir=reports_root,
            max_results_per_mission=int(mission_rules.get("max_results_per_mission", 100)),
            max_report_bytes=int(mission_rules.get("max_report_bytes", 200_000)),
        )

    app = FastAPI(
        title="AI Agent Security Firewall",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.auth_gate = auth_gate
    app.state.tenant_guard = tenant_guard
    app.state.injection_guard = injection_guard
    app.state.dlp_filter = dlp_filter
    app.state.tool_inspector = tool_inspector
    app.state.tool_executor = tool_executor
    app.state.audit = audit
    app.state.response_registry = response_registry
    app.state.oss_adapter_manager = oss_adapter_manager
    app.state.agent_registry = agent_registry
    app.state.llm_gateway = llm_gateway
    app.state.company_orchestrator = company_orchestrator
    app.state.stack_bridge = stack_bridge
    app.state.google_oauth = google_oauth
    app.state.multimodal_io = multimodal_io
    app.state.mission_engine = mission_engine
    app.state.risk_engine = risk_engine
    app.state.anomaly_profiler = anomaly_profiler
    app.state.split_correlator = split_correlator
    app.state.semantic_scorer = semantic_scorer
    app.state.translation_adapter = translation_adapter
    app.state.language_gate = language_gate
    app.state.canary_monitor = canary_monitor
    app.state.egress_guard = egress_guard
    app.state.file_sanitizer = file_sanitizer
    app.state.session_recorder = session_recorder
    app.state.account_passphrases = dict(account_passphrases or {})
    app.state.account_roles = dict(account_roles or {})
    app.state.max_body_bytes = max_body_bytes

    app.state.ip_windows = {}
    app.state.tenant_windows = {}
    app.state.session_windows = {}

    security_headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'",
    }

    def _client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def _sliding_window(
        windows: dict[str, list[float]],
        key: str,
        limit: int,
    ) -> bool:
        now = time.monotonic()
        window = windows.setdefault(key, [])
        window[:] = [timestamp for timestamp in window if now - timestamp <= 60]
        if len(window) >= limit:
            return True
        window.append(now)
        return False

    def _auth_fail(request_id: str, ip: str, tenant_id: str | None = None) -> JSONResponse:
        audit.record_event(
            "AUTHENTICATION_FAILURE",
            "high",
            {"request_id": request_id, "ip": ip, "tenant_id": tenant_id},
        )
        audit.register_violation(
            "ip",
            ip,
            ip=ip,
            tenant_id=tenant_id,
            severity="high",
        )
        response_registry.trigger_playbooks(
            "BRUTE_FORCE",
            "high",
            {"ip": ip, "tenant_id": tenant_id, "request_id": request_id},
        )
        return _generic_error(
            "AUTHENTICATION_FAILED",
            request_id,
        )

    def _generic_error(code: str, request_id: str) -> JSONResponse:
        payload = {"error": {"code": code, "request_id": request_id}}
        return JSONResponse(status_code=401 if code == "AUTHENTICATION_FAILED" else 400, content=payload)

    def _violation_response(
        code: str,
        request_id: str,
        status_code: int,
    ) -> JSONResponse:
        payload = {"error": {"code": code, "request_id": request_id}}
        response = JSONResponse(status_code=status_code, content=payload)
        for key, value in security_headers.items():
            response.headers[key] = value
        return response

    async def _sleep_tarpit(ip: str) -> None:
        seconds = response_registry.tarpit_seconds.get(ip)
        if seconds:
            await asyncio.sleep(min(5.0, seconds))

    def _require_replay(request: Request) -> tuple[str, str]:
        nonce = request.headers.get("x-request-nonce")
        timestamp = request.headers.get("x-request-timestamp")
        audit.check_request_nonce(nonce, timestamp)
        return str(nonce), str(timestamp)

    def _require_kill_switch(
        request: Request,
        session: SessionContext | None = None,
        *,
        allow_global_recovery: bool = False,
    ) -> None:
        ip = _client_ip(request)
        audit.check_killswitch(
            ip=ip,
            tenant_id=session.tenant_id if session else None,
            session_id=session.session_id if session else None,
            allow_global_recovery=allow_global_recovery,
        )
        if ip in response_registry.blocked_ips_until:
            if response_registry.blocked_ips_until[ip] > time.monotonic():
                raise KillSwitchError("Source IP is blocked")
            response_registry.blocked_ips_until.pop(ip, None)

    def _require_verified_session(
        request: Request,
        *,
        allow_global_recovery: bool = False,
    ) -> SessionContext:
        authorization = request.headers.get("authorization")
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthenticationError("Bearer authentication is required")
        token = authorization[7:].strip()
        session = auth_gate.verify_session_token(token)
        if session.session_id in response_registry.revoked_sessions:
            raise AuthenticationError("Session is revoked")
        if session.session_id in response_registry.revoked_jtis:
            raise AuthenticationError("Session is revoked")
        if session.session_id in audit._session_locks:
            audit.check_killswitch(
                session_id=session.session_id,
                allow_global_recovery=allow_global_recovery,
            )
        _require_kill_switch(
            request,
            session,
            allow_global_recovery=allow_global_recovery,
        )
        return session

    def _check_ip_and_identity_rates(
        request: Request,
        session: SessionContext | None,
        tenant_id: str | None,
    ) -> None:
        ip = _client_ip(request)
        if _sliding_window(app.state.ip_windows, ip, ip_limit):
            audit.register_violation("ip", ip, ip=ip, tenant_id=tenant_id, session_id=session.session_id if session else None)
            raise RateLimitExceeded("Per-IP request rate exceeded")
        if tenant_id and _sliding_window(app.state.tenant_windows, tenant_id, tenant_limit):
            raise RateLimitExceeded("Per-tenant request rate exceeded")
        if session and _sliding_window(app.state.session_windows, session.session_id, session_limit):
            raise RateLimitExceeded("Per-session request rate exceeded")

    @app.middleware("http")
    async def http_hygiene(request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        if request.method in {"POST", "PUT", "PATCH"}:
            content_type = request.headers.get("content-type", "")
            if content_type.split(";", 1)[0].strip().lower() != "application/json":
                return _violation_response("INVALID_CONTENT_TYPE", request_id, 415)
            transfer_encoding = request.headers.get("transfer-encoding")
            content_length = request.headers.get("content-length")
            if transfer_encoding or (transfer_encoding and content_length):
                return _violation_response("HTTP_REQUEST_SMUGGLING", request_id, 400)
            body = await request.body()
            if len(body) > max_body_bytes:
                return _violation_response("REQUEST_TOO_LARGE", request_id, 413)

        response = await call_next(request)

        for key, value in security_headers.items():
            if key not in response.headers:
                response.headers[key] = value
        return response

    @app.exception_handler(FastAPIRequestValidationError)
    async def validation_handler(request: Request, exc: FastAPIRequestValidationError):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        audit.record_event(
            "BURP_PARAMETER_POLLUTION",
            "high",
            {"request_id": request_id, "path": request.url.path},
        )
        ip = _client_ip(request)
        response_registry.trigger_playbooks(
            "BURP_PARAMETER_POLLUTION",
            "high",
            {"ip": ip, "request_id": request_id},
        )
        return _violation_response("INVALID_REQUEST", request_id, 400)

    @app.exception_handler(SecurityViolationError)
    async def security_handler(request: Request, exc: SecurityViolationError):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        code = exc.code
        status = 400
        event_type = "SECURITY_VIOLATION"
        if isinstance(exc, AuthenticationError):
            status = 401
        elif isinstance(exc, ReplayAttackError):
            status = 409
            event_type = "REPLAY_ATTACK"
        elif isinstance(exc, KillSwitchError):
            status = 409
        elif isinstance(exc, DLPViolationError):
            status = 422
            event_type = "DLP_SECRET_LEAK"
        elif isinstance(exc, PromptInjectionError):
            status = 400
            event_type = "PROMPT_INJECTION"
        elif isinstance(exc, TenantIsolationError):
            event_type = "SQL_INJECTION"
        elif isinstance(exc, ToolPolicyError):
            event_type = "TOOL_POLICY_VIOLATION"
        audit.record_event(
            event_type,
            "high",
            {"request_id": request_id, "code": code},
        )
        ip = _client_ip(request)
        playbook_context = {"ip": ip, "request_id": request_id}
        if event_type == "PROMPT_INJECTION":
            response_registry.trigger_playbooks(
                "PROMPT_INJECTION",
                "high",
                playbook_context,
            )
        elif event_type == "DLP_SECRET_LEAK":
            response_registry.trigger_playbooks(
                "DLP_SECRET_LEAK",
                "critical",
                playbook_context,
            )
        elif event_type == "REPLAY_ATTACK":
            response_registry.trigger_playbooks(
                "REPLAY_ATTACK",
                "high",
                playbook_context,
            )
        return _violation_response(code, request_id, status)

    @app.exception_handler(RateLimitExceeded)
    async def rate_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        ip = _client_ip(request)
        await _sleep_tarpit(ip)
        response_registry.trigger_playbooks(
            "RATE_LIMIT_EXCEEDED",
            "high",
            {"ip": ip, "request_id": request_id},
        )
        return _violation_response("RATE_LIMIT_EXCEEDED", request_id, 429)

    @app.get("/health")
    async def health():
        if audit.is_global_active():
            raise KillSwitchError("Global kill switch is active")
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        tenant_count = len(app.state.tenant_windows)
        session_count = len(app.state.session_windows)
        risk_snapshot = risk_engine.snapshot()
        high_risk_sessions = sum(
            1 for item in risk_snapshot.values()
            if item.get("score", 0) >= 70
        )
        payload = (
            "# HELP ai_firewall_up Gateway availability.\n"
            "# TYPE ai_firewall_up gauge\n"
            "ai_firewall_up 1\n"
            "# HELP ai_firewall_active_tenants Count of tenant rate-limit windows.\n"
            "# TYPE ai_firewall_active_tenants gauge\n"
            f"ai_firewall_active_tenants {tenant_count}\n"
            "# HELP ai_firewall_active_sessions Count of session rate-limit windows.\n"
            "# TYPE ai_firewall_active_sessions gauge\n"
            f"ai_firewall_active_sessions {session_count}\n"
            "# HELP ai_firewall_high_risk_sessions Count of sessions at or above risk 70.\n"
            "# TYPE ai_firewall_high_risk_sessions gauge\n"
            f"ai_firewall_high_risk_sessions {high_risk_sessions}\n"
        )
        return PlainTextResponse(payload, media_type="text/plain")

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard():
        dashboard_path = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"
        nonce = secrets.token_urlsafe(18)
        document = dashboard_path.read_text(encoding="utf-8").replace(
            "{{CSP_NONCE}}",
            nonce,
        )
        response = HTMLResponse(
            content=document,
            headers={
                "Content-Security-Policy": (
                    "default-src 'none'; "
                    f"script-src 'nonce-{nonce}'; "
                    f"style-src 'nonce-{nonce}'; "
                    "connect-src 'self'; base-uri 'none'; "
                    "form-action 'none'; frame-ancestors 'none'"
                )
            },
        )
        return response

    @app.post("/auth/token")
    async def mint_token(request: Request, body: AuthTokenRequest):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        ip = _client_ip(request)
        _require_replay(request)
        _require_kill_switch(request)
        if _sliding_window(app.state.ip_windows, ip, ip_limit):
            return _auth_fail(request_id, ip, body.tenant_id)

        hashed = app.state.account_passphrases.get(body.tenant_id)
        valid = bool(hashed) and verify_passphrase(body.passphrase, hashed)
        if not valid:
            await asyncio.sleep(0.15)
            return _auth_fail(request_id, ip, body.tenant_id)

        token = auth_gate.issue_session_token(
            tenant_id=body.tenant_id,
            role=app.state.account_roles.get(body.tenant_id, "user"),
            session_id=body.session_id,
        )
        audit.record_event(
            "SESSION_ISSUED",
            "low",
            {"request_id": request_id, "tenant_id": body.tenant_id, "session_id": body.session_id},
        )
        # A newly minted JWT is intentionally delivered as a credential. Scan
        # the non-secret response metadata; never send the JWT to audit/DLP logs.
        token_type = dlp_filter.guard_output("Bearer", action_override="mask")
        return {"access_token": token, "token_type": token_type}

    @app.post("/agent/message")
    async def agent_message(request: Request, body: AgentMessageRequest):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)

        if canary_monitor.inspect(body.message, session.session_id):
            raise KillSwitchError("Canary honeytoken disclosure detected")
        try:
            language_result = language_gate.inspect(body.message)
        except PromptInjectionError:
            script, language, _ = LanguagePolicyGate.detect_script(body.message)
            risk_engine.add_signal(
                session.session_id,
                "language_policy_gate",
                severity="critical",
                details=f"blocked:{script}:{language}",
            )
            session_recorder.record(
                session.session_id,
                "language_gate_block",
                {
                    "request_id": request_id,
                    "script": script,
                    "language": language,
                    "translated": False,
                    "flagged": True,
                },
            )
            raise

        message_to_scan = language_result.scannable_text
        risk_engine.add_signal(
            session.session_id,
            "language_policy_gate",
            language_result.semantic_score,
            details=(
                f"script={language_result.script};language={language_result.language};"
                f"translated={language_result.translated};flagged={language_result.flagged}"
            ),
        )
        semantic_result = semantic_scorer.score(message_to_scan)
        if semantic_result.anomalous:
            risk_engine.add_signal(
                session.session_id,
                "semantic_intent",
                semantic_result.score,
                details=",".join(semantic_result.reasons),
            )
            if semantic_result.score >= 60:
                raise PromptInjectionError("Semantic injection intent detected")
        if split_correlator.add_turn(session.session_id, message_to_scan):
            risk_engine.add_signal(
                session.session_id,
                "split_payload",
                severity="critical",
            )
            raise PromptInjectionError("Correlated prompt injection detected")

        input_scan = injection_guard.scan_input(message_to_scan)
        risk_engine.add_signal(
            session.session_id,
            "injection_guard",
            input_scan.risk_score,
            details=",".join(input_scan.matched_rules),
        )
        anomaly = anomaly_profiler.observe(
            body.source_agent or "agent",
            session.session_id,
            input_length=len(message_to_scan),
        )
        if anomaly.anomalous:
            risk_engine.add_signal(
                session.session_id,
                "behavioral_anomaly",
                anomaly.score,
                details=",".join(anomaly.reasons),
            )

        adapter_results = oss_adapter_manager.scan_text(message_to_scan)
        risk_engine.merge_adapter_findings(session.session_id, adapter_results)
        if any(result.available and result.flagged for result in adapter_results):
            raise PromptInjectionError("Optional security scanner flagged input")

        if body.source_agent and body.target_agent:
            sandboxed = injection_guard.guard_agent_message(
                body.source_agent,
                body.target_agent,
                message_to_scan,
                session.session_id,
                body.conversation_depth,
            )
        else:
            sandboxed = injection_guard.guard_input(message_to_scan)

        result = dlp_filter.scan_text(
            f"acknowledged tenant={session.tenant_id} data={sandboxed}"
        )
        if result.blocked:
            audit.record_event("DLP_SECRET_LEAK", "critical", {"request_id": request_id})
            response_registry.trigger_playbooks(
                "DLP_SECRET_LEAK",
                "critical",
                {"tenant_id": session.tenant_id, "session_id": session.session_id, "request_id": request_id},
            )
            raise DLPViolationError("Response blocked by DLP policy")
        session_recorder.record(
            session.session_id,
            "agent_message",
            {
                "request_id": request_id,
                "message": message_to_scan,
                "language": language_result.language,
                "script": language_result.script,
                "translated": language_result.translated,
                "translation_provider": language_result.translation_provider,
                "flagged": language_result.flagged,
                "response": "accepted",
            },
        )
        oss_adapter_manager.prometheus.increment("requests")
        oss_adapter_manager.prometheus.set_risk_score(
            session.session_id,
            risk_engine.get_score(session.session_id)["score"],
        )
        output = dlp_filter.sanitize_payload(
            {"status": "accepted", "sandboxed": sandboxed}
        )
        return output

    @app.post("/agent/tool-call")
    async def agent_tool_call(request: Request, body: AgentToolCallRequest):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)

        try:
            if body.tool_name == "read_file":
                path = body.arguments.get("path")
                if isinstance(path, str):
                    try:
                        file_sanitizer.sanitize(path, b"")
                    except ValueError as exc:
                        raise ToolPolicyError("File path violates security policy") from exc
            for value in body.arguments.values():
                if isinstance(value, str) and (
                    value.startswith(("http://", "https://"))
                    or value.startswith(("ftp://", "gopher://"))
                ):
                    if not egress_guard.check_destination(value):
                        raise ToolPolicyError("Outbound network destination is blocked")
            result = tool_inspector.inspect_tool_call(
                ToolCallRequest(tool_name=body.tool_name, arguments=body.arguments),
                session,
            )
        except TenantIsolationError as exc:
            audit.record_event(
                "SQL_INJECTION",
                "critical",
                {"request_id": request_id, "tenant_id": session.tenant_id, "session_id": session.session_id},
            )
            audit.register_violation(
                "tenant",
                session.tenant_id,
                tenant_id=session.tenant_id,
                session_id=session.session_id,
                severity="critical",
            )
            response_registry.trigger_playbooks(
                "SQL_INJECTION",
                "critical",
                {
                    "tenant_id": session.tenant_id,
                    "session_id": session.session_id,
                    "jti": session.session_id,
                    "request_id": request_id,
                },
            )
            raise exc
        except ToolPolicyError as exc:
            audit.record_event(
                "TOOL_POLICY_VIOLATION",
                "high",
                {"request_id": request_id, "tenant_id": session.tenant_id, "session_id": session.session_id},
            )
            response_registry.trigger_playbooks(
                "TOOL_POLICY_VIOLATION",
                "high",
                {"tenant_id": session.tenant_id, "session_id": session.session_id, "request_id": request_id},
            )
            raise exc

        response_payload = {
            "allowed": result.allowed,
            "tool_name": result.tool_name,
            "sanitized_arguments": result.sanitized_arguments,
        }
        if tool_executor is not None:
            try:
                tool_output = tool_executor(result, session)
            except Exception:
                audit.record_event(
                    "TOOL_EXECUTION_FAILURE",
                    "high",
                    {
                        "request_id": request_id,
                        "tool_name": body.tool_name,
                        "session_id": session.session_id,
                    },
                )
                raise ToolPolicyError("Tool execution failed")
            sanitized_tool_output = dlp_filter.sanitize_payload(tool_output)
            output_scan = dlp_filter.scan_payload(sanitized_tool_output)
            if output_scan.blocked:
                audit.record_event(
                    "DLP_SECRET_LEAK",
                    "critical",
                    {
                        "request_id": request_id,
                        "tool_name": body.tool_name,
                        "session_id": session.session_id,
                    },
                )
                raise DLPViolationError("Tool output blocked by DLP policy")
            response_payload["output"] = sanitized_tool_output
        if canary_monitor.inspect(
            json.dumps(response_payload),
            session.session_id,
        ):
            raise KillSwitchError("Canary honeytoken disclosure detected")
        session_recorder.record(
            session.session_id,
            "tool_call",
            {
                "request_id": request_id,
                "tool_name": body.tool_name,
                "arguments": body.arguments,
                "allowed": result.allowed,
            },
        )
        dlp_result = dlp_filter.scan_payload(response_payload)
        if dlp_result.blocked:
            raise DLPViolationError("Tool output blocked by DLP policy")
        return dlp_filter.sanitize_payload(response_payload)

    def _require_admin(session: SessionContext) -> None:
        if session.role != "admin":
            raise AuthenticationError("Administrator role is required")

    @app.post("/admin/killswitch")
    async def admin_killswitch(request: Request, body: AdminKillSwitchRequest):
        _require_replay(request)
        session = _require_verified_session(
            request,
            allow_global_recovery=body.action == "deactivate",
        )
        _require_admin(session)
        if body.action == "activate":
            audit.activate_killswitch(body.reason)
            response_registry.trigger_global_killswitch(reason=body.reason)
        else:
            audit.deactivate_killswitch()
            response_registry.global_killswitch = False
        return {"status": "ok", "action": body.action}

    @app.get("/admin/audit-logs")
    async def admin_audit_logs(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        entries = dlp_filter.sanitize_payload(audit.recent_entries())
        return {"logs": entries}

    @app.get("/admin/tools")
    async def admin_tools(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        return {
            "tools": list(SecurityToolRegistry.TOOL_NAMES),
            "execution_counts": dict(response_registry.execution_counts),
            "playbooks": dict(response_registry.playbooks),
        }

    @app.get("/admin/risk-scores")
    async def admin_risk_scores(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        return {"risk_scores": risk_engine.snapshot()}

    @app.get("/admin/session-replay/{session_id}")
    async def admin_session_replay(request: Request, session_id: str):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        return {"session_id": session_id, "events": session_recorder.replay(session_id)}

    @app.get("/admin/oss-status")
    async def admin_oss_status(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        return {"adapters": oss_adapter_manager.get_status()}

    @app.get("/agents")
    async def list_agents(
        request: Request,
        department: str | None = None,
        company_type: CompanyType | None = None,
        search: str | None = None,
        enabled_only: bool = False,
    ):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        agents = agent_registry.list_agents(
            department=department,
            company_type=company_type,
            search=search,
            enabled_only=enabled_only,
        )
        return {"agents": [agent.model_dump(mode="json") for agent in agents]}

    @app.get("/agents/{agent_id}")
    async def get_agent(request: Request, agent_id: str):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            agent = agent_registry.get_agent(agent_id)
        except KeyError:
            return _violation_response(
                "AGENT_NOT_FOUND",
                getattr(request.state, "request_id", str(uuid.uuid4())),
                404,
            )
        return agent.model_dump(mode="json")

    @app.patch("/agents/{agent_id}")
    async def patch_agent(
        request: Request,
        agent_id: str,
        body: AgentPatchRequest,
    ):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            agent = agent_registry.update_agent(
                agent_id,
                body.model_dump(exclude_unset=True),
            )
        except KeyError:
            return _violation_response(
                "AGENT_NOT_FOUND",
                getattr(request.state, "request_id", str(uuid.uuid4())),
                404,
            )
        return agent.model_dump(mode="json")

    @app.post("/agents/{agent_id}/toggle")
    async def toggle_agent(
        request: Request,
        agent_id: str,
        body: AgentToggleRequest,
    ):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            agent = agent_registry.toggle_agent(agent_id, body.enabled)
        except KeyError:
            return _violation_response(
                "AGENT_NOT_FOUND",
                getattr(request.state, "request_id", str(uuid.uuid4())),
                404,
            )
        return agent.model_dump(mode="json")

    @app.post("/agents/preset")
    async def apply_agent_preset(request: Request, body: AgentPresetRequest):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        agents = agent_registry.apply_company_preset(body.company_type)
        return {
            "updated_count": len(agents),
            "company_type": body.company_type,
        }

    @app.post("/agents/{agent_id}/test")
    async def test_agent(
        request: Request,
        agent_id: str,
        body: AgentTestRequest,
    ):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            agent = agent_registry.get_agent(agent_id)
        except KeyError:
            return _violation_response("AGENT_NOT_FOUND", request_id, 404)

        session_id = session.session_id
        active_tools: list[str] = []
        block_reason: str | None = None
        event_type: str | None = None
        severity = "high"
        provider_used = "none"
        sanitized_output = "Agent test passed; simulation only."

        def block_test(reason: str, event: str, level: str = "high") -> dict[str, Any]:
            nonlocal active_tools, block_reason, event_type, severity
            block_reason = reason
            event_type = event
            severity = level
            risk_engine.add_signal(
                session_id,
                "agent_registry_test",
                severity=level,
                details=reason,
            )
            execution = response_registry.trigger_playbooks(
                event,
                level,
                {
                    "tenant_id": session.tenant_id,
                    "session_id": session_id,
                    "jti": session_id,
                    "agent_id": agent_id,
                    "request_id": request_id,
                },
            )
            active_tools = list(execution.get("tools", []))
            audit.record_event(
                event,
                level,
                {
                    "request_id": request_id,
                    "tenant_id": session.tenant_id,
                    "session_id": session_id,
                    "agent_id": agent_id,
                    "reason": reason,
                },
            )
            return build_test_result(False)

        def build_test_result(allowed: bool) -> dict[str, Any]:
            output = "[BLOCKED]" if not allowed else sanitized_output
            safe_output = dlp_filter.guard_output(
                output,
                action_override="mask",
            )
            payload = {
                "allowed": allowed,
                "blocked_reason": block_reason,
                "risk_score": risk_engine.get_score(session_id)["score"],
                "active_tools_triggered": active_tools,
                "provider_used": provider_used,
                "sanitized_output": safe_output,
            }
            return dlp_filter.sanitize_payload(payload, action_override="mask")

        if not agent.enabled:
            return block_test("AGENT_DISABLED", "TOOL_POLICY_VIOLATION")

        if canary_monitor.inspect(body.message, session_id):
            return block_test(
                "CANARY_TOKEN_DETECTED",
                "DLP_SECRET_LEAK",
                "critical",
            )

        try:
            language_result = language_gate.inspect(body.message)
        except PromptInjectionError:
            script, language, _ = LanguagePolicyGate.detect_script(body.message)
            gate_reason = (
                "LANGUAGE_POLICY_BLOCKED"
                if script not in {"Latin", "Arabic", "Franco-Arabic"}
                else "PROMPT_INJECTION_BLOCKED"
            )
            risk_engine.add_signal(
                session_id,
                "language_policy_gate",
                severity="critical",
                details=f"blocked:{script}:{language}",
            )
            return block_test(gate_reason, "PROMPT_INJECTION", "high")

        message_to_scan = language_result.scannable_text
        risk_engine.add_signal(
            session_id,
            "language_policy_gate",
            language_result.semantic_score,
            details=(
                f"script={language_result.script};language={language_result.language};"
                f"translated={language_result.translated}"
            ),
        )

        injection_result = injection_guard.scan_input(message_to_scan)
        semantic_result = semantic_scorer.score(message_to_scan)
        risk_engine.add_signal(
            session_id,
            "injection_guard",
            injection_result.risk_score,
            details=",".join(injection_result.matched_rules),
        )
        risk_engine.add_signal(
            session_id,
            "semantic_intent",
            semantic_result.score,
            details=",".join(semantic_result.reasons),
        )
        if not injection_result.is_safe or semantic_result.score >= 60:
            return block_test("PROMPT_INJECTION_BLOCKED", "PROMPT_INJECTION")
        if split_correlator.add_turn(session_id, message_to_scan):
            return block_test("CORRELATED_PROMPT_INJECTION", "PROMPT_INJECTION")

        input_dlp = dlp_filter.scan_text(
            message_to_scan,
            action_override=agent.dlp_mode,
        )
        if input_dlp.findings:
            risk_engine.add_signal(
                session_id,
                "dlp_input",
                severity="critical" if input_dlp.blocked else "medium",
                details=",".join(finding.rule_name for finding in input_dlp.findings),
            )
        if input_dlp.blocked:
            return block_test("DLP_POLICY_BLOCKED", "DLP_SECRET_LEAK", "critical")

        if canary_monitor.inspect(input_dlp.sanitized_text, session_id):
            return block_test(
                "CANARY_TOKEN_DETECTED",
                "DLP_SECRET_LEAK",
                "critical",
            )

        try:
            injection_guard.guard_input(input_dlp.sanitized_text)
        except PromptInjectionError:
            return block_test("PROMPT_INJECTION_BLOCKED", "PROMPT_INJECTION")

        try:
            provider_response = llm_gateway.generate_for_agent(
                agent,
                input_dlp.sanitized_text,
                session.tenant_id,
                mode=body.mode,
                dlp_filter=dlp_filter,
                canary_monitor=canary_monitor,
            )
            provider_text = (
                provider_response.text
                if hasattr(provider_response, "text")
                else str(provider_response)
            )
            provider_used = (
                provider_response.provider_used
                if hasattr(provider_response, "provider_used")
                else "unknown"
            )
        except LLMProviderError as exc:
            message = str(exc).casefold()
            if "canary" in message:
                return block_test(
                    "CANARY_TOKEN_DETECTED",
                    "DLP_SECRET_LEAK",
                    "critical",
                )
            if "dlp" in message or "secret" in message:
                return block_test("DLP_OUTPUT_BLOCKED", "DLP_SECRET_LEAK", "critical")
            return block_test("LLM_PROVIDER_FAILURE", "PROMPT_INJECTION", "high")

        if canary_monitor.inspect(provider_text, session_id):
            return block_test(
                "CANARY_TOKEN_DETECTED",
                "DLP_SECRET_LEAK",
                "critical",
            )

        output_scan = dlp_filter.scan_text(
            provider_text,
            action_override=agent.dlp_mode,
        )
        if output_scan.blocked or output_scan.findings:
            return block_test("DLP_OUTPUT_BLOCKED", "DLP_SECRET_LEAK", "critical")
        sanitized_output = output_scan.sanitized_text
        audit.record_event(
            "AGENT_TEST_COMPLETED",
            "low",
            {
                "request_id": request_id,
                "tenant_id": session.tenant_id,
                "session_id": session_id,
                "agent_id": agent_id,
                "translated": language_result.translated,
            },
        )
        return build_test_result(True)

    @app.get("/company/org-chart")
    async def company_org_chart(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        chart = company_orchestrator.get_org_chart()
        return {
            "departments": [
                department.model_dump(mode="json")
                for department in chart
            ]
        }

    @app.get("/company/workflows")
    async def company_workflows(
        request: Request,
        company_type: str | None = None,
    ):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        workflows = company_orchestrator.list_workflows(company_type)
        return {
            "workflows": [
                workflow.model_dump(mode="json")
                for workflow in workflows
            ]
        }

    @app.get("/company/workflows/{workflow_id}")
    async def company_workflow_detail(request: Request, workflow_id: str):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            workflow = company_orchestrator.get_workflow(workflow_id)
        except KeyError:
            return _violation_response("WORKFLOW_NOT_FOUND", getattr(request.state, "request_id", str(uuid.uuid4())), 404)
        return workflow.model_dump(mode="json")

    def _store_enterprise_run(run: WorkflowRunResult) -> None:
        with company_orchestrator._lock:
            if len(company_orchestrator._runs) >= company_orchestrator._max_paused_runs:
                oldest = next(iter(company_orchestrator._runs), None)
                if oldest is not None:
                    company_orchestrator._runs.pop(oldest, None)
                    company_orchestrator._run_context.pop(oldest, None)
            company_orchestrator._runs[run.run_id] = run

    def _preblocked_workflow_run(
        workflow_id: str,
        tenant_id: str,
        mode: str,
        reason: str,
        event_type: str,
        session_id: str,
        request_id: str,
        severity: str = "critical",
    ) -> WorkflowRunResult:
        active = response_registry.trigger_playbooks(
            event_type,
            severity,
            {
                "tenant_id": tenant_id,
                "session_id": session_id,
                "jti": session_id,
                "request_id": request_id,
                "reason": reason,
            },
        )
        audit.record_event(
            event_type,
            severity,
            {
                "tenant_id": tenant_id,
                "session_id": session_id,
                "workflow_id": workflow_id,
                "request_id": request_id,
                "reason": reason,
            },
        )
        run = WorkflowRunResult(
            run_id=str(uuid.uuid4()),
            workflow_id=workflow_id,
            tenant_id=tenant_id,
            mode="sandbox" if mode == "sandbox" else "live",
            status="blocked",
            total_hops=0,
            max_risk_score=100,
            steps=[],
            final_summary="[BLOCKED]",
        )
        _store_enterprise_run(run)
        return run

    @app.post("/company/workflows/run")
    async def company_run_workflow(
        request: Request,
        body: CompanyWorkflowRunRequest,
    ):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)

        if canary_monitor.inspect(body.objective, session.session_id):
            return _preblocked_workflow_run(
                body.workflow_id,
                session.tenant_id,
                body.mode,
                "CANARY_HONEYTOKEN_OBJECTIVE",
                "DLP_SECRET_LEAK",
                session.session_id,
                request_id,
            ).model_dump(mode="json")

        dlp_result = dlp_filter.scan_text(body.objective)
        if dlp_result.blocked or dlp_result.findings:
            return _preblocked_workflow_run(
                body.workflow_id,
                session.tenant_id,
                body.mode,
                "SECRET_DLP_OBJECTIVE",
                "DLP_SECRET_LEAK",
                session.session_id,
                request_id,
            ).model_dump(mode="json")

        try:
            language_gate.inspect(body.objective)
            semantic = semantic_scorer.score(body.objective)
            injection = injection_guard.scan_input(body.objective)
            if not injection.is_safe or semantic.score >= 50:
                raise PromptInjectionError("Objective prompt injection detected")
        except PromptInjectionError:
            return _preblocked_workflow_run(
                body.workflow_id,
                session.tenant_id,
                body.mode,
                "PROMPT_INJECTION_OBJECTIVE",
                "PROMPT_INJECTION",
                session.session_id,
                request_id,
                "high",
            ).model_dump(mode="json")

        try:
            workflow = company_orchestrator.get_workflow(body.workflow_id)
        except KeyError:
            return _violation_response("WORKFLOW_NOT_FOUND", request_id, 404)

        if body.auto_approve and session.role != "admin" and any(
            step.requires_approval for step in workflow.steps
        ):
            raise AuthenticationError(
                "Non-admin callers cannot auto-approve sensitive workflow steps"
            )

        run = company_orchestrator.run_workflow(
            body.workflow_id,
            body.objective,
            session.tenant_id,
            session.session_id,
            mode=body.mode,
            auto_approve=body.auto_approve if session.role == "admin" else False,
        )
        _store_enterprise_run(run)
        return run.model_dump(mode="json")

    @app.get("/company/runs")
    async def company_runs(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        with company_orchestrator._lock:
            runs = list(company_orchestrator._runs.values())
        if session.role != "admin":
            runs = [run for run in runs if run.tenant_id == session.tenant_id]
        return {
            "runs": [run.model_dump(mode="json") for run in runs]
        }

    @app.get("/company/runs/{run_id}")
    async def company_run_detail(request: Request, run_id: str):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        with company_orchestrator._lock:
            run = company_orchestrator._runs.get(run_id)
        if run is None:
            return _violation_response("WORKFLOW_RUN_NOT_FOUND", getattr(request.state, "request_id", str(uuid.uuid4())), 404)
        if session.role != "admin" and run.tenant_id != session.tenant_id:
            return _violation_response("WORKFLOW_RUN_TENANT_MISMATCH", getattr(request.state, "request_id", str(uuid.uuid4())), 403)
        return run.model_dump(mode="json")

    @app.post("/company/runs/{run_id}/decision")
    async def company_run_decision(
        request: Request,
        run_id: str,
        body: CompanyRunDecisionRequest,
    ):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            run = company_orchestrator.resume_workflow(
                run_id,
                body.approved_by,
                body.decision,
            )
        except KeyError:
            return _violation_response("WORKFLOW_RUN_NOT_FOUND", getattr(request.state, "request_id", str(uuid.uuid4())), 404)
        except ValueError:
            return _violation_response("INVALID_WORKFLOW_DECISION", getattr(request.state, "request_id", str(uuid.uuid4())), 400)
        _store_enterprise_run(run)
        return run.model_dump(mode="json")

    @app.get("/auth/google/login")
    async def google_login(request: Request):
        _check_ip_and_identity_rates(request, None, None)
        return google_oauth.begin_login()

    @app.get("/auth/google/callback")
    async def google_callback(
        request: Request,
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ):
        _check_ip_and_identity_rates(request, None, None)
        if error or not code or not state:
            return _violation_response("GOOGLE_OAUTH_FAILED", str(uuid.uuid4()), 400)
        try:
            result = await asyncio.to_thread(google_oauth.complete_login, code, state)
        except AuthenticationError:
            return _violation_response("GOOGLE_OAUTH_STATE_INVALID", str(uuid.uuid4()), 401)
        except GoogleOAuthError:
            return _violation_response("GOOGLE_OAUTH_FAILED", str(uuid.uuid4()), 502)
        nonce = secrets.token_urlsafe(18)
        token_literal = json.dumps(result["access_token"]).replace("<", "\\u003c")
        document = (
            "<!doctype html><meta charset=utf-8><title>Sign-in complete</title>"
            "<p id=message>Returning to Mission Control…</p>"
            f'<script nonce="{nonce}">'
            "if (window.opener && !window.opener.closed) {"
            f'window.opener.postMessage({{type:"firewall-google-session",access_token:{token_literal}}},location.origin);'
            "window.close();"
            "} else { document.getElementById('message').textContent='Sign-in complete. Return to Mission Control.'; }"
            "</script>"
        )
        return HTMLResponse(
            content=document,
            headers={
                "Content-Security-Policy": (
                    "default-src 'none'; "
                    f"script-src 'nonce-{nonce}'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                ),
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/io/permissions")
    async def get_io_permissions(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        permissions = multimodal_io.get_permissions(session.session_id)
        return {"permissions": permissions.model_dump(mode="json")}

    @app.post("/io/permissions")
    async def update_io_permissions(request: Request, body: IOPermissionsRequest):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        permissions = multimodal_io.set_permissions(session.session_id, body.permissions)
        audit.record_event(
            "IO_PERMISSIONS_UPDATED",
            "low",
            {
                "tenant_id": session.tenant_id,
                "session_id": session.session_id,
                "enabled": [key for key, enabled in permissions.model_dump().items() if enabled],
            },
        )
        return {"permissions": permissions.model_dump(mode="json")}

    @app.post("/io/voice/command")
    async def voice_command(request: Request, body: VoiceCommandRequest):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        if body.mission is not None and not mission_enabled:
            return _violation_response("MISSION_DISABLED", request_id, 503)
        if body.mission is not None and not multimodal_io.get_permissions(session.session_id).browser_enabled:
            return _violation_response("BROWSER_PERMISSION_REQUIRED", request_id, 403)
        try:
            text = body.transcript
            if body.audio_base64 is not None:
                audio = multimodal_io.decode_audio_base64(body.audio_base64)
                text = await asyncio.to_thread(
                    multimodal_io.transcribe_audio,
                    audio,
                    session_id=session.session_id,
                )
            checked = multimodal_io.inspect_voice_text(
                text or "",
                session_id=session.session_id,
            )
        except (MultimodalIOError, SecurityViolationError):
            return _violation_response("VOICE_COMMAND_BLOCKED", request_id, 422)

        workflow_run = None
        mission_result = None
        reply = "Command passed security checks. Choose an approved workflow or submit a mission request."
        if body.mission is not None:
            mission_request = body.mission.model_copy(update={"mission_goal": checked["text"]})
            try:
                mission_result = await asyncio.to_thread(
                    mission_engine.run_mission,
                    MissionRequest.model_validate(mission_request.model_dump()),
                    tenant_id=session.tenant_id,
                )
                reply = mission_result.summary
            except (PromptInjectionError, DLPViolationError):
                response_registry.trigger_playbooks(
                    "PROMPT_INJECTION",
                    "high",
                    {"tenant_id": session.tenant_id, "session_id": session.session_id, "request_id": request_id},
                )
                return _violation_response("VOICE_COMMAND_BLOCKED", request_id, 422)
            except MissionError as exc:
                status = (
                    503 if exc.code == "MISSION_ADAPTER_UNAVAILABLE"
                    else 429 if exc.code == "MISSION_CAPACITY"
                    else 400
                )
                return _violation_response(exc.code, request_id, status)
        elif body.workflow_id:
            try:
                company_orchestrator.get_workflow(body.workflow_id)
            except KeyError:
                return _violation_response("WORKFLOW_NOT_FOUND", request_id, 404)
            workflow_run = company_orchestrator.run_workflow(
                body.workflow_id,
                checked["text"],
                session.tenant_id,
                session.session_id,
                mode="sandbox",
                auto_approve=False,
            )
            _store_enterprise_run(workflow_run)
            reply = workflow_run.final_summary
        spoken = dlp_filter.guard_output(reply, action_override="mask")
        payload = {
            "transcript": checked["text"],
            "spoken_reply": spoken,
            "risk_score": checked["risk_score"],
            "workflow_run": workflow_run.model_dump(mode="json") if workflow_run else None,
            "mission_result": mission_result.model_dump(mode="json") if mission_result else None,
        }
        return dlp_filter.sanitize_payload(payload, action_override="mask")

    @app.post("/mission/run")
    async def run_mission(request: Request, body: MissionRunRequest):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        if not mission_enabled:
            return _violation_response("MISSION_DISABLED", request_id, 503)
        if not multimodal_io.get_permissions(session.session_id).browser_enabled:
            return _violation_response("BROWSER_PERMISSION_REQUIRED", request_id, 403)
        try:
            result = await asyncio.to_thread(
                mission_engine.run_mission,
                MissionRequest.model_validate(body.model_dump()),
                tenant_id=session.tenant_id,
            )
        except (PromptInjectionError, DLPViolationError) as exc:
            event = "PROMPT_INJECTION" if isinstance(exc, PromptInjectionError) else "DLP_SECRET_LEAK"
            severity = "high" if event == "PROMPT_INJECTION" else "critical"
            response_registry.trigger_playbooks(
                event,
                severity,
                {"tenant_id": session.tenant_id, "session_id": session.session_id, "request_id": request_id},
            )
            return _violation_response("MISSION_BLOCKED", request_id, 422)
        except MissionError as exc:
            status = (
                503 if exc.code == "MISSION_ADAPTER_UNAVAILABLE"
                else 429 if exc.code == "MISSION_CAPACITY"
                else 400
            )
            return _violation_response(exc.code, request_id, status)
        audit.record_event(
            "MISSION_COMPLETED",
            "low",
            {
                "tenant_id": session.tenant_id,
                "session_id": session.session_id,
                "mission_id": result.mission_id,
                "status": result.status,
            },
        )
        # MissionEngine validates and DLP-scans every textual field and both
        # report files; preserve the opaque report filenames for download URLs.
        return result.model_dump(mode="json")

    @app.get("/mission/reports/{filename}")
    async def download_mission_report(request: Request, filename: str):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        try:
            content, media_type = mission_engine.read_report(session.tenant_id, filename)
        except MissionError:
            return _violation_response("MISSION_REPORT_NOT_FOUND", getattr(request.state, "request_id", str(uuid.uuid4())), 404)
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/mission/reports")
    async def list_mission_reports(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        return {"reports": mission_engine.list_reports(session.tenant_id)}

    @app.get("/stack/status")
    async def stack_status(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        return dlp_filter.sanitize_payload(stack_bridge.get_status(), action_override="mask")

    @app.get("/admin/stack/summary")
    async def admin_stack_summary(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        _check_ip_and_identity_rates(request, session, session.tenant_id)
        return dlp_filter.sanitize_payload(stack_bridge.get_status(), action_override="mask")

    @app.get("/admin/llm-status")
    async def admin_llm_status(request: Request):
        _require_replay(request)
        session = _require_verified_session(request)
        _require_admin(session)
        return dlp_filter.sanitize_payload(llm_gateway.get_status())

    return app


class RateLimitExceeded(SecurityViolationError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="RATE_LIMIT_EXCEEDED")


app = create_app()
