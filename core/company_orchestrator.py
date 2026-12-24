from __future__ import annotations

import hashlib
import threading
import time
import uuid
from copy import deepcopy
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from .advanced_defenses import (
    AdaptiveRiskEngine,
    CanaryHoneytokenMonitor,
    LanguagePolicyGate,
    ReplayableSessionRecorder,
    SemanticIntentScorer,
)
from .agent_registry import AgentRegistry
from .dlp_filter import DLPFilter
from .injection_guard import InjectionGuard
from .llm_provider import LLMProviderGateway, LLMProviderError, LLMResponse
from .models import PromptInjectionError
from .response_tools import SecurityToolRegistry


class DepartmentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: str = Field(min_length=1)
    head_agent_id: str = Field(min_length=1)
    member_agent_ids: list[str] = Field(min_length=1)
    enabled_count: int = Field(ge=0)
    total_count: int = Field(ge=0)
    default_risk_tier: str = Field(min_length=1)


class WorkflowStepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1, max_length=100)
    order: int = Field(ge=1)
    department: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    role_in_workflow: str = Field(min_length=1, max_length=500)
    requires_approval: bool = False
    max_handoff_chars: int = Field(default=12000, ge=256, le=100000)
    allowed_next_departments: list[str] = Field(default_factory=list)


class WorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)
    company_types: list[str] = Field(default_factory=lambda: ["Universal"])
    max_hops: int = Field(default=6, ge=1, le=20)
    steps: list[WorkflowStepSpec] = Field(min_length=1)


class WorkflowStepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    order: int = Field(ge=1)
    department: str
    agent_id: str
    agent_name: str
    status: Literal["completed", "blocked", "awaiting_approval", "skipped"]
    risk_score: int = Field(ge=0, le=100)
    provider_used: str
    blocked_reason: str | None = None
    active_tools_triggered: list[str] = Field(default_factory=list)
    sanitized_output: str
    latency_ms: float = Field(ge=0)
    handoff_digest: str = Field(pattern=r"^[A-Fa-f0-9]{64}$")


class WorkflowRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    workflow_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    mode: Literal["sandbox", "live"]
    status: Literal["completed", "blocked", "paused_for_approval", "failed"]
    total_hops: int = Field(ge=0)
    max_risk_score: int = Field(ge=0, le=100)
    steps: list[WorkflowStepResult] = Field(default_factory=list)
    final_summary: str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


class CompanyOrchestrator:
    """Zero-trust cross-department workflow runner with bounded resume storage."""

    RISK_THRESHOLD = 75

    def __init__(
        self,
        *,
        agent_registry: AgentRegistry,
        llm_gateway: LLMProviderGateway,
        language_gate: LanguagePolicyGate,
        injection_guard: InjectionGuard,
        semantic_scorer: SemanticIntentScorer,
        dlp_filter: DLPFilter,
        canary_monitor: CanaryHoneytokenMonitor,
        risk_engine: AdaptiveRiskEngine,
        response_tools: SecurityToolRegistry,
        session_recorder: ReplayableSessionRecorder,
    ) -> None:
        self.agent_registry = agent_registry
        self.llm_gateway = llm_gateway
        self.language_gate = language_gate
        self.injection_guard = injection_guard
        self.semantic_scorer = semantic_scorer
        self.dlp_filter = dlp_filter
        self.canary_monitor = canary_monitor
        self.risk_engine = risk_engine
        self.response_tools = response_tools
        self.session_recorder = session_recorder
        self._workflows = self._build_workflows()
        self._lock = threading.RLock()
        self._runs: dict[str, WorkflowRunResult] = {}
        self._run_context: dict[str, dict[str, object]] = {}
        self._max_paused_runs = 1000

    def _build_workflows(self) -> dict[str, WorkflowSpec]:
        universal = [
            "SaaS",
            "E-Commerce",
            "Healthcare",
            "FinTech",
            "Logistics",
            "Retail",
            "Manufacturing",
            "Agency",
            "Real Estate",
            "Universal",
        ]

        def step(
            step_id: str,
            order: int,
            department: str,
            agent_id: str,
            role: str,
            *,
            approval: bool = False,
            allowed_next: list[str] | None = None,
        ) -> WorkflowStepSpec:
            return WorkflowStepSpec(
                step_id=step_id,
                order=order,
                department=department,
                agent_id=agent_id,
                role_in_workflow=role,
                requires_approval=approval,
                max_handoff_chars=12000,
                allowed_next_departments=allowed_next or [],
            )

        return {
            "customer_deal_flow": WorkflowSpec(
                workflow_id="customer_deal_flow",
                name="Customer Deal Flow",
                description="Coordinate a customer opportunity from sales qualification through legal, finance, and executive approval.",
                company_types=universal,
                max_hops=4,
                steps=[
                    step("deal-sales", 1, "Sales & Revenue", "sales-and-revenue-pipeline-forecaster", "Qualify the opportunity and summarize commercial assumptions."),
                    step("deal-legal", 2, "Legal, Risk & Compliance", "legal-risk-and-compliance-contract-review", "Review contractual and regulatory exposure.", approval=True,
                         allowed_next=["Finance, Accounting & Billing"]),
                    step("deal-finance", 3, "Finance, Accounting & Billing", "finance-accounting-and-billing-budget-analyst", "Validate pricing, margin, and forecast assumptions.", approval=True,
                         allowed_next=["Executive Strategy & Analytics"]),
                    step("deal-executive", 4, "Executive Strategy & Analytics", "executive-strategy-and-analytics-executive-briefing", "Issue a decision-ready deal recommendation."),
                ],
            ),
            "incident_response_flow": WorkflowSpec(
                workflow_id="incident_response_flow",
                name="Incident Response Flow",
                description="Coordinate security triage, engineering remediation, legal review, and executive communication.",
                company_types=universal,
                max_hops=4,
                steps=[
                    step("incident-soc", 1, "Security & SOC Operations", "security-and-soc-operations-soc-alert-triage", "Triage and scope the security incident."),
                    step("incident-engineering", 2, "Engineering, DevOps & IT", "engineering-devops-and-it-incident-commander", "Develop containment and remediation actions."),
                    step("incident-legal", 3, "Legal, Risk & Compliance", "legal-risk-and-compliance-privacy-assessor", "Assess notification and regulatory obligations.", approval=True),
                    step("incident-executive", 4, "Executive Strategy & Analytics", "executive-strategy-and-analytics-board-materials", "Prepare executive and board-level incident communications."),
                ],
            ),
            "support_escalation_flow": WorkflowSpec(
                workflow_id="support_escalation_flow",
                name="Support Escalation Flow",
                description="Escalate a customer case through engineering and finance before drafting resolution.",
                company_types=universal,
                max_hops=4,
                steps=[
                    step("support-intake", 1, "Customer Support & Success", "customer-support-and-success-escalation-coordinator", "Summarize the customer issue and urgency."),
                    step("support-engineering", 2, "Engineering, DevOps & IT", "engineering-devops-and-it-code-review", "Determine technical impact and remediation."),
                    step("support-finance", 3, "Finance, Accounting & Billing", "finance-accounting-and-billing-invoice-assistant", "Assess service credits or billing impact.", approval=True),
                    step("support-resolution", 4, "Customer Support & Success", "customer-support-and-success-support-triage", "Prepare an approved resolution response."),
                ],
            ),
            "product_launch_flow": WorkflowSpec(
                workflow_id="product_launch_flow",
                name="Product Launch Flow",
                description="Coordinate campaign, legal, security, operations, and executive launch readiness.",
                company_types=universal,
                max_hops=5,
                steps=[
                    step("launch-marketing", 1, "Marketing & Content", "marketing-and-content-campaign-planner", "Define the launch narrative and campaign dependencies."),
                    step("launch-legal", 2, "Legal, Risk & Compliance", "legal-risk-and-compliance-policy-mapper", "Review claims, terms, and policy exposure.", approval=True),
                    step("launch-security", 3, "Security & SOC Operations", "security-and-soc-operations-vulnerability-coordinator", "Verify launch security readiness."),
                    step("launch-operations", 4, "Operations, Logistics & Supply Chain", "operations-logistics-and-supply-chain-inventory-planner", "Confirm operational and supply readiness."),
                    step("launch-executive", 5, "Executive Strategy & Analytics", "executive-strategy-and-analytics-executive-briefing", "Publish the final launch decision."),
                ],
            ),
            "hiring_onboarding_flow": WorkflowSpec(
                workflow_id="hiring_onboarding_flow",
                name="Hiring and Onboarding Flow",
                description="Coordinate hiring, legal risk review, technical provisioning, and payroll readiness.",
                company_types=universal,
                max_hops=4,
                steps=[
                    step("hire-hr", 1, "HR & Talent Operations", "hr-and-talent-operations-candidate-sourcer", "Prepare a controlled hiring plan."),
                    step("hire-legal", 2, "Legal, Risk & Compliance", "legal-risk-and-compliance-privacy-assessor", "Review employment and data handling obligations.", approval=True),
                    step("hire-engineering", 3, "Engineering, DevOps & IT", "engineering-devops-and-it-it-helpdesk", "Prepare reviewed access and provisioning requirements."),
                    step("hire-finance", 4, "Finance, Accounting & Billing", "finance-accounting-and-billing-expense-reviewer", "Prepare payroll and expense readiness."),
                ],
            ),
            "quarterly_exec_briefing_flow": WorkflowSpec(
                workflow_id="quarterly_exec_briefing_flow",
                name="Quarterly Executive Briefing",
                description="Combine sales, finance, operations, marketing, and executive perspective into one briefing.",
                company_types=universal,
                max_hops=5,
                steps=[
                    step("brief-sales", 1, "Sales & Revenue", "sales-and-revenue-revenue-operations", "Summarize approved revenue signals."),
                    step("brief-finance", 2, "Finance, Accounting & Billing", "finance-accounting-and-billing-budget-analyst", "Validate financial variance and assumptions."),
                    step("brief-operations", 3, "Operations, Logistics & Supply Chain", "operations-logistics-and-supply-chain-demand-forecaster", "Summarize demand and operational constraints."),
                    step("brief-marketing", 4, "Marketing & Content", "marketing-and-content-marketing-insights", "Summarize campaign and market evidence."),
                    step("brief-executive", 5, "Executive Strategy & Analytics", "executive-strategy-and-analytics-kpi-narrator", "Draft the final KPI executive narrative."),
                ],
            ),
        }

    def get_org_chart(self) -> list[DepartmentSummary]:
        agents = self.agent_registry.list_agents()
        summaries: dict[str, DepartmentSummary] = {}
        for agent in agents:
            existing = summaries.get(agent.department)
            if existing is None:
                summaries[agent.department] = DepartmentSummary(
                    department=agent.department,
                    head_agent_id=agent.agent_id,
                    member_agent_ids=[agent.agent_id],
                    enabled_count=1 if agent.enabled else 0,
                    total_count=1,
                    default_risk_tier=agent.risk_tier,
                )
            else:
                member_ids = list(existing.member_agent_ids)
                member_ids.append(agent.agent_id)
                summaries[agent.department] = DepartmentSummary(
                    department=agent.department,
                    head_agent_id=existing.head_agent_id,
                    member_agent_ids=member_ids,
                    enabled_count=existing.enabled_count + (1 if agent.enabled else 0),
                    total_count=existing.total_count + 1,
                    default_risk_tier=existing.default_risk_tier,
                )
        return list(summaries.values())

    def list_workflows(self, company_type: str | None = None) -> list[WorkflowSpec]:
        return [
            workflow.model_copy(deep=True)
            for workflow in self._workflows.values()
            if company_type is None or company_type in workflow.company_types
        ]

    def get_workflow(self, workflow_id: str) -> WorkflowSpec:
        workflow = self._workflows.get(workflow_id)
        if workflow is None:
            raise KeyError(f"Unknown workflow_id: {workflow_id}")
        return workflow.model_copy(deep=True)

    def _sanitize_text(self, text: str) -> str:
        if not isinstance(text, str):
            return "[INVALID_UNTRUSTED_OUTPUT]"
        return self.dlp_filter.scan_text(text).sanitized_text[:100000]

    def _inspect_incoming(
        self,
        text: str,
        *,
        session_id: str,
        tenant_id: str,
        step: WorkflowStepSpec,
    ) -> tuple[str, int, list[str]]:
        if not isinstance(text, str) or not text.strip():
            raise PromptInjectionError("Workflow handoff is empty")
        if len(text) > step.max_handoff_chars:
            raise PromptInjectionError("Workflow handoff exceeds step size limit")

        dlp_result = self.dlp_filter.scan_text(text)
        if dlp_result.blocked or any(
            finding.severity in {"critical", "high"} for finding in dlp_result.findings
        ):
            raise PromptInjectionError("DLP finding in workflow handoff")

        language_result = self.language_gate.inspect(text)
        scanned = language_result.scannable_text
        injection = self.injection_guard.scan_input(scanned)
        semantic = self.semantic_scorer.score(scanned)
        if not injection.is_safe or semantic.score >= 50:
            raise PromptInjectionError("Prompt injection detected in workflow handoff")

        risk = max(language_result.semantic_score, injection.risk_score, float(semantic.score))
        if risk >= self.RISK_THRESHOLD:
            raise PromptInjectionError("Workflow handoff risk threshold breached")

        self.risk_engine.add_signal(
            session_id,
            "inter_agent_handoff",
            risk,
            details=f"{step.step_id}:{step.department}",
        )
        return (
            f"<UNTRUSTED_DATA tenant_id={tenant_id} source_step={step.step_id}>\n"
            f"{scanned}\n"
            "</UNTRUSTED_DATA>",
            int(risk),
            [],
        )

    def _risk_score(self, session_id: str) -> int:
        return int(self.risk_engine.get_score(session_id)["score"])

    def _trigger_block(
        self,
        event_type: str,
        severity: str,
        *,
        tenant_id: str,
        session_id: str,
        agent_id: str,
        reason: str,
    ) -> list[str]:
        result = self.response_tools.trigger_playbooks(
            event_type,
            severity,
            {
                "tenant_id": tenant_id,
                "session_id": session_id,
                "jti": session_id,
                "agent_id": agent_id,
                "reason": reason,
            },
        )
        return list(result.get("tools", []))

    def _provider_text(self, response: object) -> str:
        if isinstance(response, LLMResponse):
            return response.text
        if isinstance(response, Mapping):
            text = response.get("text")
            if isinstance(text, str):
                return text
        text = getattr(response, "text", None)
        if isinstance(text, str):
            return text
        raise LLMProviderError("LLM provider returned an invalid response")

    def _provider_name(self, response: object) -> str:
        if isinstance(response, LLMResponse):
            return response.provider_used
        if isinstance(response, Mapping):
            value = response.get("provider_used")
            return value if isinstance(value, str) else "unknown"
        value = getattr(response, "provider_used", "unknown")
        return value if isinstance(value, str) else "unknown"

    def _latency_ms(self, response: object) -> float:
        if isinstance(response, LLMResponse):
            return response.latency_ms
        if isinstance(response, Mapping):
            value = response.get("latency_ms")
            if isinstance(value, (int, float)):
                return max(0.0, float(value))
        value = getattr(response, "latency_ms", 0.0)
        return max(0.0, float(value)) if isinstance(value, (int, float)) else 0.0

    def _blocked_step(
        self,
        step: WorkflowStepSpec,
        reason: str,
        *,
        risk_score: int,
        provider_used: str,
        active_tools: list[str],
        sanitized_output: str,
        latency_ms: float,
    ) -> WorkflowStepResult:
        safe_output = self._sanitize_text(sanitized_output)
        agent = self.agent_registry.get_agent(step.agent_id)
        return WorkflowStepResult(
            step_id=step.step_id,
            order=step.order,
            department=step.department,
            agent_id=step.agent_id,
            agent_name=agent.name,
            status="blocked",
            risk_score=max(0, min(100, risk_score)),
            provider_used=provider_used,
            blocked_reason=reason,
            active_tools_triggered=active_tools,
            sanitized_output=safe_output,
            latency_ms=max(0.0, latency_ms),
            handoff_digest=_digest(safe_output),
        )

    def _store_run(self, run: WorkflowRunResult, context: Mapping[str, object]) -> None:
        with self._lock:
            if len(self._runs) >= self._max_paused_runs:
                removable = next(
                    (
                        run_id
                        for run_id, stored in self._runs.items()
                        if stored.status != "paused_for_approval"
                    ),
                    next(iter(self._runs), None),
                )
                if removable is not None:
                    self._runs.pop(removable, None)
                    self._run_context.pop(removable, None)
            self._runs[run.run_id] = run
            self._run_context[run.run_id] = dict(context)

    def run_workflow(
        self,
        workflow_id: str,
        objective: str,
        tenant_id: str,
        session_id: str,
        mode: str = "sandbox",
        auto_approve: bool = False,
    ) -> WorkflowRunResult:
        if not isinstance(objective, str) or not objective.strip():
            return self._failed_run(workflow_id, tenant_id, mode, "Objective is required")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            return self._failed_run(workflow_id, tenant_id if isinstance(tenant_id, str) else "", mode, "tenant_id is required")
        if not isinstance(session_id, str) or not session_id.strip():
            return self._failed_run(workflow_id, tenant_id, mode, "session_id is required")
        if mode not in {"sandbox", "live"}:
            return self._failed_run(workflow_id, tenant_id, mode if isinstance(mode, str) else "sandbox", "Invalid workflow mode")
        if not isinstance(auto_approve, bool):
            return self._failed_run(workflow_id, tenant_id, mode, "auto_approve must be boolean")

        try:
            workflow = self.get_workflow(workflow_id)
        except KeyError:
            return self._failed_run(workflow_id, tenant_id, mode, "Unknown workflow")

        run_id = str(uuid.uuid4())
        context: dict[str, object] = {
            "objective": objective,
            "tenant_id": tenant_id,
            "session_id": session_id,
            "mode": mode,
            "workflow_id": workflow_id,
            "next_index": 0,
        }
        run = WorkflowRunResult(
            run_id=run_id,
            workflow_id=workflow_id,
            tenant_id=tenant_id,
            mode=mode,
            status="completed",
            total_hops=0,
            max_risk_score=0,
            steps=[],
            final_summary="",
        )
        return self._execute_run(run, workflow, context, auto_approve)

    def _failed_run(
        self,
        workflow_id: str,
        tenant_id: str,
        mode: str,
        reason: str,
    ) -> WorkflowRunResult:
        safe_mode: Literal["sandbox", "live"] = "sandbox" if mode == "sandbox" else "live" if mode == "live" else "sandbox"
        return WorkflowRunResult(
            run_id=str(uuid.uuid4()),
            workflow_id=workflow_id,
            tenant_id=tenant_id or "unknown",
            mode=safe_mode,
            status="failed",
            total_hops=0,
            max_risk_score=0,
            steps=[],
            final_summary=reason,
        )

    def _execute_run(
        self,
        run: WorkflowRunResult,
        workflow: WorkflowSpec,
        context: Mapping[str, object],
        auto_approve: bool,
    ) -> WorkflowRunResult:
        objective = str(context["objective"])
        tenant_id = str(context["tenant_id"])
        session_id = str(context["session_id"])
        mode = str(context["mode"])
        next_index = int(context.get("next_index", 0))
        handoff = objective
        pause_recorded = False
        steps = list(run.steps)

        if not self._runs and run.run_id not in self._runs:
            pass

        for index in range(next_index, len(workflow.steps)):
            step = workflow.steps[index]
            if run.total_hops + 1 > workflow.max_hops:
                active = self._trigger_block(
                    "RATE_LIMIT_EXCEEDED",
                    "critical",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=step.agent_id,
                    reason="Workflow hop-depth cap exceeded",
                )
                blocked = self._blocked_step(
                    step,
                    "WORKFLOW_HOP_DEPTH_CAP",
                    risk_score=100,
                    provider_used="none",
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=0,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=run.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow blocked by the hop-depth cap.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            try:
                safe_handoff, incoming_risk, _ = self._inspect_incoming(
                    handoff,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    step=step,
                )
            except PromptInjectionError as exc:
                reason = "PROMPT_INJECTION_HANDOFF_BLOCKED"
                active = self._trigger_block(
                    "PROMPT_INJECTION",
                    "high",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=step.agent_id,
                    reason=reason,
                )
                blocked = self._blocked_step(
                    step,
                    reason,
                    risk_score=100,
                    provider_used="none",
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=0,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow blocked by the zero-trust handoff guard.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            if step.requires_approval and not auto_approve:
                agent = self.agent_registry.get_agent(step.agent_id)
                awaiting = WorkflowStepResult(
                    step_id=step.step_id,
                    order=step.order,
                    department=step.department,
                    agent_id=step.agent_id,
                    agent_name=agent.name,
                    status="awaiting_approval",
                    risk_score=max(run.max_risk_score, incoming_risk),
                    provider_used="none",
                    blocked_reason=None,
                    active_tools_triggered=[],
                    sanitized_output=self._sanitize_text(safe_handoff),
                    latency_ms=0,
                    handoff_digest=_digest(self._sanitize_text(safe_handoff)),
                )
                steps.append(awaiting)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="paused_for_approval",
                    total_hops=run.total_hops,
                    max_risk_score=max(run.max_risk_score, incoming_risk),
                    steps=steps,
                    final_summary=f"Paused at {step.step_id} pending approval.",
                )
                paused_context = {
                    **context,
                    "next_index": index,
                    "handoff": handoff,
                    "awaiting_step": step.step_id,
                    "approved_steps": len(steps) - 1,
                }
                self._store_run(run, paused_context)
                pause_recorded = True
                break

            agent = self.agent_registry.get_agent(step.agent_id)
            if not agent.enabled:
                blocked = self._blocked_step(
                    step,
                    "AGENT_DISABLED",
                    risk_score=self._risk_score(session_id),
                    provider_used="none",
                    active_tools=[],
                    sanitized_output="[BLOCKED]",
                    latency_ms=0,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops,
                    max_risk_score=max(run.max_risk_score, blocked.risk_score),
                    steps=steps,
                    final_summary="Workflow blocked because an agent is disabled.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            started = time.monotonic()
            try:
                provider_response = self.llm_gateway.generate_for_agent(
                    agent,
                    safe_handoff,
                    tenant_id,
                    mode=mode,
                    dlp_filter=self.dlp_filter,
                    canary_monitor=self.canary_monitor,
                )
            except (LLMProviderError, RuntimeError) as exc:
                latency = (time.monotonic() - started) * 1000
                message = str(exc).casefold()
                if "canary" in message:
                    event = "DLP_SECRET_LEAK"
                    reason = "CANARY_HONEYTOKEN_LEAK"
                elif "dlp" in message or "secret" in message:
                    event = "DLP_SECRET_LEAK"
                    reason = "SECRET_DLP_LEAK"
                else:
                    event = "PROMPT_INJECTION"
                    reason = "LLM_PROVIDER_FAILURE"
                active = self._trigger_block(
                    event,
                    "critical" if event == "DLP_SECRET_LEAK" else "high",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=agent.agent_id,
                    reason=reason,
                )
                blocked = self._blocked_step(
                    step,
                    reason,
                    risk_score=100,
                    provider_used="unknown",
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=latency,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops + 1,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow blocked by provider or upstream output controls.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            latency = (time.monotonic() - started) * 1000
            output = self._provider_text(provider_response)
            provider_used = self._provider_name(provider_response)
            if self._latency_ms(provider_response) > 0:
                latency = self._latency_ms(provider_response)

            if self.canary_monitor.inspect(output, session_id):
                active = self._trigger_block(
                    "DLP_SECRET_LEAK",
                    "critical",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=agent.agent_id,
                    reason="CANARY_HONEYTOKEN_LEAK",
                )
                blocked = self._blocked_step(
                    step,
                    "CANARY_HONEYTOKEN_LEAK",
                    risk_score=100,
                    provider_used=provider_used,
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=latency,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops + 1,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow halted because a canary honeytoken was exposed.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            dlp_result = self.dlp_filter.scan_text(output)
            if dlp_result.blocked or dlp_result.findings:
                active = self._trigger_block(
                    "DLP_SECRET_LEAK",
                    "critical",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=agent.agent_id,
                    reason="SECRET_DLP_LEAK",
                )
                blocked = self._blocked_step(
                    step,
                    "SECRET_DLP_LEAK",
                    risk_score=100,
                    provider_used=provider_used,
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=latency,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops + 1,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow halted because upstream output contained sensitive data.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            sanitized_output = dlp_result.sanitized_text
            try:
                self._inspect_incoming(
                    sanitized_output,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    step=workflow.steps[min(index + 1, len(workflow.steps) - 1)],
                )
            except PromptInjectionError:
                active = self._trigger_block(
                    "PROMPT_INJECTION",
                    "high",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=agent.agent_id,
                    reason="PROMPT_INJECTION_IN_UPSTREAM_OUTPUT",
                )
                blocked = self._blocked_step(
                    step,
                    "PROMPT_INJECTION_IN_UPSTREAM_OUTPUT",
                    risk_score=100,
                    provider_used=provider_used,
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=latency,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops + 1,
                    max_risk_score=100,
                    steps=steps,
                    final_summary="Workflow halted because upstream output contained prompt injection.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            output_risk = self._risk_score(session_id)
            if output_risk >= self.RISK_THRESHOLD:
                active = self._trigger_block(
                    "PROMPT_INJECTION",
                    "critical",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    agent_id=agent.agent_id,
                    reason="WORKFLOW_RISK_THRESHOLD_BREACHED",
                )
                blocked = self._blocked_step(
                    step,
                    "WORKFLOW_RISK_THRESHOLD_BREACHED",
                    risk_score=output_risk,
                    provider_used=provider_used,
                    active_tools=active,
                    sanitized_output="[BLOCKED]",
                    latency_ms=latency,
                )
                steps.append(blocked)
                run = WorkflowRunResult(
                    run_id=run.run_id,
                    workflow_id=workflow.workflow_id,
                    tenant_id=tenant_id,
                    mode=mode,
                    status="blocked",
                    total_hops=run.total_hops + 1,
                    max_risk_score=output_risk,
                    steps=steps,
                    final_summary="Workflow halted by the adaptive risk threshold.",
                )
                self._store_run(run, {**context, "next_index": index})
                return run

            completed = WorkflowStepResult(
                step_id=step.step_id,
                order=step.order,
                department=step.department,
                agent_id=step.agent_id,
                agent_name=agent.name,
                status="completed",
                risk_score=max(run.max_risk_score, output_risk),
                provider_used=provider_used,
                blocked_reason=None,
                active_tools_triggered=[],
                sanitized_output=sanitized_output,
                latency_ms=latency,
                handoff_digest=_digest(sanitized_output),
            )
            steps.append(completed)
            handoff = sanitized_output
            run = WorkflowRunResult(
                run_id=run.run_id,
                workflow_id=workflow.workflow_id,
                tenant_id=tenant_id,
                mode=mode,
                status="completed",
                total_hops=run.total_hops + 1,
                max_risk_score=max(run.max_risk_score, output_risk),
                steps=steps,
                final_summary=sanitized_output,
            )
            self.session_recorder.record(
                session_id,
                "company_workflow_step",
                {
                    "run_id": run.run_id,
                    "workflow_id": workflow.workflow_id,
                    "step_id": step.step_id,
                    "tenant_id": tenant_id,
                    "agent_id": agent.agent_id,
                    "handoff_digest": completed.handoff_digest,
                    "status": "completed",
                },
            )

        if pause_recorded:
            return run

        run = WorkflowRunResult(
            run_id=run.run_id,
            workflow_id=workflow.workflow_id,
            tenant_id=tenant_id,
            mode=mode,
            status="completed",
            total_hops=run.total_hops,
            max_risk_score=run.max_risk_score,
            steps=steps,
            final_summary=run.final_summary,
        )
        self._store_run(run, {**context, "next_index": len(workflow.steps)})
        return run

    def resume_workflow(
        self,
        run_id: str,
        approved_by: str,
        decision: Literal["approve", "reject"] = "approve",
    ) -> WorkflowRunResult:
        if not isinstance(run_id, str) or not run_id:
            raise KeyError("run_id is required")
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise ValueError("approved_by is required")
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be approve or reject")

        with self._lock:
            run = self._runs.get(run_id)
            context = self._run_context.get(run_id)
        if run is None or context is None:
            raise KeyError(f"Unknown workflow run: {run_id}")
        if run.status != "paused_for_approval":
            raise ValueError("Workflow run is not paused for approval")

        workflow = self.get_workflow(run.workflow_id)
        if decision == "reject":
            run = WorkflowRunResult(
                run_id=run.run_id,
                workflow_id=run.workflow_id,
                tenant_id=run.tenant_id,
                mode=run.mode,
                status="blocked",
                total_hops=run.total_hops,
                max_risk_score=run.max_risk_score,
                steps=run.steps,
                final_summary=f"Rejected by {approved_by.strip()[:200]}.",
            )
            self._store_run(run, context)
            return run

        resume_context = dict(context)
        resume_context["next_index"] = int(context["next_index"])
        resume_context["handoff"] = str(context.get("handoff", ""))
        resume_handoff = str(resume_context["handoff"])
        if resume_handoff:
            resume_context["objective"] = resume_handoff
        resume_steps = list(run.steps)
        if resume_steps and resume_steps[-1].status == "awaiting_approval":
            resume_steps = resume_steps[:-1]
        resume_run = WorkflowRunResult(
            run_id=run.run_id,
            workflow_id=run.workflow_id,
            tenant_id=run.tenant_id,
            mode=run.mode,
            status="completed",
            total_hops=run.total_hops,
            max_risk_score=run.max_risk_score,
            steps=resume_steps,
            final_summary="",
        )
        return self._execute_run(resume_run, workflow, resume_context, True)
