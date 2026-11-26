"""Google Gemini API service using the official google-genai SDK."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from agent import prompts
from config import AppConfig
from models.schemas import (
    ErrorCategory,
    EvaluationResult,
    GoalAnalysis,
    KeyFinding,
    PlanTask,
    RecoveryAttempt,
    RecoveryProposal,
    ResearchPlan,
    ResearchReport,
    SourceReference,
    StructuredError,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
    ToolSelectionDecision,
)
from utils.retry import ServiceError, is_fatal_or_rate_limit_error, retry_with_backoff

TModel = TypeVar("TModel", bound=BaseModel)


class _GeminiToolInput(BaseModel):
    """Explicitly typed tool argument container compatible with Gemini JSON Schema."""

    query: Optional[str] = Field(default=None, description="Search query for web_search.")
    max_results: Optional[int] = Field(default=None, description="Max search results (1-10).")
    url: Optional[str] = Field(default=None, description="Target HTTP/HTTPS URL for webpage_reader.")
    expression: Optional[str] = Field(default=None, description="Math expression for calculator.")

    def to_dict_for_tool(self, tool_name: ToolName) -> dict[str, Any]:
        """Convert explicit fields into the concrete tool argument dict."""
        if tool_name == ToolName.WEB_SEARCH:
            data: dict[str, Any] = {"query": self.query or ""}
            if self.max_results is not None:
                data["max_results"] = max(1, min(10, int(self.max_results)))
            return data
        if tool_name == ToolName.WEBPAGE_READER:
            return {"url": self.url or ""}
        if tool_name == ToolName.CALCULATOR:
            return {"expression": self.expression or ""}
        if tool_name == ToolName.REPORT_GENERATION:
            return {}
        return {}


class _GeminiPlanTask(BaseModel):
    """Gemini-friendly task schema avoiding open dict[str, Any] JSON schema issues."""

    task_id: str
    description: str
    required_tool: ToolName
    tool_reason: str
    tool_input: _GeminiToolInput
    expected_result: str

    def to_plan_task(self) -> PlanTask:
        return PlanTask(
            task_id=self.task_id,
            description=self.description,
            required_tool=self.required_tool,
            tool_reason=self.tool_reason,
            tool_input=self.tool_input.to_dict_for_tool(self.required_tool),
            expected_result=self.expected_result,
            status=TaskStatus.PENDING,
        )


class _GeminiPlanResponse(BaseModel):
    tasks: list[_GeminiPlanTask] = Field(default_factory=list)


class _GeminiToolSelectionResponse(BaseModel):
    selected_tool: ToolName
    reason: str
    tool_input: _GeminiToolInput


class _GeminiEvaluationResponse(BaseModel):
    is_sufficient: bool
    relevance_score: float = Field(ge=0.0, le=1.0)
    source_count: int = Field(ge=0)
    findings_supported: bool
    missing_information: list[str] = Field(default_factory=list)
    unreliable_findings: list[str] = Field(default_factory=list)
    reasoning: str
    follow_up_tasks: list[_GeminiPlanTask] = Field(default_factory=list)


class _GeminiRecoveryResponse(BaseModel):
    should_retry_same_tool: bool = False
    alternative_tool: Optional[ToolName] = None
    alternative_input: Optional[_GeminiToolInput] = None
    strategy_description: str
    can_recover: bool = True


class _GeminiReportBody(BaseModel):
    title: str
    objective: str
    methodology: str
    key_findings: list[KeyFinding] = Field(default_factory=list)
    detailed_analysis: str
    limitations: list[str] = Field(default_factory=list)
    conclusion: str


class GeminiService:
    """Wrapper around Google's google-genai SDK with structured outputs and retry logic."""

    def __init__(
        self,
        config: AppConfig,
        logger: Optional[logging.Logger] = None,
        client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("nexusai.gemini")
        self._client = client
        self._sleep_fn = sleep_fn
        self._halted_error: Optional[StructuredError] = None

    def reset_halt_state(self) -> None:
        """Clear any prior fatal/rate-limit halt state before a fresh user-triggered retry."""
        self._halted_error = None

    def _get_client(self) -> Any:
        """Lazily initialize the Gemini SDK client after validating credentials."""
        if self._client is not None:
            return self._client

        validation = self.config.validate_credentials()
        if not validation.gemini_configured:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.MISSING_API_KEY,
                    message="GEMINI_API_KEY is missing or uses a placeholder value. Please configure it in .env.",
                    retryable=False,
                    source="GeminiService",
                )
            )

        timeout_ms = self.config.request_timeout_seconds * 1000
        self._client = genai.Client(
            api_key=self.config.gemini_api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[TModel],
        *,
        temperature: float = 0.2,
    ) -> TModel:
        """Call Gemini and validate output strictly against ``response_model``."""
        if self._halted_error is not None:
            raise ServiceError(self._halted_error)
        client = self._get_client()

        def _invoke() -> TModel:
            gen_config = types.GenerateContentConfig(
                system_instruction=prompts.SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=response_model,
                temperature=temperature,
            )
            response = client.models.generate_content(
                model=self.config.gemini_model,
                contents=prompt,
                config=gen_config,
            )

            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, response_model):
                return parsed
            if isinstance(parsed, dict):
                return response_model.model_validate(parsed)

            text = getattr(response, "text", None)
            if not text or not str(text).strip():
                raise ServiceError(
                    StructuredError(
                        category=ErrorCategory.MALFORMED_RESPONSE,
                        message="Gemini returned an empty response.",
                        retryable=True,
                        source="GeminiService",
                    )
                )
            cleaned = _strip_json_fences(str(text).strip())
            return response_model.model_validate_json(cleaned)

        kwargs: dict[str, Any] = {
            "source": "GeminiService",
            "max_attempts": self.config.max_retries,
            "base_delay": self.config.base_retry_delay_seconds,
            "max_retry_wait": self.config.max_retry_wait_seconds,
            "logger": self.logger,
        }
        if self._sleep_fn is not None:
            kwargs["sleep_fn"] = self._sleep_fn

        try:
            return retry_with_backoff(_invoke, **kwargs)
        except ServiceError as exc:
            if is_fatal_or_rate_limit_error(exc):
                self._halted_error = exc.structured_error
            raise

    def analyze_goal(self, goal: str) -> GoalAnalysis:
        """Phase 1: Understand the user's goal, topic, and information needs."""
        prompt = prompts.GOAL_ANALYSIS_PROMPT.format(goal=goal)
        return self.generate_structured(prompt, GoalAnalysis, temperature=0.1)

    def create_plan(self, goal: str, analysis: GoalAnalysis) -> ResearchPlan:
        """Phase 2: Generate a dynamic multi-step execution plan."""
        prompt = prompts.PLANNING_PROMPT.format(
            goal=goal,
            goal_analysis_json=analysis.model_dump_json(indent=2),
        )
        raw_plan = self.generate_structured(prompt, _GeminiPlanResponse, temperature=0.2)
        tasks = [t.to_plan_task() for t in raw_plan.tasks]
        return ResearchPlan(goal=goal, tasks=tasks)

    def select_tool_for_task(
        self,
        goal: str,
        task: PlanTask,
        context_summary: str,
    ) -> ToolSelectionDecision:
        """Phase 3: Dynamically confirm/refine tool selection and input arguments."""
        prompt = prompts.TOOL_SELECTION_PROMPT.format(
            goal=goal,
            task_json=task.model_dump_json(indent=2),
            context_summary=context_summary or "No prior tool output yet.",
        )
        decision = self.generate_structured(prompt, _GeminiToolSelectionResponse, temperature=0.1)
        return ToolSelectionDecision(
            selected_tool=decision.selected_tool,
            reason=decision.reason,
            tool_input=decision.tool_input.to_dict_for_tool(decision.selected_tool),
        )

    def evaluate_research(
        self,
        goal: str,
        analysis: GoalAnalysis,
        executions: list[ToolExecutionRecord],
        sources: list[SourceReference],
        iteration: int,
        max_iterations: int,
    ) -> EvaluationResult:
        """Phase 5: Evaluate evidence quality, completeness, and need for follow-up."""
        compact_execs = [
            {
                "task_id": e.task_id,
                "tool_name": e.tool_name,
                "status": e.status,
                "output_preview": _truncate_json(e.output, 1500) if e.output else None,
                "error": e.error.message if e.error else None,
            }
            for e in executions
        ]
        compact_sources = [s.model_dump() for s in sources[:15]]
        prompt = prompts.EVALUATION_PROMPT.format(
            goal=goal,
            goal_analysis_json=analysis.model_dump_json(indent=2),
            executions_json=json.dumps(compact_execs, indent=2),
            source_count=len(sources),
            sources_json=json.dumps(compact_sources, indent=2),
            iteration=iteration,
            max_iterations=max_iterations,
        )
        raw_eval = self.generate_structured(prompt, _GeminiEvaluationResponse, temperature=0.1)
        follow_ups = (
            [t.to_plan_task() for t in raw_eval.follow_up_tasks]
            if not raw_eval.is_sufficient and iteration < max_iterations
            else []
        )
        return EvaluationResult(
            is_sufficient=raw_eval.is_sufficient,
            relevance_score=raw_eval.relevance_score,
            source_count=len(sources),
            findings_supported=raw_eval.findings_supported,
            missing_information=raw_eval.missing_information,
            unreliable_findings=raw_eval.unreliable_findings,
            reasoning=raw_eval.reasoning,
            follow_up_tasks=follow_ups,
        )

    def propose_recovery(
        self,
        goal: str,
        failed_task: PlanTask,
        error: StructuredError,
        executions: list[ToolExecutionRecord],
    ) -> RecoveryProposal:
        """Phase 6: Ask Gemini for a structured recovery alternative after a tool failure."""
        history_summary = json.dumps(
            [
                {
                    "task_id": e.task_id,
                    "tool": e.tool_name,
                    "status": e.status,
                    "error": e.error.message if e.error else None,
                }
                for e in executions[-6:]
            ],
            indent=2,
        )
        prompt = prompts.RECOVERY_PROMPT.format(
            goal=goal,
            task_json=failed_task.model_dump_json(indent=2),
            error_json=error.model_dump_json(indent=2),
            history_summary=history_summary,
        )
        raw = self.generate_structured(prompt, _GeminiRecoveryResponse, temperature=0.1)
        alt_input: dict[str, Any] = {}
        if raw.alternative_tool is not None and raw.alternative_input is not None:
            alt_input = raw.alternative_input.to_dict_for_tool(raw.alternative_tool)
        return RecoveryProposal(
            should_retry_same_tool=raw.should_retry_same_tool,
            alternative_tool=raw.alternative_tool,
            alternative_input=alt_input,
            strategy_description=raw.strategy_description,
            can_recover=raw.can_recover,
        )

    def generate_report(
        self,
        goal: str,
        analysis: GoalAnalysis,
        plan: ResearchPlan,
        executions: list[ToolExecutionRecord],
        recoveries: list[RecoveryAttempt],
        sources: list[SourceReference],
    ) -> ResearchReport:
        """Synthesize the final structured report grounded strictly in verified sources."""
        allowed_urls = {s.url for s in sources if s.url}
        compact_execs = [
            {
                "task_id": e.task_id,
                "tool_name": e.tool_name,
                "input_args": e.input_args,
                "status": e.status,
                "execution_time_seconds": round(e.execution_time_seconds, 3),
                "output_preview": _truncate_json(e.output, 2200) if e.output else None,
                "error": e.error.message if e.error else None,
            }
            for e in executions
        ]
        prompt = prompts.REPORT_SYNTHESIS_PROMPT.format(
            goal=goal,
            goal_analysis_json=analysis.model_dump_json(indent=2),
            plan_json=plan.model_dump_json(indent=2),
            executions_json=json.dumps(compact_execs, indent=2),
            recoveries_json=json.dumps([r.model_dump(mode="json") for r in recoveries], indent=2),
            sources_json=json.dumps([s.model_dump(mode="json") for s in sources], indent=2),
        )
        body = self.generate_structured(prompt, _GeminiReportBody, temperature=0.2)

        # Strip any URLs not actually present in gathered sources to prevent hallucinated citations.
        sanitized_findings: list[KeyFinding] = []
        for finding in body.key_findings:
            verified_urls = [u for u in finding.supporting_urls if u in allowed_urls]
            sanitized_findings.append(
                KeyFinding(
                    finding=finding.finding,
                    supporting_urls=verified_urls,
                    confidence=finding.confidence,
                )
            )

        plan_rows = [
            {
                "task_id": t.task_id,
                "description": t.description,
                "required_tool": t.required_tool.value,
                "status": t.status.value,
            }
            for t in plan.tasks
        ]
        tool_rows = [
            {
                "task_id": e.task_id,
                "tool_name": e.tool_name,
                "status": e.status,
                "execution_time_seconds": round(e.execution_time_seconds, 3),
                "notes": e.error.message if e.error else e.tool_reason,
            }
            for e in executions
        ]

        from agent.validation import append_failure_limitations, compute_recovery_status

        limitations = append_failure_limitations(body.limitations, plan.tasks, recoveries)
        recovery_status, recovery_status_message, _ = compute_recovery_status(plan.tasks, recoveries)

        return ResearchReport(
            title=body.title,
            objective=body.objective,
            execution_plan=plan_rows,
            methodology=body.methodology,
            key_findings=sanitized_findings,
            detailed_analysis=body.detailed_analysis,
            tool_usage_summary=tool_rows,
            source_references=sources,
            limitations=limitations,
            conclusion=body.conclusion,
            recovery_summary=recoveries,
            recovery_status=recovery_status,
            recovery_status_message=recovery_status_message,
            model_used=self.config.gemini_model,
        )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON payloads."""
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return raw_text


def _truncate_json(obj: Any, max_chars: int) -> str:
    """Serialize an object to JSON and safely truncate for prompt budget control."""
    raw = json.dumps(obj, ensure_ascii=False, default=str)
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars] + "... [truncated]"
