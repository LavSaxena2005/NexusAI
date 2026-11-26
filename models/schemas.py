
"""Structured Pydantic schemas used across NexusAI agent, tools, services, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ErrorCategory(str, Enum):
    """Normalized classification for service, network, validation, and tool errors."""

    MISSING_API_KEY = "missing_api_key"
    INVALID_API_KEY = "invalid_api_key"
    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    SERVER_ERROR = "server_error"
    NETWORK_ERROR = "network_error"
    TIMEOUT = "timeout"
    INVALID_URL = "invalid_url"
    BLOCKED_URL = "blocked_url"
    VALIDATION_ERROR = "validation_error"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    MALFORMED_RESPONSE = "malformed_response"
    UNKNOWN = "unknown"


class StructuredError(BaseModel):
    """Structured error object safe for UI rendering, logging, and recovery decisions."""

    category: ErrorCategory
    message: str
    retryable: bool = False
    retry_after_seconds: Optional[float] = None
    source: str = ""
    details: Optional[str] = None


class ToolName(str, Enum):
    """Supported tools and internal operations available to NexusAI."""

    WEB_SEARCH = "web_search"
    WEBPAGE_READER = "webpage_reader"
    CALCULATOR = "calculator"
    REPORT_GENERATION = "report_generation"


class TaskType(str, Enum):
    """High-level task types supported in an execution plan."""

    RESEARCH = "research"
    ANALYSIS = "analysis"
    REPORT_GENERATION = "report_generation"


class TaskStatus(str, Enum):
    """Lifecycle states for planned execution tasks."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    RECOVERED = "recovered"
    SKIPPED = "skipped"


class GoalAnalysis(BaseModel):
    """Phase 1 output capturing Gemini's structured understanding of the user's goal."""

    main_objective: str = Field(
        description="Primary objective of the research request."
    )
    research_topic: str = Field(
        description="Core subject or domain being investigated."
    )
    expected_output: str = Field(
        description="What the final deliverable should look like."
    )
    required_information: list[str] = Field(
        default_factory=list,
        description="Specific facts, data points, or questions that must be answered.",
    )
    requires_calculations: bool = Field(
        default=False,
        description="Whether numerical synthesis or calculations are needed.",
    )
    initial_search_queries: list[str] = Field(
        default_factory=list,
        description="Suggested high-signal starting web search queries.",
    )


class PlanTask(BaseModel):
    """Single step in the agent's dynamic execution plan."""

    task_id: str = Field(
        description="Short unique task identifier such as T1, T2."
    )
    description: str = Field(
        description="Clear actionable description of the task."
    )
    task_type: TaskType = Field(default=TaskType.RESEARCH)
    required_tool: ToolName = Field(
        description="Tool or internal operation selected for this task."
    )
    tool_reason: str = Field(
        default="",
        description="Why this tool is appropriate for accomplishing this task.",
    )
    tool_input: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments matching the selected tool's schema.",
    )
    expected_result: str = Field(
        description="What information or output this task should yield."
    )
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    is_required: bool = Field(
        default=True,
        description="Whether this task is required for full workflow success.",
    )

    @model_validator(mode="after")
    def _sync_report_generation_fields(self) -> "PlanTask":
        """Keep task_type and required_tool aligned."""

        if (
            self.task_type == TaskType.REPORT_GENERATION
            or self.required_tool == ToolName.REPORT_GENERATION
        ):
            self.task_type = TaskType.REPORT_GENERATION
            self.required_tool = ToolName.REPORT_GENERATION
            self.tool_input = {}

        elif (
            self.required_tool == ToolName.CALCULATOR
            and self.task_type == TaskType.RESEARCH
        ):
            self.task_type = TaskType.ANALYSIS

        return self


class ResearchPlan(BaseModel):
    """Phase 2 output containing the ordered list of tasks."""

    goal: str
    tasks: list[PlanTask] = Field(default_factory=list)


class ToolSelectionDecision(BaseModel):
    """Tool-selection verification or refinement."""

    selected_tool: ToolName
    reason: str
    tool_input: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Uniform return contract implemented by every NexusAI tool."""

    tool_name: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: Optional[StructuredError] = None
    execution_time_seconds: float = 0.0


class ToolExecutionRecord(BaseModel):
    """Historical log entry for one tool invocation."""

    task_id: str
    tool_name: str
    tool_reason: str = ""
    input_args: dict[str, Any] = Field(default_factory=dict)
    execution_time_seconds: float = 0.0
    output: Optional[dict[str, Any]] = None
    status: str = "completed"
    error: Optional[StructuredError] = None
    timestamp: str = Field(default_factory=utc_now_iso)


class EvaluationResult(BaseModel):
    """Phase 5 output evaluating whether collected research is sufficient."""

    is_sufficient: bool = Field(
        description="Whether enough reliable, sourced information exists."
    )
    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated relevance of gathered evidence.",
    )
    source_count: int = Field(
        ge=0,
        description="Number of distinct credible sources gathered.",
    )
    findings_supported: bool = Field(
        description="Whether core claims are backed by retrieved sources."
    )
    missing_information: list[str] = Field(default_factory=list)
    unreliable_findings: list[str] = Field(default_factory=list)
    reasoning: str = Field(
        description="Concise rationale for the sufficiency decision."
    )
    follow_up_tasks: list[PlanTask] = Field(default_factory=list)


class RecoveryProposal(BaseModel):
    """Gemini-proposed recovery strategy when a tool execution fails."""

    should_retry_same_tool: bool = False
    alternative_tool: Optional[ToolName] = None
    alternative_input: dict[str, Any] = Field(default_factory=dict)
    strategy_description: str
    can_recover: bool = True


class RecoveryAttempt(BaseModel):
    """Audit record capturing a failure recovery attempt and its outcome."""

    task_id: str
    failed_tool: str
    error_category: ErrorCategory
    error_message: str
    strategy: str
    alternative_tool: Optional[str] = None
    alternative_input: Optional[dict[str, Any]] = None
    succeeded: bool = False
    outcome_message: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class SourceReference(BaseModel):
    """Verified external source retrieved during research."""

    title: str
    url: str
    snippet: str = ""
    score: Optional[float] = None


class KeyFinding(BaseModel):
    """Research finding backed by one or more source URLs."""

    finding: str
    supporting_urls: list[str] = Field(default_factory=list)
    confidence: str = "medium"


class ResearchReport(BaseModel):
    """Final structured research report."""

    title: str
    objective: str
    execution_plan: list[dict[str, Any]] = Field(default_factory=list)
    methodology: str
    key_findings: list[KeyFinding] = Field(default_factory=list)
    detailed_analysis: str
    tool_usage_summary: list[dict[str, Any]] = Field(default_factory=list)
    source_references: list[SourceReference] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conclusion: str
    recovery_summary: list[RecoveryAttempt] = Field(default_factory=list)
    recovery_status: str = "not_needed"
    recovery_status_message: str = ""
    generated_at: str = Field(default_factory=utc_now_iso)
    model_used: str = ""


class AgentRunResult(BaseModel):
    """Complete end-to-end state returned by ResearchController."""

    goal: str
    status: str = "initialized"
    recovery_status: str = "not_needed"
    recovery_status_message: str = ""
    unsuccessful_required_tasks: list[str] = Field(default_factory=list)
    goal_analysis: Optional[GoalAnalysis] = None
    plan: Optional[ResearchPlan] = None
    executions: list[ToolExecutionRecord] = Field(default_factory=list)
    evaluations: list[EvaluationResult] = Field(default_factory=list)
    recoveries: list[RecoveryAttempt] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    report: Optional[ResearchReport] = None
    error: Optional[StructuredError] = None
    iterations_used: int = 0
    markdown_path: Optional[str] = None
    json_path: Optional[str] = None
