"""Shared task normalization, tool-input validation, and honest recovery-status helpers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, ValidationError

from models.schemas import (
    ErrorCategory,
    PlanTask,
    RecoveryAttempt,
    StructuredError,
    TaskStatus,
    TaskType,
    ToolName,
)

if TYPE_CHECKING:
    from agent.executor import ToolRegistry

_REPORT_GEN_KEYWORDS_RE = re.compile(
    r"\b("
    r"generate\s+(?:the\s+)?(?:final\s+)?(?:research\s+)?report|"
    r"compile\s+(?:the\s+)?(?:final\s+)?(?:research\s+)?report|"
    r"write\s+(?:the\s+)?(?:final\s+)?(?:research\s+)?report|"
    r"synthesize\s+(?:the\s+)?(?:final\s+)?(?:research\s+)?(?:report|findings)|"
    r"produce\s+(?:the\s+)?(?:final\s+)?(?:research\s+)?report|"
    r"report[_\s]+generation|"
    r"final\s+report\s+synthesis"
    r")\b",
    re.IGNORECASE,
)


def is_report_generation_task(task: PlanTask) -> bool:
    """Return True if ``task`` is the internal report-generation task type."""
    return (
        task.task_type == TaskType.REPORT_GENERATION
        or task.required_tool == ToolName.REPORT_GENERATION
    )


def looks_like_report_generation(task: PlanTask) -> bool:
    """Detect misclassified report-generation tasks (e.g. web_search with empty query)."""
    if is_report_generation_task(task):
        return True
    combined_text = f"{task.description} {task.expected_result}".strip()
    if not _REPORT_GEN_KEYWORDS_RE.search(combined_text):
        return False
    # If Gemini assigned web_search with empty query (or report-only wording), treat as internal report generation.
    if task.required_tool == ToolName.WEB_SEARCH and not str(task.tool_input.get("query") or "").strip():
        return True
    return False


def normalize_report_generation_task(task: PlanTask) -> PlanTask:
    """Convert a misclassified report-generation task into the internal report_generation type."""
    task.task_type = TaskType.REPORT_GENERATION
    task.required_tool = ToolName.REPORT_GENERATION
    task.tool_input = {}
    if not task.tool_reason or "web_search" in task.tool_reason.lower():
        task.tool_reason = "Internal report synthesis performed by ResearchController."
    return task


def validate_task_input(
    tool_name: Any,
    tool_input: Optional[dict[str, Any]],
    *,
    registry: Optional["ToolRegistry"] = None,
    allow_deferred_calculator: bool = False,
) -> Optional[StructuredError]:
    """Validate that ``tool_name`` is valid/available and ``tool_input`` satisfies required fields."""
    args = dict(tool_input or {})

    resolved_name: Optional[ToolName] = None
    if isinstance(tool_name, ToolName):
        resolved_name = tool_name
    elif isinstance(tool_name, str):
        try:
            resolved_name = ToolName(tool_name.strip())
        except ValueError:
            resolved_name = None

    if resolved_name is None:
        return StructuredError(
            category=ErrorCategory.VALIDATION_ERROR,
            message=f"Invalid or unsupported tool '{tool_name}'.",
            retryable=False,
            source="TaskValidator",
        )

    if resolved_name == ToolName.REPORT_GENERATION:
        return None

    if resolved_name == ToolName.WEB_SEARCH:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message="Invalid or missing input for 'web_search': 'query' must be a non-empty string.",
                retryable=False,
                source="TaskValidator",
            )
    elif resolved_name == ToolName.WEBPAGE_READER:
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            return StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message="Invalid or missing input for 'webpage_reader': 'url' must be a non-empty string.",
                retryable=False,
                source="TaskValidator",
            )
    elif resolved_name == ToolName.CALCULATOR:
        expr = args.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            if not allow_deferred_calculator:
                return StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message="Invalid or missing input for 'calculator': 'expression' must be a non-empty string.",
                    retryable=False,
                    source="TaskValidator",
                )

    if registry is not None:
        tool = registry.get(resolved_name)
        if tool is None:
            return StructuredError(
                category=ErrorCategory.TOOL_EXECUTION_ERROR,
                message=f"Tool '{resolved_name.value}' is not registered.",
                retryable=False,
                source="TaskValidator",
            )
        schema = getattr(tool, "input_schema", None)
        if (
            isinstance(schema, type)
            and issubclass(schema, BaseModel)
            and not (resolved_name == ToolName.CALCULATOR and allow_deferred_calculator)
        ):
            try:
                schema.model_validate(args)
            except ValidationError as exc:
                return StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=f"Invalid input for '{resolved_name.value}': {exc}",
                    retryable=False,
                    source="TaskValidator",
                )

    return None


def compute_recovery_status(
    tasks: list[PlanTask],
    recoveries: list[RecoveryAttempt],
) -> tuple[str, str, list[str]]:
    """Compute honest overall recovery status.

    Never returns ``"complete"`` if any required task remains unsuccessful.
    """
    unsuccessful_required = [
        t.task_id
        for t in tasks
        if t.is_required and t.status not in (TaskStatus.COMPLETED, TaskStatus.RECOVERED)
    ]
    failed_optional = [
        t.task_id
        for t in tasks
        if not t.is_required and t.status == TaskStatus.FAILED
    ]
    any_failed = [t.task_id for t in tasks if t.status == TaskStatus.FAILED]

    if not recoveries and not any_failed and not unsuccessful_required:
        return "not_needed", "All planned tasks completed without requiring recovery.", []

    succeeded_count = sum(1 for r in recoveries if r.succeeded)
    failed_recovery_count = sum(1 for r in recoveries if not r.succeeded)

    if unsuccessful_required:
        req_list = ", ".join(unsuccessful_required)
        if succeeded_count > 0:
            return (
                "partial",
                f"Partial recovery: {succeeded_count} recovery succeeded, {failed_recovery_count} failed; "
                f"required task(s) remain unsuccessful: {req_list}.",
                unsuccessful_required,
            )
        return (
            "failed",
            f"Recovery incomplete/failed: required task(s) remain unsuccessful: {req_list}.",
            unsuccessful_required,
        )

    if failed_optional or failed_recovery_count > 0:
        detail_parts: list[str] = []
        if succeeded_count > 0:
            detail_parts.append(f"{succeeded_count} recovery succeeded")
        if failed_recovery_count > 0:
            detail_parts.append(f"{failed_recovery_count} recovery failed")
        if failed_optional:
            detail_parts.append(f"non-critical task(s) failed: {', '.join(failed_optional)}")
        return (
            "partial",
            "Partial recovery: " + "; ".join(detail_parts) + ".",
            [],
        )

    return (
        "complete",
        f"Complete recovery: all {succeeded_count} failed task(s) recovered and all required tasks succeeded.",
        [],
    )


def append_failure_limitations(
    limitations: list[str],
    tasks: list[PlanTask],
    recoveries: list[RecoveryAttempt],
) -> list[str]:
    """Ensure every unsuccessful task and failed recovery is documented in report limitations."""
    updated = list(limitations)
    combined_lower = " ".join(updated).lower()

    def _has_task_mention(task_id: str) -> bool:
        return bool(re.search(rf"\b{re.escape(task_id.lower())}\b", combined_lower))

    for task in tasks:
        if task.status == TaskStatus.FAILED and not _has_task_mention(task.task_id):
            note = (
                f"Task {task.task_id} ({task.required_tool.value}) failed: "
                f"{task.tool_reason or task.description}."
            )
            updated.append(note)
            combined_lower += f" {note.lower()}"

    for rec in recoveries:
        if not rec.succeeded and not _has_task_mention(rec.task_id):
            note = (
                f"Recovery for task {rec.task_id} ({rec.failed_tool}) did not succeed: "
                f"{rec.outcome_message}"
            )
            updated.append(note)
            combined_lower += f" {note.lower()}"

    return updated
