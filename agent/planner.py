"""Phase 1 (Goal Analysis) and Phase 2 (Execution Planning) module."""

from __future__ import annotations

import logging
from typing import Optional

from agent.validation import (
    is_report_generation_task,
    looks_like_report_generation,
    normalize_report_generation_task,
    validate_task_input,
)
from models.schemas import (
    ErrorCategory,
    GoalAnalysis,
    PlanTask,
    ResearchPlan,
    StructuredError,
    TaskStatus,
    ToolName,
    ToolSelectionDecision,
)
from services.gemini_service import GeminiService
from utils.retry import ServiceError, is_fatal_or_rate_limit_error


class ResearchPlanner:
    """Decomposes a high-level user goal into a structured, tool-backed execution plan."""

    def __init__(
        self,
        gemini_service: GeminiService,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.gemini_service = gemini_service
        self.logger = logger or logging.getLogger("nexusai.planner")

    def analyze_goal(self, goal: str) -> GoalAnalysis:
        """Analyze the user's goal using Gemini."""
        cleaned_goal = (goal or "").strip()
        if not cleaned_goal:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message="Research goal cannot be empty.",
                    retryable=False,
                    source="ResearchPlanner",
                )
            )
        self.logger.info("Phase 1: Analyzing research goal.")
        return self.gemini_service.analyze_goal(cleaned_goal)

    def create_plan(self, goal: str, analysis: GoalAnalysis) -> ResearchPlan:
        """Create, validate, and normalize an execution plan with tasks, tools, and statuses."""
        cleaned_goal = (goal or "").strip()
        self.logger.info("Phase 2: Generating execution plan.")
        plan = self.gemini_service.create_plan(cleaned_goal, analysis)

        if not plan.tasks:
            # Fallback to initial search queries from goal analysis if Gemini returned empty tasks.
            fallback_queries = [q.strip() for q in analysis.initial_search_queries if q and q.strip()]
            if not fallback_queries:
                fallback_queries = [cleaned_goal]
            plan.tasks = [
                PlanTask(
                    task_id=f"T{idx}",
                    description=f"Search external sources for: {query}",
                    required_tool=ToolName.WEB_SEARCH,
                    tool_reason="Gather authoritative initial sources via live web search.",
                    tool_input={"query": query, "max_results": 5},
                    expected_result="Relevant source URLs and content snippets.",
                    status=TaskStatus.PENDING,
                )
                for idx, query in enumerate(fallback_queries[:3], start=1)
            ]

        self.validate_and_correct_tasks(cleaned_goal, plan.tasks)
        return plan

    def validate_and_correct_tasks(
        self,
        goal: str,
        tasks: list[PlanTask],
        *,
        allow_report_generation: bool = True,
        id_prefix: str = "T",
    ) -> list[PlanTask]:
        """Normalize report tasks, validate inputs, and repair or mark invalid tasks as failed."""
        for idx, task in enumerate(tasks, start=1):
            if not task.task_id:
                task.task_id = f"{id_prefix}{idx}"
            task.status = TaskStatus.PENDING

            if looks_like_report_generation(task):
                if allow_report_generation:
                    normalize_report_generation_task(task)
                    continue
                task.status = TaskStatus.FAILED
                task.tool_reason = (
                    "Invalid follow-up task: report_generation is an internal synthesis step "
                    "handled after research evaluation."
                )
                continue

            if is_report_generation_task(task):
                if allow_report_generation:
                    normalize_report_generation_task(task)
                else:
                    task.status = TaskStatus.FAILED
                    task.tool_reason = (
                        "Invalid follow-up task: report_generation cannot be scheduled as a follow-up tool."
                    )
                continue

            val_err = validate_task_input(
                task.required_tool,
                task.tool_input,
                allow_deferred_calculator=(idx > 1),
            )
            if val_err is None:
                continue

            # Attempt to correct invalid/missing inputs using Gemini.
            corrected = self._attempt_task_correction(goal, task, val_err.message)
            if corrected is not None:
                if corrected.selected_tool == ToolName.REPORT_GENERATION and allow_report_generation:
                    task.required_tool = ToolName.REPORT_GENERATION
                    normalize_report_generation_task(task)
                    continue
                re_err = validate_task_input(
                    corrected.selected_tool,
                    corrected.tool_input,
                    allow_deferred_calculator=(idx > 1),
                )
                if re_err is None:
                    task.required_tool = corrected.selected_tool
                    task.tool_reason = corrected.reason or task.tool_reason
                    task.tool_input = dict(corrected.tool_input)
                    continue
                val_err = re_err

            task.status = TaskStatus.FAILED
            task.tool_reason = f"Planned task validation failed: {val_err.message}"
            self.logger.warning(
                "Task %s marked failed during plan validation: %s",
                task.task_id,
                val_err.message,
            )

        return tasks

    def _attempt_task_correction(
        self,
        goal: str,
        task: PlanTask,
        issue_message: str,
    ) -> Optional[ToolSelectionDecision]:
        """Ask Gemini to fix a planned task that has an invalid tool or missing input."""
        if self.gemini_service is None:
            return None
        try:
            decision = self.gemini_service.select_tool_for_task(
                goal,
                task,
                f"Plan validation issue to fix: {issue_message}",
            )
        except Exception as exc:  # noqa: BLE001 - fall back to marking task failed clearly
            if is_fatal_or_rate_limit_error(exc):
                raise
            self.logger.warning("Gemini plan correction failed for %s: %s", task.task_id, exc)
            return None
        if isinstance(decision, ToolSelectionDecision):
            return decision
        return None
