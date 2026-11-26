"""Phase 3 (Dynamic Tool Selection) and Phase 4 (Task Execution) module."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from agent.validation import (
    is_report_generation_task,
    looks_like_report_generation,
    normalize_report_generation_task,
    validate_task_input,
)
from models.schemas import (
    ErrorCategory,
    PlanTask,
    SourceReference,
    StructuredError,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
    ToolResult,
    ToolSelectionDecision,
)
from services.gemini_service import GeminiService
from tools.base_tool import BaseTool
from utils.retry import is_fatal_or_rate_limit_error


class ToolRegistry:
    """Registry mapping ToolName values to concrete BaseTool implementations."""

    def __init__(self, tools: Optional[list[BaseTool]] = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, tool_name: str | ToolName) -> Optional[BaseTool]:
        key = tool_name.value if isinstance(tool_name, ToolName) else str(tool_name)
        return self._tools.get(key)

    def list_tools(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]


class TaskExecutor:
    """Selects tools dynamically and executes planned tasks sequentially."""

    def __init__(
        self,
        registry: ToolRegistry,
        gemini_service: Optional[GeminiService] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.registry = registry
        self.gemini_service = gemini_service
        self.logger = logger or logging.getLogger("nexusai.executor")

    def select_tool(
        self,
        goal: str,
        task: PlanTask,
        executions: list[ToolExecutionRecord],
    ) -> ToolSelectionDecision:
        """Phase 3: Confirm or dynamically refine the tool and arguments for a task."""
        if is_report_generation_task(task) or looks_like_report_generation(task):
            normalize_report_generation_task(task)
            return ToolSelectionDecision(
                selected_tool=ToolName.REPORT_GENERATION,
                reason=task.tool_reason or "Internal report synthesis performed by ResearchController.",
                tool_input={},
            )

        validation_err = validate_task_input(
            task.required_tool,
            task.tool_input,
            registry=self.registry,
        )
        needs_context_refinement = (
            task.required_tool == ToolName.CALCULATOR and bool(executions)
        )
        should_refine = validation_err is not None or needs_context_refinement

        if should_refine and self.gemini_service is not None and (executions or validation_err is not None):
            context_summary = self._build_context_summary(executions)
            if validation_err is not None and not executions:
                context_summary = f"Validation issue requiring correction: {validation_err.message}"
            self.logger.info(
                "Phase 3: Dynamically refining tool selection/arguments for task %s.",
                task.task_id,
            )
            try:
                decision = self.gemini_service.select_tool_for_task(goal, task, context_summary)
                if isinstance(decision, ToolSelectionDecision):
                    return decision
            except Exception as exc:  # noqa: BLE001 - preserve validation failure path
                if is_fatal_or_rate_limit_error(exc):
                    raise
                self.logger.warning(
                    "Phase 3 tool selection/correction failed for %s: %s",
                    task.task_id,
                    exc,
                )

        reason = task.tool_reason or f"Selected '{task.required_tool.value}' based on execution plan."
        return ToolSelectionDecision(
            selected_tool=task.required_tool,
            reason=reason,
            tool_input=dict(task.tool_input),
        )

    def execute_task(
        self,
        goal: str,
        task: PlanTask,
        executions: list[ToolExecutionRecord],
    ) -> tuple[ToolExecutionRecord, list[SourceReference]]:
        """Phase 4: Validate inputs, execute a single task using its selected tool, and record telemetry."""
        task.status = TaskStatus.IN_PROGRESS
        decision = self.select_tool(goal, task, executions)
        task.required_tool = decision.selected_tool
        task.tool_reason = decision.reason
        task.tool_input = dict(decision.tool_input)

        if decision.selected_tool == ToolName.REPORT_GENERATION:
            err = StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message=(
                    "report_generation is an internal controller operation and must not be executed "
                    "as an external tool call."
                ),
                retryable=False,
                source="TaskExecutor",
            )
            task.status = TaskStatus.FAILED
            return (
                ToolExecutionRecord(
                    task_id=task.task_id,
                    tool_name=ToolName.REPORT_GENERATION.value,
                    tool_reason=decision.reason,
                    input_args={},
                    execution_time_seconds=0.0,
                    output=None,
                    status="failed",
                    error=err,
                ),
                [],
            )

        validation_err = validate_task_input(
            decision.selected_tool,
            decision.tool_input,
            registry=self.registry,
        )
        if validation_err is not None:
            task.status = TaskStatus.FAILED
            self.logger.warning(
                "Pre-execution validation failed for task %s (%s): %s",
                task.task_id,
                decision.selected_tool.value,
                validation_err.message,
            )
            return (
                ToolExecutionRecord(
                    task_id=task.task_id,
                    tool_name=decision.selected_tool.value,
                    tool_reason=decision.reason,
                    input_args=dict(decision.tool_input),
                    execution_time_seconds=0.0,
                    output=None,
                    status="failed",
                    error=validation_err,
                ),
                [],
            )

        tool = self.registry.get(decision.selected_tool)
        if tool is None:
            err = StructuredError(
                category=ErrorCategory.TOOL_EXECUTION_ERROR,
                message=f"Tool '{decision.selected_tool.value}' is not registered.",
                retryable=False,
                source="TaskExecutor",
            )
            task.status = TaskStatus.FAILED
            record = ToolExecutionRecord(
                task_id=task.task_id,
                tool_name=decision.selected_tool.value,
                tool_reason=decision.reason,
                input_args=decision.tool_input,
                execution_time_seconds=0.0,
                output=None,
                status="failed",
                error=err,
            )
            return record, []

        self.logger.info(
            "Phase 4: Executing task %s with tool '%s'.",
            task.task_id,
            tool.name,
        )
        result: ToolResult = tool.execute(**decision.tool_input)
        discovered_sources = self._extract_sources(tool.name, result)

        if result.success:
            task.status = TaskStatus.COMPLETED
            record = ToolExecutionRecord(
                task_id=task.task_id,
                tool_name=tool.name,
                tool_reason=decision.reason,
                input_args=decision.tool_input,
                execution_time_seconds=result.execution_time_seconds,
                output=result.data,
                status="completed",
                error=None,
            )
        else:
            task.status = TaskStatus.FAILED
            record = ToolExecutionRecord(
                task_id=task.task_id,
                tool_name=tool.name,
                tool_reason=decision.reason,
                input_args=decision.tool_input,
                execution_time_seconds=result.execution_time_seconds,
                output=None,
                status="failed",
                error=result.error,
            )

        return record, discovered_sources

    @staticmethod
    def _needs_dynamic_refinement(task: PlanTask) -> bool:
        """Return True when tool arguments depend on prior outputs or are incomplete."""
        if task.required_tool == ToolName.CALCULATOR:
            return True
        if task.required_tool == ToolName.WEB_SEARCH and not str(task.tool_input.get("query", "")).strip():
            return True
        if task.required_tool == ToolName.WEBPAGE_READER and not str(task.tool_input.get("url", "")).strip():
            return True
        return False

    @staticmethod
    def _build_context_summary(executions: list[ToolExecutionRecord]) -> str:
        """Create a compact summary of prior tool outputs for dynamic argument synthesis."""
        snippets: list[dict[str, Any]] = []
        for rec in executions[-5:]:
            if rec.status == "completed" and rec.output:
                raw = json.dumps(rec.output, ensure_ascii=False, default=str)
                snippets.append(
                    {
                        "task_id": rec.task_id,
                        "tool": rec.tool_name,
                        "output_preview": raw[:1400],
                    }
                )
        return json.dumps(snippets, indent=2, ensure_ascii=False)

    @staticmethod
    def _extract_sources(tool_name: str, result: ToolResult) -> list[SourceReference]:
        """Extract verified SourceReference objects from successful web tool outputs."""
        if not result.success:
            return []

        sources: list[SourceReference] = []
        if tool_name == ToolName.WEB_SEARCH.value:
            for item in result.data.get("results", []):
                url = str(item.get("url") or "").strip()
                if url:
                    sources.append(
                        SourceReference(
                            title=str(item.get("title") or url),
                            url=url,
                            snippet=str(item.get("content") or "")[:400],
                            score=item.get("score"),
                        )
                    )
        elif tool_name == ToolName.WEBPAGE_READER.value:
            url = str(result.data.get("url") or "").strip()
            if url:
                sources.append(
                    SourceReference(
                        title=str(result.data.get("title") or url),
                        url=url,
                        snippet=str(result.data.get("content") or "")[:400],
                        score=None,
                    )
                )
        return sources
