"""Phase 5 (Research Evaluation) module with bounded iterative deepening."""

from __future__ import annotations

import logging
from typing import Optional

from agent.validation import is_report_generation_task, looks_like_report_generation, validate_task_input
from models.schemas import (
    EvaluationResult,
    GoalAnalysis,
    SourceReference,
    TaskStatus,
    ToolExecutionRecord,
)
from services.gemini_service import GeminiService


class ResearchEvaluator:
    """Evaluates gathered evidence for sufficiency and prevents infinite research loops."""

    def __init__(
        self,
        gemini_service: GeminiService,
        max_additional_iterations: int = 2,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.gemini_service = gemini_service
        self.max_additional_iterations = max(0, max_additional_iterations)
        self.logger = logger or logging.getLogger("nexusai.evaluator")

    def evaluate(
        self,
        goal: str,
        analysis: GoalAnalysis,
        executions: list[ToolExecutionRecord],
        sources: list[SourceReference],
        iteration: int,
    ) -> EvaluationResult:
        """Assess completeness and enforce the max_additional_iterations safety bound."""
        self.logger.info(
            "Phase 5: Evaluating collected research (iteration %d/%d).",
            iteration,
            self.max_additional_iterations,
        )
        evaluation = self.gemini_service.evaluate_research(
            goal=goal,
            analysis=analysis,
            executions=executions,
            sources=sources,
            iteration=iteration,
            max_iterations=self.max_additional_iterations,
        )

        # Enforce hard loop limit regardless of model suggestion.
        if iteration >= self.max_additional_iterations:
            evaluation.follow_up_tasks = []
        else:
            valid_follow_ups = []
            for idx, task in enumerate(evaluation.follow_up_tasks, start=1):
                if not task.task_id:
                    task.task_id = f"F{iteration + 1}_{idx}"
                task.status = TaskStatus.PENDING
                if is_report_generation_task(task) or looks_like_report_generation(task):
                    continue
                if validate_task_input(task.required_tool, task.tool_input) is not None:
                    continue
                valid_follow_ups.append(task)
            evaluation.follow_up_tasks = valid_follow_ups

        return evaluation
