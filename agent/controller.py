"""Top-level orchestrator driving NexusAI through Phases 1-6 and report synthesis."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from agent.evaluator import ResearchEvaluator
from agent.executor import TaskExecutor, ToolRegistry
from agent.planner import ResearchPlanner
from agent.recovery import FailureRecoveryManager
from agent.validation import (
    append_failure_limitations,
    compute_recovery_status,
    is_report_generation_task,
)
from config import AppConfig
from models.schemas import (
    AgentRunResult,
    ErrorCategory,
    GoalAnalysis,
    PlanTask,
    ResearchPlan,
    ResearchReport,
    SourceReference,
    StructuredError,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
)
from services.gemini_service import GeminiService
from services.tavily_service import TavilyService
from tools.calculator import CalculatorTool
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReaderTool
from utils.logger import get_logger
from utils.report_generator import ReportGenerator
from utils.retry import ServiceError, classify_error

ProgressCallback = Callable[[str, dict[str, Any]], None]


class ResearchController:
    """Autonomous research controller executing goal analysis, planning, tools, evaluation, recovery, and reporting."""

    def __init__(
        self,
        config: AppConfig,
        *,
        gemini_service: Optional[GeminiService] = None,
        tavily_service: Optional[TavilyService] = None,
        registry: Optional[ToolRegistry] = None,
        report_generator: Optional[ReportGenerator] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.logger = logger or get_logger(
            "nexusai",
            level=config.log_level,
            secrets=[s for s in (config.gemini_api_key, config.tavily_api_key) if s],
        )
        self.gemini_service = gemini_service or GeminiService(config=config, logger=self.logger)
        self.tavily_service = tavily_service or TavilyService(config=config, logger=self.logger)

        if registry is not None:
            self.registry = registry
        else:
            self.registry = ToolRegistry(
                tools=[
                    WebSearchTool(self.tavily_service),
                    WebpageReaderTool(
                        timeout_seconds=config.webpage_timeout_seconds,
                        max_chars=config.max_webpage_chars,
                    ),
                    CalculatorTool(),
                ]
            )

        self.planner = ResearchPlanner(self.gemini_service, logger=self.logger)
        self.executor = TaskExecutor(self.registry, self.gemini_service, logger=self.logger)
        self.evaluator = ResearchEvaluator(
            self.gemini_service,
            max_additional_iterations=config.max_additional_iterations,
            logger=self.logger,
        )
        self.recovery_manager = FailureRecoveryManager(
            self.registry,
            self.gemini_service,
            logger=self.logger,
        )
        self.report_generator = report_generator or ReportGenerator(config.outputs_dir)

    def run(
        self,
        goal: str,
        *,
        save_outputs: bool = True,
        on_event: Optional[ProgressCallback] = None,
        prior_result: Optional[AgentRunResult] = None,
    ) -> AgentRunResult:
        """Run the full autonomous research workflow for ``goal``, optionally resuming preserved state."""
        cleaned_goal = (goal or "").strip()
        if prior_result is not None and prior_result.goal.strip() == cleaned_goal:
            run_result = prior_result.model_copy(deep=True)
            run_result.status = "running"
            run_result.error = None
        else:
            run_result = AgentRunResult(goal=cleaned_goal, status="running")

        def _emit(event_type: str, payload: dict[str, Any]) -> None:
            if on_event is not None:
                on_event(event_type, payload)

        if not cleaned_goal:
            run_result.status = "failed"
            run_result.error = StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message="Please enter a non-empty research goal.",
                retryable=False,
                source="ResearchController",
            )
            return run_result

        validation = self.config.validate_credentials()
        if not validation.is_valid:
            run_result.status = "failed"
            run_result.error = StructuredError(
                category=ErrorCategory.MISSING_API_KEY,
                message=validation.message,
                retryable=False,
                source="ResearchController",
            )
            return run_result

        if hasattr(self.gemini_service, "reset_halt_state"):
            self.gemini_service.reset_halt_state()

        try:
            # Phase 1: Goal Analysis (reuse preserved analysis on retry)
            if run_result.goal_analysis is None:
                _emit("phase", {"phase": "Phase 1: Goal Analysis", "detail": "Understanding research objective..."})
                analysis = self.planner.analyze_goal(cleaned_goal)
                run_result.goal_analysis = analysis
            else:
                analysis = run_result.goal_analysis
            _emit("goal_analysis", {"analysis": analysis})

            # Phase 2: Planning (reuse preserved plan on retry)
            if run_result.plan is None:
                _emit("phase", {"phase": "Phase 2: Execution Planning", "detail": "Building multi-step research plan..."})
                plan = self.planner.create_plan(cleaned_goal, analysis)
                run_result.plan = plan
            else:
                plan = run_result.plan
            _emit("plan", {"plan": plan})

            # Phases 3, 4, 6: Sequential Execution & Failure Recovery
            self._execute_task_batch(
                cleaned_goal,
                plan.tasks,
                run_result,
                _emit,
                research_topic=analysis.research_topic,
            )

            # Phase 5: Evaluation + up to max_additional_iterations follow-ups
            already_sufficient = bool(run_result.evaluations and run_result.evaluations[-1].is_sufficient)
            iteration = run_result.iterations_used
            while not already_sufficient:
                if iteration >= self.evaluator.max_additional_iterations:
                    break
                _emit(
                    "phase",
                    {
                        "phase": "Phase 5: Evaluation",
                        "detail": f"Evaluating evidence completeness (iteration {iteration}/{self.evaluator.max_additional_iterations})...",
                    },
                )
                evaluation = self.evaluator.evaluate(
                    goal=cleaned_goal,
                    analysis=analysis,
                    executions=run_result.executions,
                    sources=run_result.sources,
                    iteration=iteration,
                )
                run_result.evaluations.append(evaluation)
                _emit("evaluation", {"evaluation": evaluation, "iteration": iteration})

                if evaluation.is_sufficient or not evaluation.follow_up_tasks:
                    break

                iteration += 1
                run_result.iterations_used = iteration
                existing_ids = {t.task_id for t in plan.tasks}
                for idx, follow_task in enumerate(evaluation.follow_up_tasks, start=1):
                    if not follow_task.task_id or follow_task.task_id in existing_ids:
                        follow_task.task_id = f"F{iteration}_{idx}"
                    existing_ids.add(follow_task.task_id)
                # Insert follow-up research tasks before any deferred internal report_generation tasks.
                first_report_idx = next(
                    (i for i, t in enumerate(plan.tasks) if is_report_generation_task(t)),
                    len(plan.tasks),
                )
                plan.tasks[first_report_idx:first_report_idx] = evaluation.follow_up_tasks
                _emit("plan", {"plan": plan})
                self._execute_task_batch(
                    cleaned_goal,
                    evaluation.follow_up_tasks,
                    run_result,
                    _emit,
                    research_topic=analysis.research_topic,
                )

            # Internal Report Generation (handles explicit report_generation tasks and final synthesis)
            self._execute_report_generation(
                goal=cleaned_goal,
                analysis=analysis,
                plan=plan,
                run_result=run_result,
                save_outputs=save_outputs,
                emit=_emit,
            )

            run_result.status = "completed"
            _emit("completed", {"result": run_result})
            return run_result

        except ServiceError as exc:
            self.logger.error("Agent run stopped due to ServiceError: %s", exc.structured_error.message)
            run_result.status = "failed"
            run_result.error = exc.structured_error
            _emit("error", {"error": exc.structured_error, "result": run_result})
            return run_result
        except Exception as exc:  # noqa: BLE001 - converted cleanly without crashing UI
            structured = classify_error(exc, source="ResearchController")
            self.logger.exception("Unhandled error in ResearchController: %s", structured.message)
            run_result.status = "failed"
            run_result.error = structured
            _emit("error", {"error": structured, "result": run_result})
            return run_result

    def _execute_task_batch(
        self,
        goal: str,
        tasks: list[PlanTask],
        run_result: AgentRunResult,
        emit: Callable[[str, dict[str, Any]], None],
        *,
        research_topic: str = "",
    ) -> None:
        """Execute a list of tasks sequentially, deferring report_generation and recovering failures."""
        for task in tasks:
            if task.status in (TaskStatus.COMPLETED, TaskStatus.RECOVERED):
                continue

            if is_report_generation_task(task):
                self.logger.info(
                    "Deferring internal report_generation task %s until research evaluation completes.",
                    task.task_id,
                )
                continue

            if task.status == TaskStatus.FAILED:
                err = StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=task.tool_reason or f"Task {task.task_id} failed pre-execution validation.",
                    retryable=False,
                    source="ResearchPlanner",
                )
                record = ToolExecutionRecord(
                    task_id=task.task_id,
                    tool_name=task.required_tool.value,
                    tool_reason=task.tool_reason,
                    input_args=dict(task.tool_input),
                    execution_time_seconds=0.0,
                    output=None,
                    status="failed",
                    error=err,
                )
                run_result.executions.append(record)
                emit("execution", {"record": record, "task": task})
                continue

            emit(
                "phase",
                {
                    "phase": f"Phase 3 & 4: Executing {task.task_id}",
                    "detail": f"{task.description} ({task.required_tool.value})",
                    "current_task_id": task.task_id,
                },
            )
            record, new_sources = self.executor.execute_task(goal, task, run_result.executions)
            run_result.executions.append(record)
            self._merge_sources(run_result.sources, new_sources)
            emit("execution", {"record": record, "task": task})

            if record.status == "failed":
                emit(
                    "phase",
                    {
                        "phase": f"Phase 6: Failure Recovery ({task.task_id})",
                        "detail": f"Recovering from {record.tool_name} error...",
                        "current_task_id": task.task_id,
                    },
                )
                attempt, rec_record, rec_sources = self.recovery_manager.attempt_recovery(
                    goal=goal,
                    failed_task=task,
                    failed_record=record,
                    executions=run_result.executions,
                    research_topic=research_topic,
                )
                run_result.recoveries.append(attempt)
                if rec_record is not None:
                    run_result.executions.append(rec_record)
                self._merge_sources(run_result.sources, rec_sources)
                emit("recovery", {"attempt": attempt, "record": rec_record, "task": task})

    def _execute_report_generation(
        self,
        *,
        goal: str,
        analysis: GoalAnalysis,
        plan: ResearchPlan,
        run_result: AgentRunResult,
        save_outputs: bool,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> ResearchReport:
        """Execute internal report_generation tasks and compute honest recovery status."""
        report_tasks = [t for t in plan.tasks if is_report_generation_task(t)]
        for rt in report_tasks:
            rt.status = TaskStatus.IN_PROGRESS

        emit(
            "phase",
            {
                "phase": "Final Report Synthesis",
                "detail": "Writing sourced research report...",
                "current_task_id": report_tasks[0].task_id if report_tasks else None,
            },
        )

        started = time.perf_counter()
        report = self.gemini_service.generate_report(
            goal=goal,
            analysis=analysis,
            plan=plan,
            executions=run_result.executions,
            recoveries=run_result.recoveries,
            sources=run_result.sources,
        )
        elapsed = time.perf_counter() - started

        # Mark internal report_generation tasks completed before computing final recovery status.
        for rt in report_tasks:
            rt.status = TaskStatus.COMPLETED
            rec = ToolExecutionRecord(
                task_id=rt.task_id,
                tool_name=ToolName.REPORT_GENERATION.value,
                tool_reason=rt.tool_reason or "Internal report synthesis performed by ResearchController.",
                input_args={},
                execution_time_seconds=elapsed,
                output={
                    "title": report.title,
                    "sources_cited": len(report.source_references),
                },
                status="completed",
                error=None,
            )
            run_result.executions.append(rec)
            emit("execution", {"record": rec, "task": rt})

        recovery_status, recovery_message, unsuccessful_required = compute_recovery_status(
            plan.tasks,
            run_result.recoveries,
        )
        run_result.recovery_status = recovery_status
        run_result.recovery_status_message = recovery_message
        run_result.unsuccessful_required_tasks = unsuccessful_required

        # Keep report metadata synchronized with final task statuses and limitations.
        report.recovery_status = recovery_status
        report.recovery_status_message = recovery_message
        report.execution_plan = [
            {
                "task_id": t.task_id,
                "description": t.description,
                "required_tool": t.required_tool.value,
                "status": t.status.value,
            }
            for t in plan.tasks
        ]
        report.tool_usage_summary = [
            {
                "task_id": e.task_id,
                "tool_name": e.tool_name,
                "status": e.status,
                "execution_time_seconds": round(e.execution_time_seconds, 3),
                "notes": e.error.message if e.error else e.tool_reason,
            }
            for e in run_result.executions
        ]
        report.limitations = append_failure_limitations(
            report.limitations,
            plan.tasks,
            run_result.recoveries,
        )

        run_result.report = report
        if report_tasks:
            emit("plan", {"plan": plan})

        if save_outputs:
            md_path, json_path = self.report_generator.save_report(report)
            run_result.markdown_path = str(md_path)
            run_result.json_path = str(json_path)

        return report

    @staticmethod
    def _merge_sources(existing: list[SourceReference], incoming: list[SourceReference]) -> None:
        """Deduplicate source references by URL while preserving discovery order."""
        seen_urls = {s.url for s in existing}
        for src in incoming:
            if src.url and src.url not in seen_urls:
                existing.append(src)
                seen_urls.add(src.url)
