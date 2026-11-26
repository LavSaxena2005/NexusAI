"""Unit tests for configuration validation, planning, and dynamic tool selection."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent.executor import TaskExecutor, ToolRegistry
from agent.planner import ResearchPlanner
from config import AppConfig
from models.schemas import (
    GoalAnalysis,
    PlanTask,
    ResearchPlan,
    TaskStatus,
    TaskType,
    ToolExecutionRecord,
    ToolName,
    ToolSelectionDecision,
)
from tools.calculator import CalculatorTool
from utils.logger import redact_secrets


def test_config_missing_and_placeholder_keys() -> None:
    cfg_missing = AppConfig(gemini_api_key=None, tavily_api_key="your_tavily_api_key_here")
    validation = cfg_missing.validate_credentials()
    assert validation.is_valid is False
    assert "GEMINI_API_KEY" in validation.missing_keys
    assert "TAVILY_API_KEY" in validation.missing_keys

    public_status = cfg_missing.get_public_status()
    assert public_status["is_ready"] is False
    assert "your_tavily_api_key_here" not in str(public_status)


def test_config_valid_keys_never_exposed_in_public_status_or_logs() -> None:
    cfg = AppConfig(
        gemini_api_key="AIzaSyFakeTestKey1234567890",
        tavily_api_key="tvly-FakeTestKey1234567890",
    )
    validation = cfg.validate_credentials()
    assert validation.is_valid is True
    assert validation.missing_keys == []

    status = cfg.get_public_status()
    assert status["gemini_configured"] is True
    assert status["tavily_configured"] is True
    assert "AIzaSyFakeTestKey1234567890" not in str(status)
    assert "tvly-FakeTestKey1234567890" not in str(status)

    redacted = redact_secrets(
        "Failed call using AIzaSyFakeTestKey1234567890 and tvly-FakeTestKey1234567890",
        [cfg.gemini_api_key, cfg.tavily_api_key],
    )
    assert "AIzaSyFakeTestKey1234567890" not in redacted
    assert "tvly-FakeTestKey1234567890" not in redacted
    assert "[REDACTED]" in redacted


def test_planner_validates_goal_analysis_and_plan() -> None:
    mock_gemini = MagicMock()
    analysis = GoalAnalysis(
        main_objective="Identify five trends in Agentic AI.",
        research_topic="Agentic AI",
        expected_output="Cited summary of five trends.",
        required_information=["Latest frameworks", "Tool-use patterns"],
        requires_calculations=False,
        initial_search_queries=["Agentic AI trends 2026"],
    )
    plan = ResearchPlan(
        goal="Research Agentic AI",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Search latest Agentic AI trends",
                required_tool=ToolName.WEB_SEARCH,
                tool_reason="Retrieve recent web articles.",
                tool_input={"query": "Agentic AI trends 2026", "max_results": 5},
                expected_result="Relevant articles and URLs.",
                status=TaskStatus.PENDING,
            )
        ],
    )
    mock_gemini.analyze_goal.return_value = analysis
    mock_gemini.create_plan.return_value = plan

    planner = ResearchPlanner(gemini_service=mock_gemini)
    out_analysis = planner.analyze_goal("Research Agentic AI")
    out_plan = planner.create_plan("Research Agentic AI", out_analysis)

    assert out_analysis.research_topic == "Agentic AI"
    assert len(out_plan.tasks) == 1
    assert out_plan.tasks[0].required_tool == ToolName.WEB_SEARCH
    assert out_plan.tasks[0].status == TaskStatus.PENDING


def test_dynamic_tool_selection_refines_calculator_from_prior_output() -> None:
    mock_gemini = MagicMock()
    mock_gemini.select_tool_for_task.return_value = ToolSelectionDecision(
        selected_tool=ToolName.CALCULATOR,
        reason="Compute total monthly cost from retrieved cloud pricing.",
        tool_input={"expression": "24 + 48 + 12"},
    )
    registry = ToolRegistry([CalculatorTool()])
    executor = TaskExecutor(registry=registry, gemini_service=mock_gemini)

    calc_task = PlanTask(
        task_id="T2",
        description="Calculate total monthly cloud hosting cost",
        required_tool=ToolName.CALCULATOR,
        tool_reason="Sum pricing retrieved in T1.",
        tool_input={"expression": "0"},
        expected_result="Total monthly cost.",
    )
    prior_execs = [
        ToolExecutionRecord(
            task_id="T1",
            tool_name="web_search",
            input_args={"query": "cloud VM pricing"},
            output={"results": [{"content": "Provider A: $24/mo, B: $48/mo, C: $12/mo"}]},
            status="completed",
        )
    ]

    record, _ = executor.execute_task("Calculate cloud costs", calc_task, prior_execs)
    assert record.status == "completed"
    assert record.output is not None
    assert record.output["result"] == 84.0
    mock_gemini.select_tool_for_task.assert_called_once()


def test_controller_missing_credentials_returns_structured_error(tmp_path) -> None:
    from agent.controller import ResearchController

    cfg = AppConfig(gemini_api_key=None, tavily_api_key=None, outputs_dir=tmp_path)
    controller = ResearchController(config=cfg)
    result = controller.run("Research Agentic AI")

    assert result.status == "failed"
    assert result.error is not None
    assert result.error.category.value == "missing_api_key"
    assert result.report is None


def test_controller_end_to_end_respects_max_iterations(tmp_path) -> None:
    from agent.controller import ResearchController
    from models.schemas import EvaluationResult, KeyFinding, ResearchReport, SourceReference
    from tools.base_tool import BaseTool
    from pydantic import BaseModel

    class _DummySearchInput(BaseModel):
        query: str
        max_results: int = 5

    class _DummySearchTool(BaseTool):
        name = "web_search"
        description = "Dummy search"
        input_schema = _DummySearchInput

        def _run(self, validated_input: BaseModel):
            return {
                "query": validated_input.query,
                "results": [
                    {
                        "title": "Source A",
                        "url": "https://example.org/a",
                        "content": "Evidence snippet",
                        "score": 0.9,
                    }
                ],
            }

    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        max_additional_iterations=2,
        outputs_dir=tmp_path,
    )
    mock_gemini = MagicMock()
    mock_gemini.analyze_goal.return_value = GoalAnalysis(
        main_objective="Test objective",
        research_topic="Testing",
        expected_output="Report",
    )
    mock_gemini.create_plan.return_value = ResearchPlan(
        goal="Test goal",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Initial search",
                required_tool=ToolName.WEB_SEARCH,
                tool_reason="Gather initial info",
                tool_input={"query": "test", "max_results": 3},
                expected_result="Links",
            )
        ],
    )
    # Evaluator always asks for more research to confirm controller caps at 2 additional iterations.
    def _make_eval(*_args, **_kwargs) -> EvaluationResult:
        return EvaluationResult(
            is_sufficient=False,
            relevance_score=0.6,
            source_count=1,
            findings_supported=True,
            missing_information=["More depth"],
            reasoning="Need one more pass.",
            follow_up_tasks=[
                PlanTask(
                    task_id="F1",
                    description="Follow-up search",
                    required_tool=ToolName.WEB_SEARCH,
                    tool_reason="Fill gap",
                    tool_input={"query": "test depth", "max_results": 2},
                    expected_result="More links",
                )
            ],
        )

    mock_gemini.evaluate_research.side_effect = _make_eval
    mock_gemini.generate_report.return_value = ResearchReport(
        title="Mocked End-to-End Report",
        objective="Test objective",
        methodology="Mocked",
        key_findings=[
            KeyFinding(
                finding="Verified finding",
                supporting_urls=["https://example.org/a"],
                confidence="high",
            )
        ],
        detailed_analysis="Analysis",
        source_references=[SourceReference(title="Source A", url="https://example.org/a")],
        limitations=[],
        conclusion="Done",
        model_used="gemini-2.5-flash",
    )

    controller = ResearchController(
        config=cfg,
        gemini_service=mock_gemini,
        registry=ToolRegistry([_DummySearchTool()]),
    )
    result = controller.run("Test goal", save_outputs=True)

    assert result.status == "completed"
    assert result.iterations_used == 2
    assert result.markdown_path is not None
    assert result.json_path is not None


def test_executor_rejects_empty_web_search_query_without_calling_tool() -> None:
    mock_search_tool = MagicMock()
    mock_search_tool.name = "web_search"
    mock_search_tool.description = "Web search"
    registry = ToolRegistry([mock_search_tool])
    executor = TaskExecutor(registry=registry, gemini_service=None)

    bad_task = PlanTask(
        task_id="T1",
        description="Search for Agentic AI trends",
        required_tool=ToolName.WEB_SEARCH,
        tool_input={"query": "   "},
        expected_result="Links",
    )
    record, sources = executor.execute_task("Research Agentic AI", bad_task, [])

    assert record.status == "failed"
    assert record.error is not None
    assert record.error.category.value == "validation_error"
    assert bad_task.status == TaskStatus.FAILED
    assert sources == []
    mock_search_tool.execute.assert_not_called()


def test_planner_normalizes_report_generation_and_marks_unfixed_invalid_tasks_failed() -> None:
    mock_gemini = MagicMock()
    analysis = GoalAnalysis(
        main_objective="Research AI agents",
        research_topic="AI agents",
        expected_output="Cited report",
    )
    plan = ResearchPlan(
        goal="Research AI agents",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Search AI agents",
                required_tool=ToolName.WEB_SEARCH,
                tool_input={"query": ""},
                expected_result="Articles",
            ),
            PlanTask(
                task_id="T2",
                description="Generate the final research report",
                required_tool=ToolName.WEB_SEARCH,
                tool_input={"query": ""},
                expected_result="Final cited report",
            ),
        ],
    )
    mock_gemini.create_plan.return_value = plan
    # Simulate Gemini failing to repair T1 with a still-empty query.
    mock_gemini.select_tool_for_task.return_value = ToolSelectionDecision(
        selected_tool=ToolName.WEB_SEARCH,
        reason="Still missing query",
        tool_input={"query": ""},
    )

    planner = ResearchPlanner(gemini_service=mock_gemini)
    out_plan = planner.create_plan("Research AI agents", analysis)

    assert out_plan.tasks[0].status == TaskStatus.FAILED
    assert "validation failed" in out_plan.tasks[0].tool_reason.lower()
    assert out_plan.tasks[1].required_tool == ToolName.REPORT_GENERATION
    assert out_plan.tasks[1].task_type == TaskType.REPORT_GENERATION
    assert out_plan.tasks[1].tool_input == {}
    assert out_plan.tasks[1].status == TaskStatus.PENDING


def test_controller_handles_report_generation_task_internally_without_web_search(tmp_path) -> None:
    from agent.controller import ResearchController
    from models.schemas import EvaluationResult, KeyFinding, ResearchReport, SourceReference
    from pydantic import BaseModel
    from tools.base_tool import BaseTool

    search_queries: list[str] = []

    class _SearchInput(BaseModel):
        query: str
        max_results: int = 5

    class _SpySearchTool(BaseTool):
        name = "web_search"
        description = "Spy search"
        input_schema = _SearchInput

        def _run(self, validated_input: BaseModel):
            search_queries.append(validated_input.query)
            return {
                "query": validated_input.query,
                "results": [
                    {
                        "title": "Agentic AI Source",
                        "url": "https://example.org/agentic",
                        "content": "Verified trend details.",
                        "score": 0.9,
                    }
                ],
            }

    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        outputs_dir=tmp_path,
    )
    mock_gemini = MagicMock()
    mock_gemini.analyze_goal.return_value = GoalAnalysis(
        main_objective="Research Agentic AI",
        research_topic="Agentic AI",
        expected_output="Cited report",
    )
    mock_gemini.create_plan.return_value = ResearchPlan(
        goal="Research Agentic AI",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Search Agentic AI trends",
                required_tool=ToolName.WEB_SEARCH,
                tool_input={"query": "Agentic AI 2026 trends", "max_results": 3},
                expected_result="Sources",
            ),
            PlanTask(
                task_id="T2",
                description="Generate final report",
                task_type=TaskType.REPORT_GENERATION,
                required_tool=ToolName.REPORT_GENERATION,
                tool_reason="Synthesize final report internally.",
                expected_result="Final Markdown and JSON report",
            ),
        ],
    )
    mock_gemini.evaluate_research.return_value = EvaluationResult(
        is_sufficient=True,
        relevance_score=0.9,
        source_count=1,
        findings_supported=True,
        reasoning="Sufficient evidence gathered.",
    )
    mock_gemini.generate_report.return_value = ResearchReport(
        title="Agentic AI Report",
        objective="Research Agentic AI",
        methodology="Spy test",
        key_findings=[
            KeyFinding(
                finding="Verified trend",
                supporting_urls=["https://example.org/agentic"],
                confidence="high",
            )
        ],
        detailed_analysis="Analysis",
        source_references=[SourceReference(title="Agentic AI Source", url="https://example.org/agentic")],
        limitations=[],
        conclusion="Done",
        model_used="gemini-2.5-flash",
    )

    controller = ResearchController(
        config=cfg,
        gemini_service=mock_gemini,
        registry=ToolRegistry([_SpySearchTool()]),
    )
    result = controller.run("Research Agentic AI", save_outputs=False)

    assert result.status == "completed"
    assert result.report is not None
    assert search_queries == ["Agentic AI 2026 trends"]
    assert result.plan is not None
    assert result.plan.tasks[1].status == TaskStatus.COMPLETED
    report_execs = [e for e in result.executions if e.tool_name == "report_generation"]
    assert len(report_execs) == 1
    assert report_execs[0].status == "completed"
