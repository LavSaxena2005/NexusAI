"""Unit tests for Markdown/JSON report generation and citation integrity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from config import AppConfig
from models.schemas import (
    ErrorCategory,
    GoalAnalysis,
    KeyFinding,
    PlanTask,
    RecoveryAttempt,
    ResearchPlan,
    ResearchReport,
    SourceReference,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
)
from services.gemini_service import GeminiService
from utils.report_generator import ReportGenerator


def _sample_report() -> ResearchReport:
    return ResearchReport(
        title="Agentic AI Trends Report",
        objective="Identify five key trends in Agentic AI.",
        execution_plan=[
            {
                "task_id": "T1",
                "description": "Search Agentic AI trends",
                "required_tool": "web_search",
                "status": "completed",
            }
        ],
        methodology="Sequential autonomous planning, Tavily web search, and Gemini evaluation.",
        key_findings=[
            KeyFinding(
                finding="Multi-agent orchestration is becoming standard for complex workflows.",
                supporting_urls=["https://example.org/trends"],
                confidence="high",
            )
        ],
        detailed_analysis="Detailed synthesis grounded in retrieved sources.",
        tool_usage_summary=[
            {
                "task_id": "T1",
                "tool_name": "web_search",
                "status": "completed",
                "execution_time_seconds": 1.25,
                "notes": "Retrieved 5 sources.",
            }
        ],
        source_references=[
            SourceReference(
                title="Agentic AI 2026",
                url="https://example.org/trends",
                snippet="Overview of agentic trends.",
                score=0.95,
            )
        ],
        limitations=["Snapshot reflects search results at run time."],
        conclusion="Agentic AI continues shifting toward verifiable, tool-grounded execution.",
        recovery_summary=[
            RecoveryAttempt(
                task_id="T2",
                failed_tool="webpage_reader",
                error_category=ErrorCategory.NETWORK_ERROR,
                error_message="Timeout",
                strategy="Fallback to Tavily search",
                alternative_tool="web_search",
                succeeded=True,
                outcome_message="Recovered via web_search.",
            )
        ],
        model_used="gemini-2.5-flash",
    )


def test_markdown_contains_all_required_sections_and_citations() -> None:
    generator = ReportGenerator()
    report = _sample_report()
    md = generator.to_markdown(report)

    expected_headings = [
        "# Agentic AI Trends Report",
        "## 1. Research Objective",
        "## 2. Execution Plan",
        "## 3. Methodology",
        "## 4. Key Findings",
        "## 5. Detailed Analysis",
        "## 6. Tool Usage Summary",
        "## Failure Recovery Summary",
        "## 7. Source References",
        "## 8. Limitations",
        "## 9. Conclusion",
    ]
    for heading in expected_headings:
        assert heading in md
    assert "https://example.org/trends" in md


def test_save_report_creates_valid_markdown_and_json_files(tmp_path: Path) -> None:
    generator = ReportGenerator(outputs_dir=tmp_path)
    report = _sample_report()
    md_path, json_path = generator.save_report(report, timestamp="20261125_120000")

    assert md_path.exists()
    assert json_path.exists()
    assert md_path.name == "report_20261125_120000.md"
    assert json_path.name == "report_20261125_120000.json"

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["title"] == "Agentic AI Trends Report"
    assert parsed["key_findings"][0]["supporting_urls"] == ["https://example.org/trends"]
    assert parsed["source_references"][0]["url"] == "https://example.org/trends"
    assert parsed["tool_usage_summary"][0]["tool_name"] == "web_search"


def test_gemini_report_synthesis_strips_unverified_citations() -> None:
    cfg = AppConfig(gemini_api_key="AIzaDummyKey123456", tavily_api_key="tvly-DummyKey123456")
    raw_body_json = json.dumps(
        {
            "title": "Test Report",
            "objective": "Verify citation filtering",
            "methodology": "Mocked synthesis",
            "key_findings": [
                {
                    "finding": "Verified claim",
                    "supporting_urls": [
                        "https://verified.example.com/a",
                        "https://hallucinated.example.com/fake",
                    ],
                    "confidence": "high",
                }
            ],
            "detailed_analysis": "Analysis text.",
            "limitations": ["Test limitation"],
            "conclusion": "Test conclusion.",
        }
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text=raw_body_json,
    )

    service = GeminiService(config=cfg, client=mock_client, sleep_fn=lambda _: None)
    analysis = GoalAnalysis(
        main_objective="Verify",
        research_topic="Verification",
        expected_output="Report",
    )
    plan = ResearchPlan(
        goal="Verify",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Search",
                required_tool=ToolName.WEB_SEARCH,
                expected_result="Results",
                status=TaskStatus.COMPLETED,
            )
        ],
    )
    executions = [
        ToolExecutionRecord(
            task_id="T1",
            tool_name="web_search",
            status="completed",
            execution_time_seconds=0.5,
        )
    ]
    sources = [SourceReference(title="Verified Source", url="https://verified.example.com/a")]

    report = service.generate_report(
        goal="Verify",
        analysis=analysis,
        plan=plan,
        executions=executions,
        recoveries=[],
        sources=sources,
    )

    assert report.key_findings[0].supporting_urls == ["https://verified.example.com/a"]
    assert "https://hallucinated.example.com/fake" not in report.key_findings[0].supporting_urls


def test_report_generated_after_partial_recovery_and_documents_non_critical_failure(tmp_path: Path) -> None:
    from pydantic import BaseModel

    from agent.controller import ResearchController
    from agent.executor import ToolRegistry
    from agent.validation import compute_recovery_status
    from models.schemas import EvaluationResult, RecoveryProposal
    from tools.base_tool import BaseTool

    class _SearchInput(BaseModel):
        query: str
        max_results: int = 5

    class _SearchTool(BaseTool):
        name = "web_search"
        description = "Mock search"
        input_schema = _SearchInput

        def _run(self, validated_input: BaseModel):
            return {
                "query": validated_input.query,
                "results": [
                    {
                        "title": "Recovered Source",
                        "url": "https://example.org/recovered",
                        "content": "Recovered benchmark data.",
                        "score": 0.9,
                    }
                ],
            }

    class _ReaderInput(BaseModel):
        url: str

    class _FailingReaderTool(BaseTool):
        name = "webpage_reader"
        description = "Always fails"
        input_schema = _ReaderInput

        def _run(self, validated_input: BaseModel):
            raise RuntimeError(f"Connection failed for {validated_input.url}")

    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        outputs_dir=tmp_path,
    )
    mock_gemini = MagicMock()
    mock_gemini.analyze_goal.return_value = GoalAnalysis(
        main_objective="Compare LLM agent benchmarks",
        research_topic="LLM agent benchmarks",
        expected_output="Cited report",
    )
    # T1 (required) fails webpage_reader then recovers via web_search.
    # T2 (non-critical, is_required=False) fails webpage_reader and recovery is not feasible.
    mock_gemini.create_plan.return_value = ResearchPlan(
        goal="Compare LLM agent benchmarks",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Read primary benchmark URL",
                required_tool=ToolName.WEBPAGE_READER,
                tool_input={"url": "https://broken.example.com/llm-agent-benchmarks"},
                expected_result="Benchmark summary",
                is_required=True,
            ),
            PlanTask(
                task_id="T2",
                description="Read optional secondary blog",
                required_tool=ToolName.WEBPAGE_READER,
                tool_input={"url": "https://broken.example.com/optional-notes"},
                expected_result="Extra commentary",
                is_required=False,
            ),
            PlanTask(
                task_id="T3",
                description="Generate final report",
                required_tool=ToolName.REPORT_GENERATION,
                expected_result="Final report",
            ),
        ],
    )
    mock_gemini.propose_recovery.side_effect = [
        RecoveryProposal(
            should_retry_same_tool=False,
            alternative_tool=ToolName.WEB_SEARCH,
            alternative_input={"query": "LLM agent benchmarks", "max_results": 5},
            strategy_description="Fallback to Tavily search for LLM agent benchmarks.",
            can_recover=True,
        ),
        RecoveryProposal(
            should_retry_same_tool=False,
            alternative_tool=None,
            alternative_input={},
            strategy_description="Optional blog unavailable; skip alternative search.",
            can_recover=False,
        ),
    ]
    mock_gemini.evaluate_research.return_value = EvaluationResult(
        is_sufficient=True,
        relevance_score=0.85,
        source_count=1,
        findings_supported=True,
        reasoning="Primary evidence recovered.",
    )
    mock_gemini.generate_report.return_value = ResearchReport(
        title="LLM Agent Benchmarks Report",
        objective="Compare LLM agent benchmarks",
        methodology="Mocked partial recovery run",
        key_findings=[
            KeyFinding(
                finding="Benchmarks show strong tool-use gains.",
                supporting_urls=["https://example.org/recovered"],
                confidence="medium",
            )
        ],
        detailed_analysis="Primary task recovered via Tavily search; optional task T2 failed.",
        source_references=[SourceReference(title="Recovered Source", url="https://example.org/recovered")],
        limitations=[],
        conclusion="Completed with partial recovery.",
        model_used="gemini-2.5-flash",
    )

    controller = ResearchController(
        config=cfg,
        gemini_service=mock_gemini,
        registry=ToolRegistry([_SearchTool(), _FailingReaderTool()]),
    )
    result = controller.run("Compare LLM agent benchmarks", save_outputs=True)

    assert result.status == "completed"
    assert result.report is not None
    assert result.recovery_status == "partial"
    assert result.report.recovery_status == "partial"
    assert result.unsuccessful_required_tasks == []
    assert any("T2" in lim for lim in result.report.limitations)

    md = ReportGenerator().to_markdown(result.report)
    assert "Overall Recovery Status (`partial`)" in md
    assert "Task T2" in md
    assert "Original Error" in md
    assert "Recovery Strategy" in md

    # Honest recovery status must never claim complete when a required task remains unsuccessful.
    tasks_with_failed_req = [
        PlanTask(
            task_id="T1",
            description="Required search",
            required_tool=ToolName.WEB_SEARCH,
            tool_input={"query": "ai"},
            expected_result="Results",
            status=TaskStatus.RECOVERED,
            is_required=True,
        ),
        PlanTask(
            task_id="T2",
            description="Required calc",
            required_tool=ToolName.CALCULATOR,
            tool_input={"expression": "1+1"},
            expected_result="Sum",
            status=TaskStatus.FAILED,
            is_required=True,
        ),
    ]
    rec_list = [
        RecoveryAttempt(
            task_id="T1",
            failed_tool="webpage_reader",
            error_category=ErrorCategory.NETWORK_ERROR,
            error_message="Timeout",
            strategy="Fallback search",
            alternative_tool="web_search",
            succeeded=True,
            outcome_message="Recovered T1",
        ),
        RecoveryAttempt(
            task_id="T2",
            failed_tool="calculator",
            error_category=ErrorCategory.TOOL_EXECUTION_ERROR,
            error_message="Failed calc",
            strategy="No fallback",
            succeeded=False,
            outcome_message="Failed T2",
        ),
    ]
    status, msg, failed_req = compute_recovery_status(tasks_with_failed_req, rec_list)
    assert status != "complete"
    assert status == "partial"
    assert failed_req == ["T2"]
    assert "T2" in msg
