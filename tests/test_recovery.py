"""Unit tests for Phase 6 FailureRecoveryManager."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent.executor import ToolRegistry
from agent.recovery import FailureRecoveryManager
from models.schemas import (
    ErrorCategory,
    PlanTask,
    RecoveryProposal,
    StructuredError,
    TaskStatus,
    ToolExecutionRecord,
    ToolName,
    ToolResult,
)


def test_recovery_switches_from_unreachable_webpage_to_web_search() -> None:
    mock_web_search = MagicMock()
    mock_web_search.name = "web_search"
    mock_web_search.description = "Web search"
    mock_web_search.execute.return_value = ToolResult(
        tool_name="web_search",
        success=True,
        data={
            "query": "open source LLM agent benchmarks",
            "results": [
                {
                    "title": "Benchmark Study",
                    "url": "https://example.org/benchmarks",
                    "content": "Agent benchmark overview.",
                    "score": 0.91,
                }
            ],
        },
        execution_time_seconds=0.4,
    )

    mock_gemini = MagicMock()
    mock_gemini.propose_recovery.return_value = RecoveryProposal(
        should_retry_same_tool=False,
        alternative_tool=ToolName.WEB_SEARCH,
        alternative_input={"query": "open source LLM agent benchmarks", "max_results": 5},
        strategy_description="Fallback to Tavily search after unreachable webpage.",
        can_recover=True,
    )

    registry = ToolRegistry([mock_web_search])
    manager = FailureRecoveryManager(registry=registry, gemini_service=mock_gemini)

    failed_task = PlanTask(
        task_id="T1",
        description="Read unreachable webpage",
        required_tool=ToolName.WEBPAGE_READER,
        tool_input={"url": "https://nonexistent.invalid/report"},
        expected_result="Page text",
        status=TaskStatus.FAILED,
    )
    failed_record = ToolExecutionRecord(
        task_id="T1",
        tool_name="webpage_reader",
        input_args={"url": "https://nonexistent.invalid/report"},
        status="failed",
        error=StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message="Connection failed for nonexistent.invalid.",
            retryable=True,
            source="webpage_reader",
        ),
    )

    attempt, rec_record, sources = manager.attempt_recovery(
        goal="Read page and recover",
        failed_task=failed_task,
        failed_record=failed_record,
        executions=[failed_record],
    )

    assert attempt.succeeded is True
    assert attempt.alternative_tool == "web_search"
    assert failed_task.status == TaskStatus.RECOVERED
    assert rec_record is not None
    assert rec_record.status == "recovered"
    assert len(sources) == 1
    assert sources[0].url == "https://example.org/benchmarks"


def test_recovery_honestly_reports_failure_when_alternative_also_fails() -> None:
    mock_web_search = MagicMock()
    mock_web_search.name = "web_search"
    mock_web_search.description = "Web search"
    mock_web_search.execute.return_value = ToolResult(
        tool_name="web_search",
        success=False,
        error=StructuredError(
            category=ErrorCategory.TOOL_EXECUTION_ERROR,
            message="Search returned 0 results.",
            retryable=False,
            source="web_search",
        ),
        execution_time_seconds=0.2,
    )

    mock_gemini = MagicMock()
    mock_gemini.propose_recovery.return_value = RecoveryProposal(
        should_retry_same_tool=False,
        alternative_tool=ToolName.WEB_SEARCH,
        alternative_input={"query": "extremely obscure query", "max_results": 3},
        strategy_description="Try alternative web search.",
        can_recover=True,
    )

    registry = ToolRegistry([mock_web_search])
    manager = FailureRecoveryManager(registry=registry, gemini_service=mock_gemini)

    failed_task = PlanTask(
        task_id="T1",
        description="Read unreachable page",
        required_tool=ToolName.WEBPAGE_READER,
        tool_input={"url": "https://nonexistent.invalid/page"},
        expected_result="Page text",
        status=TaskStatus.FAILED,
    )
    failed_record = ToolExecutionRecord(
        task_id="T1",
        tool_name="webpage_reader",
        input_args={"url": "https://nonexistent.invalid/page"},
        status="failed",
        error=StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message="Unreachable host.",
            retryable=True,
            source="webpage_reader",
        ),
    )

    attempt, rec_record, sources = manager.attempt_recovery(
        goal="Test honest failure",
        failed_task=failed_task,
        failed_record=failed_record,
        executions=[failed_record],
    )

    assert attempt.succeeded is False
    assert failed_task.status == TaskStatus.FAILED
    assert rec_record is not None
    assert rec_record.status == "failed"
    assert sources == []
    assert "failed" in attempt.outcome_message.lower()


def test_recovery_aborts_on_invalid_api_key() -> None:
    registry = ToolRegistry([])
    manager = FailureRecoveryManager(registry=registry, gemini_service=None)

    failed_task = PlanTask(
        task_id="T1",
        description="Run web search",
        required_tool=ToolName.WEB_SEARCH,
        tool_input={"query": "test"},
        expected_result="Search hits",
        status=TaskStatus.FAILED,
    )
    failed_record = ToolExecutionRecord(
        task_id="T1",
        tool_name="web_search",
        input_args={"query": "test"},
        status="failed",
        error=StructuredError(
            category=ErrorCategory.INVALID_API_KEY,
            message="Invalid Tavily API key.",
            retryable=False,
            source="TavilyService",
        ),
    )

    attempt, rec_record, sources = manager.attempt_recovery(
        goal="Search",
        failed_task=failed_task,
        failed_record=failed_record,
        executions=[failed_record],
    )

    assert attempt.succeeded is False
    assert rec_record is None
    assert sources == []


def test_webpage_failure_extracts_topic_from_goal_and_url_and_searches_tavily() -> None:
    captured_queries: list[str] = []

    def _fake_search(**kwargs):
        captured_queries.append(kwargs["query"])
        return ToolResult(
            tool_name="web_search",
            success=True,
            data={
                "query": kwargs["query"],
                "results": [
                    {
                        "title": "Kubernetes GPU Autoscaling Costs",
                        "url": "https://cloud.example.org/k8s-gpu-costs",
                        "content": "GPU autoscaling pricing analysis.",
                        "score": 0.92,
                    }
                ],
            },
            execution_time_seconds=0.3,
        )

    mock_web_search = MagicMock()
    mock_web_search.name = "web_search"
    mock_web_search.description = "Web search"
    mock_web_search.input_schema = None
    mock_web_search.execute.side_effect = _fake_search

    # Even if Gemini proposes an off-topic generic query, recovery must keep the original topic.
    mock_gemini = MagicMock()
    mock_gemini.propose_recovery.return_value = RecoveryProposal(
        should_retry_same_tool=False,
        alternative_tool=ToolName.WEB_SEARCH,
        alternative_input={"query": "latest news information", "max_results": 5},
        strategy_description="Search web instead of reading page.",
        can_recover=True,
    )

    registry = ToolRegistry([mock_web_search])
    manager = FailureRecoveryManager(registry=registry, gemini_service=mock_gemini)

    failed_task = PlanTask(
        task_id="T1",
        description="Read unreachable webpage",
        required_tool=ToolName.WEBPAGE_READER,
        tool_input={"url": "https://broken.example.com/blog/kubernetes-gpu-autoscaling-costs"},
        expected_result="Cost details",
        status=TaskStatus.FAILED,
    )
    failed_record = ToolExecutionRecord(
        task_id="T1",
        tool_name="webpage_reader",
        input_args={"url": "https://broken.example.com/blog/kubernetes-gpu-autoscaling-costs"},
        status="failed",
        error=StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message="Connection timed out.",
            retryable=True,
            source="webpage_reader",
        ),
    )

    attempt, rec_record, sources = manager.attempt_recovery(
        goal="Read https://broken.example.com/blog/kubernetes-gpu-autoscaling-costs",
        failed_task=failed_task,
        failed_record=failed_record,
        executions=[failed_record],
        research_topic="Kubernetes GPU autoscaling costs",
    )

    assert attempt.succeeded is True
    assert attempt.error_category == ErrorCategory.NETWORK_ERROR
    assert attempt.error_message == "Connection timed out."
    assert attempt.alternative_tool == "web_search"
    assert attempt.strategy
    assert attempt.outcome_message
    assert len(captured_queries) == 1
    lowered = captured_queries[0].lower()
    assert "kubernetes" in lowered
    assert "gpu" in lowered
    assert "unreachable" not in lowered
    assert rec_record is not None
    assert rec_record.status == "recovered"
    assert len(sources) == 1


def test_webpage_failure_deterministic_fallback_never_searches_generic_description() -> None:
    captured_queries: list[str] = []

    def _fake_search(**kwargs):
        captured_queries.append(kwargs["query"])
        return ToolResult(
            tool_name="web_search",
            success=True,
            data={
                "query": kwargs["query"],
                "results": [
                    {
                        "title": "LLM Agent Benchmarks",
                        "url": "https://example.org/llm-benchmarks",
                        "content": "Benchmark details.",
                        "score": 0.9,
                    }
                ],
            },
            execution_time_seconds=0.2,
        )

    mock_web_search = MagicMock()
    mock_web_search.name = "web_search"
    mock_web_search.description = "Web search"
    mock_web_search.input_schema = None
    mock_web_search.execute.side_effect = _fake_search

    registry = ToolRegistry([mock_web_search])
    manager = FailureRecoveryManager(registry=registry, gemini_service=None)

    failed_task = PlanTask(
        task_id="T1",
        description="Read unreachable webpage",
        required_tool=ToolName.WEBPAGE_READER,
        tool_input={"url": "https://nonexistent-nexusai-test-domain-404.invalid/research-report"},
        expected_result="Benchmark report",
        status=TaskStatus.FAILED,
    )
    failed_record = ToolExecutionRecord(
        task_id="T1",
        tool_name="webpage_reader",
        input_args={"url": "https://nonexistent-nexusai-test-domain-404.invalid/research-report"},
        status="failed",
        error=StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message="DNS resolution failed.",
            retryable=True,
            source="webpage_reader",
        ),
    )

    attempt, rec_record, _ = manager.attempt_recovery(
        goal=(
            "Read https://nonexistent-nexusai-test-domain-404.invalid/research-report and recover "
            "by searching for the latest open-source LLM agent benchmarks using an alternative source."
        ),
        failed_task=failed_task,
        failed_record=failed_record,
        executions=[failed_record],
    )

    assert attempt.succeeded is True
    assert rec_record is not None
    assert len(captured_queries) == 1
    assert "llm" in captured_queries[0].lower()
    assert "benchmarks" in captured_queries[0].lower()
    assert "unreachable" not in captured_queries[0].lower()
