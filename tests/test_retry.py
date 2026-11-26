"""Unit tests for retry backoff, HTTP 429 rate limits, and Gemini error handling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import AppConfig
from models.schemas import ErrorCategory, GoalAnalysis, StructuredError
from services.gemini_service import GeminiService
from utils.retry import ServiceError, classify_error, retry_with_backoff


class _FakeHTTPError(Exception):
    def __init__(self, message: str, code: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=code, headers=headers)


def test_retry_succeeds_after_transient_server_errors() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise _FakeHTTPError("503 Service Unavailable", code=503)
        return "ok"

    result = retry_with_backoff(
        flaky,
        source="TestService",
        max_attempts=3,
        base_delay=1.0,
        max_retry_wait=15.0,
        jitter=False,
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert calls["count"] == 3
    assert sleeps == [1.0, 2.0]


def test_rate_limit_respects_retry_after_header() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def rate_limited() -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise _FakeHTTPError("429 Too Many Requests", code=429, retry_after="4")
        return "recovered"

    result = retry_with_backoff(
        rate_limited,
        source="GeminiService",
        max_attempts=3,
        base_delay=1.0,
        max_retry_wait=15.0,
        jitter=False,
        sleep_fn=sleeps.append,
    )
    assert result == "recovered"
    assert sleeps == [4.0]


def test_rate_limit_exceeding_max_wait_fails_immediately() -> None:
    sleeps: list[float] = []

    def heavy_rate_limit() -> str:
        raise _FakeHTTPError("429 Too Many Requests", code=429, retry_after="120")

    with pytest.raises(ServiceError) as exc_info:
        retry_with_backoff(
            heavy_rate_limit,
            source="GeminiService",
            max_attempts=3,
            base_delay=1.0,
            max_retry_wait=15.0,
            jitter=False,
            sleep_fn=sleeps.append,
        )

    assert exc_info.value.structured_error.category == ErrorCategory.RATE_LIMIT
    assert "retry again later" in exc_info.value.structured_error.message.lower()
    assert sleeps == []


def test_invalid_api_key_is_never_retried() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def bad_auth() -> str:
        calls["count"] += 1
        raise _FakeHTTPError("401 API_KEY_INVALID", code=401)

    with pytest.raises(ServiceError) as exc_info:
        retry_with_backoff(
            bad_auth,
            source="GeminiService",
            max_attempts=3,
            sleep_fn=sleeps.append,
        )

    assert calls["count"] == 1
    assert sleeps == []
    assert exc_info.value.structured_error.category == ErrorCategory.INVALID_API_KEY


def test_gemini_service_retries_malformed_response_then_succeeds() -> None:
    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        max_retries=3,
        base_retry_delay_seconds=0.1,
    )
    valid_analysis = GoalAnalysis(
        main_objective="Analyze AI agents",
        research_topic="AI agents",
        expected_output="Structured report",
        required_information=["Key frameworks"],
        requires_calculations=False,
        initial_search_queries=["AI agents 2026"],
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=None, text="{invalid-json"),
        SimpleNamespace(parsed=valid_analysis, text=valid_analysis.model_dump_json()),
    ]

    service = GeminiService(config=cfg, client=mock_client, sleep_fn=lambda _: None)
    result = service.analyze_goal("Analyze AI agents")

    assert result.research_topic == "AI agents"
    assert mock_client.models.generate_content.call_count == 2


def test_gemini_service_stops_on_missing_api_key() -> None:
    cfg = AppConfig(gemini_api_key=None, tavily_api_key="tvly-DummyKey123456")
    service = GeminiService(config=cfg)
    with pytest.raises(ServiceError) as exc_info:
        service.analyze_goal("Test goal")
    assert exc_info.value.structured_error.category == ErrorCategory.MISSING_API_KEY


@pytest.mark.parametrize(
    "error_text,expected_seconds",
    [
        ("429 RESOURCE_EXHAUSTED. Please retry in 27.5s.", 27.5),
        (
            "429 RESOURCE_EXHAUSTED {'error': {'message': 'You exceeded your current quota', "
            "'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '12s'}]}}",
            12.0,
        ),
        ("429 Too Many Requests; retryDelay: '500ms'", 0.5),
        ("429 RESOURCE_EXHAUSTED. Please retry in 1m 30s.", 90.0),
    ],
)
def test_classify_error_parses_gemini_retry_after_formats(error_text: str, expected_seconds: float) -> None:
    err = classify_error(RuntimeError(error_text), source="GeminiService")
    assert err.category == ErrorCategory.RATE_LIMIT
    assert err.retryable is True
    assert err.retry_after_seconds == pytest.approx(expected_seconds)


def test_retry_after_header_with_unit_suffix_is_respected() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def rate_limited() -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise _FakeHTTPError("429 Too Many Requests", code=429, retry_after="6s")
        return "ok"

    result = retry_with_backoff(
        rate_limited,
        source="GeminiService",
        max_attempts=3,
        base_delay=1.0,
        max_retry_wait=15.0,
        jitter=False,
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert sleeps == [6.0]


def test_rate_limit_stops_after_max_attempts_and_halts_subsequent_gemini_calls() -> None:
    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        max_retries=2,
        base_retry_delay_seconds=0.1,
        max_retry_wait_seconds=10.0,
    )
    sleeps: list[float] = []
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _FakeHTTPError(
        "429 RESOURCE_EXHAUSTED. Please retry in 2s.",
        code=429,
        retry_after="2",
    )

    service = GeminiService(config=cfg, client=mock_client, sleep_fn=sleeps.append)

    with pytest.raises(ServiceError) as exc_info:
        service.analyze_goal("Analyze AI trends")

    assert exc_info.value.structured_error.category == ErrorCategory.RATE_LIMIT
    assert mock_client.models.generate_content.call_count == 2
    assert sleeps == [2.0]

    # Subsequent calls on the halted service must not hit the Gemini API again.
    with pytest.raises(ServiceError) as second_exc:
        service.analyze_goal("Second call after limit")

    assert second_exc.value.structured_error.category == ErrorCategory.RATE_LIMIT
    assert mock_client.models.generate_content.call_count == 2


def test_controller_preserves_state_on_rate_limit_and_resumes_without_repeating_calls(tmp_path) -> None:
    from pydantic import BaseModel

    from agent.controller import ResearchController
    from agent.executor import ToolRegistry
    from models.schemas import (
        EvaluationResult,
        KeyFinding,
        PlanTask,
        ResearchPlan,
        ResearchReport,
        SourceReference,
        TaskStatus,
        ToolName,
    )
    from tools.base_tool import BaseTool

    class _SearchInput(BaseModel):
        query: str
        max_results: int = 5

    class _DummySearchTool(BaseTool):
        name = "web_search"
        description = "Dummy search"
        input_schema = _SearchInput

        def _run(self, validated_input: BaseModel):
            return {
                "query": validated_input.query,
                "results": [
                    {
                        "title": "Preserved Source",
                        "url": "https://example.org/preserved",
                        "content": "Preserved evidence.",
                        "score": 0.9,
                    }
                ],
            }

    cfg = AppConfig(
        gemini_api_key="AIzaDummyKey123456",
        tavily_api_key="tvly-DummyKey123456",
        max_additional_iterations=0,
        outputs_dir=tmp_path,
    )
    mock_gemini = MagicMock()
    mock_gemini.analyze_goal.return_value = GoalAnalysis(
        main_objective="Research AI",
        research_topic="AI",
        expected_output="Report",
    )
    mock_gemini.create_plan.return_value = ResearchPlan(
        goal="Research AI",
        tasks=[
            PlanTask(
                task_id="T1",
                description="Search AI",
                required_tool=ToolName.WEB_SEARCH,
                tool_input={"query": "AI trends", "max_results": 3},
                expected_result="Links",
            )
        ],
    )
    # Fail during report synthesis with 429 RATE_LIMIT, then succeed on resumed retry.
    rate_err = StructuredError(
        category=ErrorCategory.RATE_LIMIT,
        message="Rate limit reached for GeminiService. Server requested retry after 5.0s.",
        retryable=False,
        retry_after_seconds=5.0,
        source="GeminiService",
    )
    mock_gemini.generate_report.side_effect = [
        ServiceError(rate_err),
        ResearchReport(
            title="Resumed Report",
            objective="Research AI",
            methodology="Resumed",
            key_findings=[
                KeyFinding(
                    finding="Preserved finding",
                    supporting_urls=["https://example.org/preserved"],
                    confidence="high",
                )
            ],
            detailed_analysis="Analysis",
            source_references=[SourceReference(title="Preserved Source", url="https://example.org/preserved")],
            limitations=[],
            conclusion="Done",
            model_used="gemini-2.5-flash",
        ),
    ]

    controller = ResearchController(
        config=cfg,
        gemini_service=mock_gemini,
        registry=ToolRegistry([_DummySearchTool()]),
    )

    first_run = controller.run("Research AI", save_outputs=False)
    assert first_run.status == "failed"
    assert first_run.error is not None
    assert first_run.error.category == ErrorCategory.RATE_LIMIT
    # Goal, analysis, plan, completed task, and gathered sources are preserved.
    assert first_run.goal == "Research AI"
    assert first_run.goal_analysis is not None
    assert first_run.plan is not None
    assert first_run.plan.tasks[0].status == TaskStatus.COMPLETED
    assert len(first_run.sources) == 1
    # max_additional_iterations=0 avoids unnecessary evaluate_research call.
    mock_gemini.evaluate_research.assert_not_called()

    # Resume using preserved state: Phase 1, Phase 2, and T1 must not be repeated.
    resumed_run = controller.run("Research AI", save_outputs=False, prior_result=first_run)
    assert resumed_run.status == "completed"
    assert resumed_run.report is not None
    assert resumed_run.report.title == "Resumed Report"
    assert mock_gemini.analyze_goal.call_count == 1
    assert mock_gemini.create_plan.call_count == 1
    assert len(resumed_run.executions) == 1


def test_format_rate_limit_message_includes_wait_and_preserved_state() -> None:
    from app import format_rate_limit_message

    err = StructuredError(
        category=ErrorCategory.RATE_LIMIT,
        message="Rate limit reached.",
        retryable=False,
        retry_after_seconds=25.0,
        source="GeminiService",
    )
    msg = format_rate_limit_message(err)
    assert "429" in msg
    assert "25s" in msg
    assert "preserved" in msg.lower()
    assert "retry preserved run" in msg.lower()
