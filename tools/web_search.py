"""Tavily-powered live web search tool."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from models.schemas import ErrorCategory, StructuredError
from services.tavily_service import TavilyService
from tools.base_tool import BaseTool
from utils.retry import ServiceError


class WebSearchInput(BaseModel):
    """Input schema for WebSearchTool."""

    query: str = Field(min_length=1, description="Search query to run against Tavily.")
    max_results: int = Field(default=5, ge=1, le=10, description="Maximum number of results.")

    @field_validator("query")
    @classmethod
    def _validate_non_empty_query(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        return cleaned


class WebSearchTool(BaseTool):
    """Tool that executes real-time web searches via TavilyService."""

    name = "web_search"
    description = (
        "Search the internet using Tavily for up-to-date information, returning "
        "titles, URLs, content snippets, and relevance scores."
    )
    input_schema = WebSearchInput

    def __init__(self, tavily_service: TavilyService) -> None:
        self.tavily_service = tavily_service

    def _run(self, validated_input: BaseModel) -> dict[str, Any]:
        assert isinstance(validated_input, WebSearchInput)
        result = self.tavily_service.search(
            query=validated_input.query,
            max_results=validated_input.max_results,
        )
        if result.get("is_empty"):
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.TOOL_EXECUTION_ERROR,
                    message=f"Web search returned no results for query: '{validated_input.query}'.",
                    retryable=True,
                    source=self.name,
                )
            )
        return result
