"""Tavily web search service wrapper for real-time external information retrieval."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from tavily import TavilyClient

from config import AppConfig
from models.schemas import ErrorCategory, SourceReference, StructuredError
from utils.retry import ServiceError, retry_with_backoff


class TavilyService:
    """Wrapper around tavily-python SDK with normalization, validation, and retries."""

    def __init__(
        self,
        config: AppConfig,
        logger: Optional[logging.Logger] = None,
        client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("nexusai.tavily")
        self._client = client
        self._sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        """Lazily initialize TavilyClient after checking API credentials."""
        if self._client is not None:
            return self._client

        validation = self.config.validate_credentials()
        if not validation.tavily_configured:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.MISSING_API_KEY,
                    message="TAVILY_API_KEY is missing or uses a placeholder value. Please configure it in .env.",
                    retryable=False,
                    source="TavilyService",
                )
            )
        self._client = TavilyClient(api_key=self.config.tavily_api_key)
        return self._client

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "advanced",
        include_answer: bool = False,
    ) -> dict[str, Any]:
        """Execute a live Tavily search query and return normalized results."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message="Search query cannot be empty.",
                    retryable=False,
                    source="TavilyService",
                )
            )

        bounded_results = max(1, min(10, int(max_results)))
        client = self._get_client()

        def _invoke() -> dict[str, Any]:
            raw = client.search(
                query=cleaned_query,
                search_depth=search_depth,
                max_results=bounded_results,
                include_answer=include_answer,
                include_raw_content=False,
            )
            if not isinstance(raw, dict):
                raise ServiceError(
                    StructuredError(
                        category=ErrorCategory.MALFORMED_RESPONSE,
                        message="Tavily returned an unexpected non-dictionary response.",
                        retryable=True,
                        source="TavilyService",
                    )
                )
            return raw

        retry_kwargs: dict[str, Any] = {
            "source": "TavilyService",
            "max_attempts": self.config.max_retries,
            "base_delay": self.config.base_retry_delay_seconds,
            "max_retry_wait": self.config.max_retry_wait_seconds,
            "logger": self.logger,
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        raw_response = retry_with_backoff(_invoke, **retry_kwargs)
        return self._normalize_response(cleaned_query, raw_response)

    def search_multiple(
        self,
        queries: list[str],
        *,
        max_results: int = 5,
        search_depth: str = "advanced",
    ) -> list[dict[str, Any]]:
        """Execute multiple search queries sequentially and return normalized payloads."""
        outputs: list[dict[str, Any]] = []
        for query in queries:
            if query and query.strip():
                outputs.append(
                    self.search(
                        query,
                        max_results=max_results,
                        search_depth=search_depth,
                    )
                )
        return outputs

    @staticmethod
    def _normalize_response(query: str, raw: dict[str, Any]) -> dict[str, Any]:
        """Normalize Tavily search output into structured fields and SourceReference dicts."""
        raw_results = raw.get("results") or []
        normalized_results: list[dict[str, Any]] = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            title = str(item.get("title") or url).strip()
            content = str(item.get("content") or "").strip()
            raw_score = item.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else None

            ref = SourceReference(
                title=title,
                url=url,
                snippet=content,
                score=score,
            )
            normalized_results.append(
                {
                    "title": ref.title,
                    "url": ref.url,
                    "content": ref.snippet,
                    "score": ref.score,
                }
            )

        return {
            "query": query,
            "result_count": len(normalized_results),
            "answer": raw.get("answer"),
            "results": normalized_results,
            "is_empty": len(normalized_results) == 0,
        }
