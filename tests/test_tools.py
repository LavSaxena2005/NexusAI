"""Unit tests for URL validation, WebpageReaderTool, and WebSearchTool."""

from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from config import AppConfig
from models.schemas import ErrorCategory
from services.tavily_service import TavilyService
from tools.web_search import WebSearchTool
from tools.webpage_reader import WebpageReaderTool, validate_safe_url


@pytest.mark.parametrize(
    "bad_url,expected_cat",
    [
        ("", ErrorCategory.INVALID_URL),
        ("ftp://example.com/file", ErrorCategory.INVALID_URL),
        ("file:///etc/passwd", ErrorCategory.INVALID_URL),
        ("http://localhost:8000/admin", ErrorCategory.BLOCKED_URL),
        ("http://127.0.0.1/secret", ErrorCategory.BLOCKED_URL),
        ("http://10.0.0.5/internal", ErrorCategory.BLOCKED_URL),
        ("http://192.168.1.10/", ErrorCategory.BLOCKED_URL),
        ("http://169.254.169.254/latest/meta-data/", ErrorCategory.BLOCKED_URL),
        ("http://[::1]/", ErrorCategory.BLOCKED_URL),
        ("https://metadata.google.internal/", ErrorCategory.BLOCKED_URL),
    ],
)
def test_url_validation_blocks_unsafe_targets(bad_url: str, expected_cat: ErrorCategory) -> None:
    is_safe, err = validate_safe_url(bad_url, resolve_dns=False)
    assert is_safe is False
    assert err is not None
    assert err.category == expected_cat


def test_url_validation_blocks_dns_resolving_to_private_ip() -> None:
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.0.10", 443))]
    with patch("tools.webpage_reader.socket.getaddrinfo", return_value=fake_addr_info):
        is_safe, err = validate_safe_url("https://rebind-test.example.com", resolve_dns=True)
    assert is_safe is False
    assert err is not None
    assert err.category == ErrorCategory.BLOCKED_URL


def test_webpage_reader_extracts_clean_text_and_truncates() -> None:
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    html = (
        "<html><head><title>Test Article</title><style>body{color:red;}</style></head>"
        "<body><script>alert(1)</script><h1>Headline</h1><p>Readable body text.</p></body></html>"
    )
    fake_response = SimpleNamespace(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        text=html,
    )
    mock_session = MagicMock()
    mock_session.get.return_value = fake_response

    tool = WebpageReaderTool(timeout_seconds=5, max_chars=30, session=mock_session)
    with patch("tools.webpage_reader.socket.getaddrinfo", return_value=fake_addr_info):
        result = tool.execute(url="https://example.com/article")

    assert result.success is True
    assert result.data["title"] == "Test Article"
    assert "alert(1)" not in result.data["content"]
    assert "color:red" not in result.data["content"]
    assert result.data["truncated"] is True


def test_webpage_reader_handles_unreachable_page() -> None:
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.ConnectionError("DNS resolution failed")

    tool = WebpageReaderTool(timeout_seconds=5, session=mock_session)
    with patch("tools.webpage_reader.socket.getaddrinfo", side_effect=socket.gaierror("not found")):
        result = tool.execute(url="https://nonexistent.invalid/page")

    assert result.success is False
    assert result.error is not None
    assert result.error.category == ErrorCategory.NETWORK_ERROR


def test_webpage_reader_blocks_redirect_to_localhost() -> None:
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    redirect_resp = SimpleNamespace(
        status_code=302,
        headers={"Location": "http://127.0.0.1:8501/"},
        text="",
    )
    mock_session = MagicMock()
    mock_session.get.return_value = redirect_resp

    tool = WebpageReaderTool(timeout_seconds=5, session=mock_session)
    with patch("tools.webpage_reader.socket.getaddrinfo", return_value=fake_addr_info):
        result = tool.execute(url="https://example.com/redirect")

    assert result.success is False
    assert result.error is not None
    assert result.error.category == ErrorCategory.BLOCKED_URL


def test_web_search_parses_tavily_results() -> None:
    cfg = AppConfig(gemini_api_key="AIzaDummyKey123456", tavily_api_key="tvly-DummyKey123456")
    mock_tavily_client = MagicMock()
    mock_tavily_client.search.return_value = {
        "query": "agentic ai",
        "results": [
            {
                "title": "Agentic AI 2026 Overview",
                "url": "https://example.org/agentic-ai",
                "content": "Multi-agent workflows are expanding rapidly.",
                "score": 0.94,
            }
        ],
    }

    service = TavilyService(config=cfg, client=mock_tavily_client, sleep_fn=lambda _: None)
    tool = WebSearchTool(tavily_service=service)
    result = tool.execute(query="agentic ai", max_results=3)

    assert result.success is True
    assert result.data["result_count"] == 1
    item = result.data["results"][0]
    assert item["title"] == "Agentic AI 2026 Overview"
    assert item["url"] == "https://example.org/agentic-ai"
    assert item["score"] == 0.94


def test_web_search_handles_empty_results() -> None:
    cfg = AppConfig(gemini_api_key="AIzaDummyKey123456", tavily_api_key="tvly-DummyKey123456")
    mock_tavily_client = MagicMock()
    mock_tavily_client.search.return_value = {"query": "obscure query", "results": []}

    service = TavilyService(config=cfg, client=mock_tavily_client, sleep_fn=lambda _: None)
    tool = WebSearchTool(tavily_service=service)
    result = tool.execute(query="obscure query")

    assert result.success is False
    assert result.error is not None
    assert result.error.category == ErrorCategory.TOOL_EXECUTION_ERROR


@pytest.mark.parametrize("empty_query", ["", "   ", "\n\t"])
def test_web_search_rejects_empty_and_whitespace_queries(empty_query: str) -> None:
    cfg = AppConfig(gemini_api_key="AIzaDummyKey123456", tavily_api_key="tvly-DummyKey123456")
    mock_tavily_client = MagicMock()
    service = TavilyService(config=cfg, client=mock_tavily_client, sleep_fn=lambda _: None)
    tool = WebSearchTool(tavily_service=service)

    result = tool.execute(query=empty_query)

    assert result.success is False
    assert result.error is not None
    assert result.error.category == ErrorCategory.VALIDATION_ERROR
    mock_tavily_client.search.assert_not_called()
