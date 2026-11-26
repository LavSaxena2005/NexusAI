"""Safe webpage fetching and text extraction tool with SSRF protections."""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, field_validator

from models.schemas import ErrorCategory, StructuredError
from tools.base_tool import BaseTool
from utils.retry import ServiceError

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
}
_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".arpa")
_MAX_REDIRECTS = 5


def _is_unsafe_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if the IP is private, loopback, link-local, reserved, or multicast."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_unsafe_ip(ip_obj.ipv4_mapped)
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_safe_url(url: str, resolve_dns: bool = True) -> tuple[bool, Optional[StructuredError]]:
    """Validate that ``url`` is public HTTP/HTTPS and does not target internal/private networks."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False, StructuredError(
            category=ErrorCategory.INVALID_URL,
            message="URL cannot be empty.",
            retryable=False,
            source="webpage_reader",
        )

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, StructuredError(
            category=ErrorCategory.INVALID_URL,
            message=f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed.",
            retryable=False,
            source="webpage_reader",
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not parsed.netloc or not hostname:
        return False, StructuredError(
            category=ErrorCategory.INVALID_URL,
            message="URL must include a valid hostname.",
            retryable=False,
            source="webpage_reader",
        )

    if hostname in _BLOCKED_HOSTNAMES or any(hostname.endswith(sfx) for sfx in _BLOCKED_SUFFIXES):
        return False, StructuredError(
            category=ErrorCategory.BLOCKED_URL,
            message=f"Access to internal or local hostname '{hostname}' is blocked for security.",
            retryable=False,
            source="webpage_reader",
        )

    # Check literal IP addresses directly.
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_unsafe_ip(ip_literal):
            return False, StructuredError(
                category=ErrorCategory.BLOCKED_URL,
                message=f"Access to private/internal IP address '{hostname}' is blocked.",
                retryable=False,
                source="webpage_reader",
            )
        return True, None

    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            # DNS failure means the host is unreachable; let the request/network layer report NETWORK_ERROR.
            return True, None

        for entry in addr_info:
            sockaddr = entry[4]
            if not sockaddr:
                continue
            resolved_ip_str = sockaddr[0].split("%")[0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_ip_str)
            except ValueError:
                continue
            if _is_unsafe_ip(resolved_ip):
                return False, StructuredError(
                    category=ErrorCategory.BLOCKED_URL,
                    message=(
                        f"Hostname '{hostname}' resolves to blocked internal/private IP "
                        f"'{resolved_ip_str}'."
                    ),
                    retryable=False,
                    source="webpage_reader",
                )

    return True, None


class WebpageReaderInput(BaseModel):
    """Input schema for WebpageReaderTool."""

    url: str = Field(min_length=1, description="Public HTTP or HTTPS URL to fetch and read.")

    @field_validator("url")
    @classmethod
    def _validate_non_empty_url(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("URL cannot be empty.")
        return cleaned


class WebpageReaderTool(BaseTool):
    """Safely fetches public webpages, strips boilerplate HTML, and returns clean text."""

    name = "webpage_reader"
    description = (
        "Fetch a public HTTP/HTTPS webpage and extract readable text content "
        "with SSRF protections and size limits."
    )
    input_schema = WebpageReaderInput

    def __init__(
        self,
        timeout_seconds: int = 12,
        max_chars: int = 8000,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_chars = max_chars
        self._session = session

    def _run(self, validated_input: BaseModel) -> dict[str, Any]:
        assert isinstance(validated_input, WebpageReaderInput)
        current_url = validated_input.url.strip()

        is_safe, err = validate_safe_url(current_url, resolve_dns=True)
        if not is_safe and err is not None:
            raise ServiceError(err)

        requester = self._session or requests
        headers = {
            "User-Agent": "NexusAI-ResearchAgent/1.0 (+https://github.com/nexusai)",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
        }

        response: Optional[requests.Response] = None
        for _ in range(_MAX_REDIRECTS + 1):
            response = requester.get(
                current_url,
                timeout=self.timeout_seconds,
                headers=headers,
                allow_redirects=False,
            )
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    break
                next_url = urljoin(current_url, location)
                safe_redirect, redirect_err = validate_safe_url(next_url, resolve_dns=True)
                if not safe_redirect and redirect_err is not None:
                    raise ServiceError(redirect_err)
                current_url = next_url
                continue
            break

        assert response is not None
        if response.status_code in (301, 302, 303, 307, 308):
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.NETWORK_ERROR,
                    message=f"Too many redirects while fetching '{validated_input.url}'.",
                    retryable=False,
                    source=self.name,
                )
            )

        if response.status_code >= 400:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.NETWORK_ERROR,
                    message=f"HTTP {response.status_code} returned while fetching '{current_url}'.",
                    retryable=response.status_code >= 500,
                    source=self.name,
                )
            )

        content_type = (response.headers.get("Content-Type") or "").lower()
        if content_type and not any(
            allowed in content_type for allowed in ("text/html", "application/xhtml+xml", "text/plain")
        ):
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.TOOL_EXECUTION_ERROR,
                    message=f"Unsupported content type '{content_type}' at '{current_url}'.",
                    retryable=False,
                    source=self.name,
                )
            )

        title, text, truncated = self._extract_text(response.text, self.max_chars)
        return {
            "url": current_url,
            "status_code": response.status_code,
            "title": title or current_url,
            "content": text,
            "char_count": len(text),
            "truncated": truncated,
        }

    @staticmethod
    def _extract_text(html: str, max_chars: int) -> tuple[str, str, bool]:
        """Extract clean readable text and page title from HTML."""
        soup = BeautifulSoup(html or "", "html.parser")
        title = ""
        if soup.title and soup.title.string:
            title = re.sub(r"\s+", " ", soup.title.string).strip()

        for tag in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
            tag.decompose()

        raw_text = soup.get_text(separator="\n")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
        cleaned = "\n".join(line for line in lines if line)

        truncated = len(cleaned) > max_chars
        if truncated:
            cleaned = cleaned[:max_chars].rstrip() + "\n... [truncated]"
        return title, cleaned, truncated
