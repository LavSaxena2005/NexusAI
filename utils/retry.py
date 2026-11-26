"""Error classification and exponential backoff retry utilities."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Optional, TypeVar

import requests
from pydantic import ValidationError

from models.schemas import ErrorCategory, StructuredError

T = TypeVar("T")

_RETRY_AFTER_MS_RE = re.compile(
    r"(?:retry[-_\s]?after|retry[-_\s]?delay|retry\s+in|please\s+retry\s+in|try\s+again\s+in)"
    r"[\"'\s:=]*\{?\s*(?:seconds\s*:\s*)?(\d+(?:\.\d+)?)\s*ms\b",
    re.IGNORECASE,
)
_RETRY_AFTER_MIN_SEC_RE = re.compile(
    r"(?:retry[-_\s]?after|retry[-_\s]?delay|retry\s+in|please\s+retry\s+in|try\s+again\s+in)"
    r"[\"'\s:=]*(\d+)\s*m\s*(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(
    r"(?:retry[-_\s]?after|retry[-_\s]?delay|retry\s+in|please\s+retry\s+in|try\s+again\s+in)"
    r"[\"'\s:=]*\{?\s*(?:seconds\s*:\s*)?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?\b",
    re.IGNORECASE,
)

FATAL_OR_RATE_LIMIT_CATEGORIES = frozenset(
    {
        ErrorCategory.MISSING_API_KEY,
        ErrorCategory.INVALID_API_KEY,
        ErrorCategory.QUOTA_EXHAUSTED,
        ErrorCategory.RATE_LIMIT,
    }
)


def is_fatal_or_rate_limit_error(exc: Exception) -> bool:
    """Return True if ``exc`` is a ServiceError that must stop further Gemini calls."""
    return (
        isinstance(exc, ServiceError)
        and exc.structured_error.category in FATAL_OR_RATE_LIMIT_CATEGORIES
    )


class ServiceError(Exception):
    """Exception carrying a normalized StructuredError for predictable handling."""

    def __init__(self, structured_error: StructuredError) -> None:
        self.structured_error = structured_error
        super().__init__(structured_error.message)


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Best-effort extraction of an HTTP status code from SDK or requests exceptions."""
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            return status_code
    return None


def _parse_retry_delay_value(raw_value: Any) -> Optional[float]:
    """Parse numeric, duration-string (e.g. '12s', '500ms', '1m30s'), or HTTP-date Retry-After values."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        return max(0.0, float(raw_value))

    text = str(raw_value).strip()
    if not text:
        return None

    ms_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*ms", text, re.IGNORECASE)
    if ms_match:
        return max(0.0, float(ms_match.group(1)) / 1000.0)

    min_sec_match = re.fullmatch(r"(\d+)\s*m\s*(\d+(?:\.\d+)?)\s*s?", text, re.IGNORECASE)
    if min_sec_match:
        return max(0.0, int(min_sec_match.group(1)) * 60.0 + float(min_sec_match.group(2)))

    sec_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?", text, re.IGNORECASE)
    if sec_match:
        return max(0.0, float(sec_match.group(1)))

    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is not None:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    return None


def _extract_retry_after(exc: Exception) -> Optional[float]:
    """Extract Retry-After delay (in seconds) from HTTP headers, structured details, or messages."""
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None)
        if headers:
            raw_header = headers.get("Retry-After") or headers.get("retry-after")
            parsed_header = _parse_retry_delay_value(raw_header)
            if parsed_header is not None:
                return parsed_header

    for attr in ("retry_after", "retry_after_seconds", "retry_delay"):
        parsed_attr = _parse_retry_delay_value(getattr(exc, attr, None))
        if parsed_attr is not None:
            return parsed_attr

    candidates: list[str] = [str(exc)]
    for attr in ("message", "details", "response_json"):
        extra = getattr(exc, attr, None)
        if extra is not None:
            if isinstance(extra, (dict, list)):
                candidates.append(json.dumps(extra, default=str))
            else:
                candidates.append(str(extra))

    for text in candidates:
        if not text:
            continue
        min_sec_match = _RETRY_AFTER_MIN_SEC_RE.search(text)
        if min_sec_match:
            try:
                return max(0.0, int(min_sec_match.group(1)) * 60.0 + float(min_sec_match.group(2)))
            except ValueError:
                pass
        ms_match = _RETRY_AFTER_MS_RE.search(text)
        if ms_match:
            try:
                return max(0.0, float(ms_match.group(1)) / 1000.0)
            except ValueError:
                pass
        match = _RETRY_AFTER_RE.search(text)
        if match:
            try:
                return max(0.0, float(match.group(1)))
            except ValueError:
                pass
    return None


def classify_error(exc: Exception, source: str = "") -> StructuredError:
    """Map an arbitrary exception into a normalized, user-safe StructuredError."""
    if isinstance(exc, ServiceError):
        return exc.structured_error

    raw_msg = str(exc) or exc.__class__.__name__
    lowered = raw_msg.lower()
    status_code = _extract_status_code(exc)
    retry_after = _extract_retry_after(exc)

    if isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return StructuredError(
            category=ErrorCategory.MALFORMED_RESPONSE,
            message="Received a malformed or schema-invalid structured response from the model.",
            retryable=True,
            source=source,
            details=raw_msg,
        )

    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return StructuredError(
            category=ErrorCategory.TIMEOUT,
            message=f"Request timed out while contacting {source or 'external service'}.",
            retryable=True,
            source=source,
            details=raw_msg,
        )

    if isinstance(exc, requests.ConnectionError):
        return StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message=f"Network connection error while contacting {source or 'external service'}.",
            retryable=True,
            source=source,
            details=raw_msg,
        )

    if (
        status_code in (401, 403)
        or "api_key_invalid" in lowered
        or "invalid api key" in lowered
        or "invalid_api_key" in lowered
        or "api key not valid" in lowered
        or "unauthorized" in lowered
    ):
        return StructuredError(
            category=ErrorCategory.INVALID_API_KEY,
            message=(
                f"Authentication failed for {source or 'service'}: the configured API key "
                "appears invalid or lacks permission. Please verify your .env credentials."
            ),
            retryable=False,
            source=source,
            details=raw_msg,
        )

    # Distinguish hard quota exhaustion from transient per-minute rate limits.
    if (
        "quota" in lowered
        and ("exceeded" in lowered or "exhausted" in lowered or "billing" in lowered)
        and retry_after is None
        and "per minute" not in lowered
        and "rate limit" not in lowered
    ):
        return StructuredError(
            category=ErrorCategory.QUOTA_EXHAUSTED,
            message=(
                f"API quota exhausted for {source or 'service'}. "
                "Stopping safely without fabricating results; please check billing or quota limits."
            ),
            retryable=False,
            source=source,
            details=raw_msg,
        )

    if status_code == 429 or "429" in lowered or "rate limit" in lowered or "too many requests" in lowered or "resource_exhausted" in lowered:
        return StructuredError(
            category=ErrorCategory.RATE_LIMIT,
            message=(
                f"Rate limit reached for {source or 'service'}."
                + (f" Server requested retry after {retry_after:.1f}s." if retry_after is not None else "")
            ),
            retryable=True,
            retry_after_seconds=retry_after,
            source=source,
            details=raw_msg,
        )

    if (status_code is not None and 500 <= status_code < 600) or any(
        code in lowered for code in ("500", "502", "503", "504", "internal server error", "service unavailable", "bad gateway")
    ):
        return StructuredError(
            category=ErrorCategory.SERVER_ERROR,
            message=f"Temporary server error from {source or 'service'} (HTTP {status_code or '5xx'}).",
            retryable=True,
            retry_after_seconds=retry_after,
            source=source,
            details=raw_msg,
        )

    if "timeout" in lowered or "timed out" in lowered:
        return StructuredError(
            category=ErrorCategory.TIMEOUT,
            message=f"Operation timed out in {source or 'service'}.",
            retryable=True,
            source=source,
            details=raw_msg,
        )

    if "connection" in lowered or "dns" in lowered or "name resolution" in lowered:
        return StructuredError(
            category=ErrorCategory.NETWORK_ERROR,
            message=f"Network error in {source or 'service'}: {raw_msg}",
            retryable=True,
            source=source,
            details=raw_msg,
        )

    return StructuredError(
        category=ErrorCategory.UNKNOWN,
        message=f"Unexpected error in {source or 'service'}: {raw_msg}",
        retryable=False,
        source=source,
        details=raw_msg,
    )


def retry_with_backoff(
    func: Callable[[], T],
    *,
    source: str = "",
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_retry_wait: float = 15.0,
    jitter: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    logger: Optional[logging.Logger] = None,
) -> T:
    """Execute ``func`` with exponential backoff for retryable errors.

    - Retries at most ``max_attempts`` times total (default 3).
    - Never retries permanent errors (invalid API key, quota exhaustion, validation).
    - Respects server-provided ``retry_after_seconds`` when present; if the required
      wait exceeds ``max_retry_wait``, fails immediately with a clear retry-later message.
    """
    attempts = max(1, max_attempts)
    last_error: Optional[StructuredError] = None

    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - intentionally classified via classify_error
            structured = classify_error(exc, source=source)
            last_error = structured

            if not structured.retryable:
                if logger:
                    logger.error(
                        "Non-retryable error in %s [%s]: %s",
                        source or "operation",
                        structured.category.value,
                        structured.message,
                    )
                raise ServiceError(structured) from exc

            if structured.retry_after_seconds is not None and structured.retry_after_seconds > max_retry_wait:
                exceeded = StructuredError(
                    category=structured.category,
                    message=(
                        f"{source or 'Service'} requested a retry delay of "
                        f"{structured.retry_after_seconds:.1f}s, which exceeds the configured "
                        f"limit of {max_retry_wait:.1f}s. Please retry again later."
                    ),
                    retryable=False,
                    retry_after_seconds=structured.retry_after_seconds,
                    source=source,
                    details=structured.details,
                )
                if logger:
                    logger.warning("Aborting retries for %s: %s", source, exceeded.message)
                raise ServiceError(exceeded) from exc

            if attempt >= attempts:
                exhausted = StructuredError(
                    category=structured.category,
                    message=f"{structured.message} (failed after {attempts} attempts).",
                    retryable=False,
                    retry_after_seconds=structured.retry_after_seconds,
                    source=source,
                    details=structured.details,
                )
                if logger:
                    logger.error("Retries exhausted for %s: %s", source, exhausted.message)
                raise ServiceError(exhausted) from exc

            computed_delay = base_delay * (2 ** (attempt - 1))
            if jitter:
                computed_delay += random.uniform(0.0, 0.25 * base_delay)
            if structured.retry_after_seconds is not None:
                wait_seconds = max(computed_delay, structured.retry_after_seconds)
            else:
                wait_seconds = computed_delay
            wait_seconds = min(wait_seconds, max_retry_wait)

            if logger:
                logger.warning(
                    "Transient failure in %s (attempt %d/%d, %s). Retrying in %.2fs.",
                    source or "operation",
                    attempt,
                    attempts,
                    structured.category.value,
                    wait_seconds,
                )
            sleep_fn(wait_seconds)

    # Defensive fallback; loop above either returns or raises.
    assert last_error is not None
    raise ServiceError(last_error)
