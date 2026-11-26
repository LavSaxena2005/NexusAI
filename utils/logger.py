"""Centralized logging with automatic secret redaction for NexusAI."""

from __future__ import annotations

import logging
import re
from typing import Iterable, Optional

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{10,}"),
    re.compile(r"(?i)(api[_-]?key|bearer|token)\s*[:=]\s*['\"]?([A-Za-z0-9\-_.]{12,})['\"]?"),
)


def redact_secrets(text: str, extra_secrets: Optional[Iterable[str]] = None) -> str:
    """Mask known secret values and API key patterns inside log strings."""
    if not text:
        return text

    sanitized = text
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret.strip()) >= 6:
                sanitized = sanitized.replace(secret.strip(), "[REDACTED]")

    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == 2:
            sanitized = pattern.sub(lambda m: f"{m.group(1)}=[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)

    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips potential API keys before emitting log records."""

    def __init__(self, secrets: Optional[Iterable[str]] = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secrets or []) if s and len(s.strip()) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(str(v), self._secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, self._secrets) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def get_logger(
    name: str = "nexusai",
    level: str = "INFO",
    secrets: Optional[Iterable[str]] = None,
) -> logging.Logger:
    """Configure and return a NexusAI logger with secret redaction enabled."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # Refresh redaction filter so dynamically loaded secrets are always masked.
    logger.filters = [f for f in logger.filters if not isinstance(f, SecretRedactingFilter)]
    logger.addFilter(SecretRedactingFilter(secrets=secrets))
    logger.propagate = False
    return logger
