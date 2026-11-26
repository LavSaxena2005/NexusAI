"""Application configuration and credential validation for NexusAI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

_PLACEHOLDER_MARKERS = (
    "your_gemini_api_key_here",
    "your_tavily_api_key_here",
    "changeme",
    "replace_me",
)


def _is_present_secret(value: Optional[str]) -> bool:
    """Return True if a secret value is non-empty and not a known placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_MARKERS


class ConfigValidationResult(BaseModel):
    """Structured result of validating required API credentials."""

    is_valid: bool
    missing_keys: list[str] = Field(default_factory=list)
    gemini_configured: bool = False
    tavily_configured: bool = False
    message: str = ""


class AppConfig(BaseModel):
    """Central configuration for NexusAI loaded from environment variables."""

    gemini_api_key: Optional[str] = Field(default=None, repr=False)
    gemini_model: str = "gemini-2.5-flash"
    tavily_api_key: Optional[str] = Field(default=None, repr=False)
    request_timeout_seconds: int = Field(default=30, ge=5, le=120)
    webpage_timeout_seconds: int = Field(default=12, ge=3, le=60)
    max_retries: int = Field(default=3, ge=1, le=5)
    base_retry_delay_seconds: float = Field(default=1.0, ge=0.1, le=10.0)
    max_retry_wait_seconds: float = Field(default=15.0, ge=1.0, le=60.0)
    max_additional_iterations: int = Field(default=2, ge=0, le=5)
    max_webpage_chars: int = Field(default=8000, ge=500, le=50000)
    outputs_dir: Path = Path("outputs")
    log_level: str = "INFO"

    def validate_credentials(self) -> ConfigValidationResult:
        """Validate that required API credentials are configured without exposing values."""
        gemini_ok = _is_present_secret(self.gemini_api_key)
        tavily_ok = _is_present_secret(self.tavily_api_key)

        missing: list[str] = []
        if not gemini_ok:
            missing.append("GEMINI_API_KEY")
        if not tavily_ok:
            missing.append("TAVILY_API_KEY")

        if missing:
            missing_list = ", ".join(missing)
            msg = (
                f"Missing required API credential(s): {missing_list}. "
                "Create a .env file from .env.example and set valid keys before running the agent."
            )
            return ConfigValidationResult(
                is_valid=False,
                missing_keys=missing,
                gemini_configured=gemini_ok,
                tavily_configured=tavily_ok,
                message=msg,
            )

        return ConfigValidationResult(
            is_valid=True,
            missing_keys=[],
            gemini_configured=True,
            tavily_configured=True,
            message="All required API credentials are configured.",
        )

    def get_public_status(self) -> dict[str, object]:
        """Return safe configuration metadata for UI/logging with zero secret exposure."""
        validation = self.validate_credentials()
        return {
            "gemini_configured": validation.gemini_configured,
            "tavily_configured": validation.tavily_configured,
            "gemini_model": self.gemini_model,
            "max_retries": self.max_retries,
            "max_additional_iterations": self.max_additional_iterations,
            "request_timeout_seconds": self.request_timeout_seconds,
            "outputs_dir": str(self.outputs_dir),
            "is_ready": validation.is_valid,
            "validation_message": validation.message,
        }


def load_config(env_path: Optional[Path] = None, override_env: bool = False) -> AppConfig:
    """Load environment variables from .env (if present) and build an AppConfig."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=override_env)
    else:
        load_dotenv(override=override_env)

    def _clean_env(name: str) -> Optional[str]:
        val = os.getenv(name)
        return val.strip() if val and val.strip() else None

    return AppConfig(
        gemini_api_key=_clean_env("GEMINI_API_KEY"),
        gemini_model=_clean_env("GEMINI_MODEL") or "gemini-2.5-flash",
        tavily_api_key=_clean_env("TAVILY_API_KEY"),
        request_timeout_seconds=int(os.getenv("NEXUS_REQUEST_TIMEOUT", "30")),
        webpage_timeout_seconds=int(os.getenv("NEXUS_WEBPAGE_TIMEOUT", "12")),
        max_retries=int(os.getenv("NEXUS_MAX_RETRIES", "3")),
        base_retry_delay_seconds=float(os.getenv("NEXUS_BASE_RETRY_DELAY", "1.0")),
        max_retry_wait_seconds=float(os.getenv("NEXUS_MAX_RETRY_WAIT", "15.0")),
        max_additional_iterations=int(os.getenv("NEXUS_MAX_ADDITIONAL_ITERATIONS", "2")),
        max_webpage_chars=int(os.getenv("NEXUS_MAX_WEBPAGE_CHARS", "8000")),
        outputs_dir=Path(os.getenv("NEXUS_OUTPUTS_DIR", "outputs")),
        log_level=_clean_env("NEXUS_LOG_LEVEL") or "INFO",
    )
