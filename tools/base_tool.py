
"""Common abstract base interface for all NexusAI tools."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Type

from pydantic import BaseModel, ValidationError

from models.schemas import ErrorCategory, StructuredError, ToolResult
from utils.retry import ServiceError, classify_error


class BaseTool(ABC):
    """Base class for all NexusAI tools.

    Provides:
    - Input validation using Pydantic
    - Execution time measurement
    - Structured error handling
    - Consistent ToolResult output
    """

    name: str
    description: str
    input_schema: Type[BaseModel]

    def execute(self, **kwargs: Any) -> ToolResult:
        """Validate inputs, execute the tool, and return a structured result."""

        started = time.perf_counter()

        # Step 1: Validate input
        try:
            validated_input = self.input_schema.model_validate(kwargs)

        except ValidationError as exc:
            elapsed = time.perf_counter() - started

            return ToolResult(
                tool_name=self.name,
                success=False,
                error=StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=f"Invalid input for tool '{self.name}': {exc}",
                    retryable=False,
                    source=self.name,
                ),
                execution_time_seconds=elapsed,
            )

        # Step 2: Execute tool
        try:
            result_data = self._run(validated_input)

            elapsed = time.perf_counter() - started

            return ToolResult(
                tool_name=self.name,
                success=True,
                data=result_data,
                execution_time_seconds=elapsed,
            )

        # Step 3: Handle known service errors
        except ServiceError as exc:
            elapsed = time.perf_counter() - started

            return ToolResult(
                tool_name=self.name,
                success=False,
                error=exc.structured_error,
                execution_time_seconds=elapsed,
            )

        # Step 4: Handle unexpected errors
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - started

            return ToolResult(
                tool_name=self.name,
                success=False,
                error=classify_error(
                    exc,
                    source=self.name,
                ),
                execution_time_seconds=elapsed,
            )

    @abstractmethod
    def _run(self, validated_input: BaseModel) -> dict[str, Any]:
        """Execute tool-specific logic using validated Pydantic input."""
        raise NotImplementedError
