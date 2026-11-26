
"""Safe AST-based mathematical expression evaluator tool (never uses eval())."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from models.schemas import ErrorCategory, StructuredError
from tools.base_tool import BaseTool
from utils.retry import ServiceError


_PERCENT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\([^()]+\)|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_STANDALONE_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}

_MAX_EXPONENT = 100.0
_MAX_BASE_FOR_POW = 1e9
_MAX_EXPRESSION_LENGTH = 300


def _normalize_percentages(expression: str) -> str:
    """Convert percentage syntax into decimal arithmetic."""

    normalized = expression.strip()

    while True:
        updated = _PERCENT_OF_RE.sub(
            lambda m: f"(({m.group(1)} / 100.0) * ({m.group(2)}))",
            normalized,
        )

        if updated == normalized:
            break

        normalized = updated

    normalized = _STANDALONE_PERCENT_RE.sub(
        lambda m: f"({m.group(1)} / 100.0)",
        normalized,
    )

    return normalized


def safe_calculate(expression: str) -> float:
    """Safely evaluate an arithmetic expression using Python AST."""

    if not isinstance(expression, str) or not expression.strip():
        raise ServiceError(
            StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message="Calculator expression cannot be empty.",
                retryable=False,
                source="calculator",
            )
        )

    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ServiceError(
            StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message=f"Expression exceeds maximum length of {_MAX_EXPRESSION_LENGTH} characters.",
                retryable=False,
                source="calculator",
            )
        )

    cleaned = re.sub(
        r"(?<=\d),(?=\d)",
        "",
        expression.replace("$", ""),
    ).strip()

    normalized = _normalize_percentages(cleaned)

    try:
        tree = ast.parse(normalized, mode="eval")

    except SyntaxError as exc:
        raise ServiceError(
            StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message=f"Invalid mathematical syntax in '{expression}': {exc.msg}.",
                retryable=False,
                source="calculator",
            )
        ) from exc

    try:
        result = _eval_ast_node(tree)

    except ZeroDivisionError as exc:
        raise ServiceError(
            StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message="Division by zero is not allowed.",
                retryable=False,
                source="calculator",
            )
        ) from exc

    except (OverflowError, ValueError) as exc:
        raise ServiceError(
            StructuredError(
                category=ErrorCategory.VALIDATION_ERROR,
                message=f"Mathematical evaluation error: {exc}",
                retryable=False,
                source="calculator",
            )
        ) from exc

    return round(float(result), 6)


def _eval_ast_node(node: ast.AST) -> float:
    """Recursively evaluate strictly whitelisted AST nodes."""

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message="Only numeric constants are permitted.",
                    retryable=False,
                    source="calculator",
                )
            )

        return float(node.value)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))

        if op_fn is None:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=f"Unsupported unary operator: {type(node.op).__name__}",
                    retryable=False,
                    source="calculator",
                )
            )

        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))

        if op_fn is None:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=f"Unsupported binary operator: {type(node.op).__name__}",
                    retryable=False,
                    source="calculator",
                )
            )

        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)

        if isinstance(node.op, ast.Pow):
            if (
                abs(right) > _MAX_EXPONENT
                or abs(left) > _MAX_BASE_FOR_POW
            ):
                raise ServiceError(
                    StructuredError(
                        category=ErrorCategory.VALIDATION_ERROR,
                        message="Exponentiation operands exceed safe limits.",
                        retryable=False,
                        source="calculator",
                    )
                )

        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if right == 0:
                raise ZeroDivisionError("division by zero")

        return float(op_fn(left, right))

    if isinstance(node, ast.Call):

        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _SAFE_FUNCS
            or node.keywords
        ):
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message="Unsafe or unsupported function call.",
                    retryable=False,
                    source="calculator",
                )
            )

        function_name = node.func.id

        args = [
            _eval_ast_node(arg)
            for arg in node.args
        ]

        if not args:
            raise ServiceError(
                StructuredError(
                    category=ErrorCategory.VALIDATION_ERROR,
                    message=f"Function '{function_name}' requires at least one argument.",
                    retryable=False,
                    source="calculator",
                )
            )

        # FIX: Python round() requires its second argument to be an integer.
        # AST evaluation converts numeric constants to floats, so convert
        # the precision argument safely before calling round().
        if function_name == "round":

            if len(args) > 2:
                raise ServiceError(
                    StructuredError(
                        category=ErrorCategory.VALIDATION_ERROR,
                        message="round() accepts one or two arguments.",
                        retryable=False,
                        source="calculator",
                    )
                )

            if len(args) == 2:
                precision = args[1]

                if not precision.is_integer():
                    raise ServiceError(
                        StructuredError(
                            category=ErrorCategory.VALIDATION_ERROR,
                            message="round() precision must be an integer.",
                            retryable=False,
                            source="calculator",
                        )
                    )

                return float(round(args[0], int(precision)))

            return float(round(args[0]))

        return float(_SAFE_FUNCS[function_name](*args))

    raise ServiceError(
        StructuredError(
            category=ErrorCategory.VALIDATION_ERROR,
            message=f"Unsafe or unsupported expression element: {type(node).__name__}",
            retryable=False,
            source="calculator",
        )
    )


class CalculatorInput(BaseModel):
    """Input schema for CalculatorTool."""

    expression: str = Field(
        min_length=1,
        description="Safe arithmetic or percentage expression.",
    )


class CalculatorTool(BaseTool):
    """Safe arithmetic and percentage calculator using AST parsing."""

    name = "calculator"

    description = (
        "Safely evaluate arithmetic expressions (+, -, *, /, //, %, **), "
        "percentages (e.g. '15% of 200' or '100 * 20%'), "
        "and basic math functions (abs, round, min, max, sqrt)."
    )

    input_schema = CalculatorInput

    def _run(self, validated_input: BaseModel) -> dict[str, Any]:
        assert isinstance(validated_input, CalculatorInput)

        value = safe_calculate(validated_input.expression)

        return {
            "expression": validated_input.expression,
            "result": value,
        }
