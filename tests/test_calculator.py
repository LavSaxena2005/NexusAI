"""Unit tests for the safe AST-based CalculatorTool."""

from __future__ import annotations

import pytest

from models.schemas import ErrorCategory
from tools.calculator import CalculatorTool


@pytest.fixture
def calc() -> CalculatorTool:
    return CalculatorTool()


def test_basic_arithmetic_operations(calc: CalculatorTool) -> None:
    assert calc.execute(expression="12 + 8").data["result"] == 20.0
    assert calc.execute(expression="50 - 17.5").data["result"] == 32.5
    assert calc.execute(expression="6 * 7").data["result"] == 42.0
    assert calc.execute(expression="15 / 4").data["result"] == 3.75
    assert calc.execute(expression="(10 + 5) * 2 - 4 / 2").data["result"] == 28.0


def test_percentage_calculations(calc: CalculatorTool) -> None:
    res1 = calc.execute(expression="15% of 200")
    assert res1.success is True
    assert res1.data["result"] == 30.0

    res2 = calc.execute(expression="250 * 20%")
    assert res2.success is True
    assert res2.data["result"] == 50.0

    res3 = calc.execute(expression="$1,200 + 10% of 1,200")
    assert res3.success is True
    assert res3.data["result"] == 1320.0


def test_whitelisted_math_functions(calc: CalculatorTool) -> None:
    assert calc.execute(expression="sqrt(81) + round(3.14159, 2)").data["result"] == 12.14
    assert calc.execute(expression="max(10, 25, 18) - min(3, 7)").data["result"] == 22.0


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('echo hacked')",
        "eval('1 + 1')",
        "open('secret.txt').read()",
        "[x for x in range(10)]",
        "(lambda x: x + 1)(5)",
        "10 ** 1000",
        "True + 1",
        "1 / 0",
        "2 + * 3",
        "   ",
    ],
)
def test_rejects_unsafe_and_invalid_expressions(calc: CalculatorTool, unsafe_expr: str) -> None:
    res = calc.execute(expression=unsafe_expr)
    assert res.success is False
    assert res.error is not None
    assert res.error.category == ErrorCategory.VALIDATION_ERROR
