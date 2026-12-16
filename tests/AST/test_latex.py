# usage: python -m pytest -v

import pytest
from Math2Torch.AST import AbstractSyntaxTree


@pytest.mark.parametrize("expression, expected", [
    # Leaf nodes
    ("x", "x"),
    ("y", "y"),

    # Individual operators
    (("add", "x", "y"), "(x + y)"),
    (("sub", "x", "y"), "(x - y)"),
    (("mul", "x", "y"), r"(x \cdot y)"),
    (("div", "x", "y"), r"\frac{x}{y}"),

    # Nested expressions
    (
        ("mul", ("add", "x", "y"), "x"),
        r"((x + y) \cdot x)"
    ),
    (
        ("sub", "x", ("sub", "y", "x")),
        "(x - (y - x))"
    ),
    (
        ("div", ("add", "x", "y"), ("sub", "x", "y")),
        r"\frac{(x + y)}{(x - y)}"
    ),

    # Nested fractions
    (
        ("div", ("div", "x", "y"), "x"),
        r"\frac{\frac{x}{y}}{x}"
    ),
    (
        ("div", "x", ("div", "y", "x")),
        r"\frac{x}{\frac{y}{x}}"
    ),
])


def test_to_latex(expression, expected):
    ast = AbstractSyntaxTree(p_leaf=0.3)

    assert ast.to_latex(expression) == expected