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
    (("mul", "x", "y"), "(x * y)"),
    (("div", "x", "y"), "(x / y)"),

    # Nested expressions
    (
        ("mul", ("add", "x", "y"), "x"),
        "((x + y) * x)"
    ),
    (
        ("sub", "x", ("sub", "y", "x")),
        "(x - (y - x))"
    ),
    (
        ("div", ("add", "x", "y"), ("sub", "x", "y")),
        "((x + y) / (x - y))"
    ),

    # Nested divisions
    (
        ("div", ("div", "x", "y"), "x"),
        "((x / y) / x)"
    ),
    (
        ("div", "x", ("div", "y", "x")),
        "(x / (y / x))"
    ),
])
def test_to_torch(expression, expected):
    ast = AbstractSyntaxTree(p_leaf=0.3)

    assert ast.to_torch(expression) == expected