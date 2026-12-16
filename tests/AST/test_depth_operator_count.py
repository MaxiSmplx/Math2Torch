# usage: python -m pytest -v

import pytest
from Math2Torch.AST import AbstractSyntaxTree


@pytest.mark.parametrize("expression, depth, operator_count", [
    ("x", 0, 0),
    ("y", 0, 0),
    (("add", "x", "y"), 1, 1),
    (("mul", ("add", "x", "y"), "x"), 2, 2),
    (
        ("div", ("add", "x", "y"), ("sub", "x", "y")),
        2, 3
    ),
    (
        ("add", "x", ("mul", "y", ("sub", "x", "y"))),
        3, 3
    ),
])
def test_expression_metadata(expression, depth, operator_count):
    ast = AbstractSyntaxTree(p_leaf=0.3)

    assert ast.get_depth(expression) == depth
    assert ast.get_operator_count(expression) == operator_count