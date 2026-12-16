# usage: python -m pytest -v

import random
import pytest
from Math2Torch.AST import AbstractSyntaxTree

def get_depth(expr):
    if isinstance(expr, str):
        return 0

    _, left, right = expr

    return 1 + max(get_depth(left), get_depth(right))


def is_valid(expr, ast):
    if isinstance(expr, str):
        return expr in ast.variables
    
    if not isinstance(expr, tuple) or len(expr) != 3:
        return False


    operator, left, right = expr

    return (
        operator in ast.operators and
        is_valid(left, ast) and
        is_valid(right, ast)
    )

def count_nodes(expr):
    if isinstance(expr, str):
        return 1
    
    _, left, right = expr

    return 1 + count_nodes(left) + count_nodes(right)


# Test Suite

def test_zero_depth():
    """Generate 0-depth trees, consisting only of one variable"""
    ast = AbstractSyntaxTree(p_leaf=0.2)

    for _ in range(1_000):
        expr = ast.generate_expression(max_depth=0)
        assert expr in ast.variables


def test_always_leaf():
    """100% leaf probability, generating an AST with only one variable"""
    ast = AbstractSyntaxTree(p_leaf=1.0)

    for _ in range(1_000):
        expr = ast.generate_expression(max_depth=5)
        assert expr in ast.variables


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_full_tree(depth):
    """Generate full trees and verify depth and number of nodes in tree"""
    ast = AbstractSyntaxTree(p_leaf=0.0)

    expr = ast.generate_expression(max_depth=depth)

    assert get_depth(expr) == depth
    assert count_nodes(expr) == 2 ** (depth + 1) - 1



@pytest.mark.parametrize("depth", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("p_leaf", [0.0, 0.3, 0.5, 1.0])
def test_max_depth(depth, p_leaf):
    """Generate full tree with leaf probability and verify depth"""
    ast = AbstractSyntaxTree(p_leaf=p_leaf)

    for _ in range(1_000):
        expr = ast.generate_expression(max_depth=depth)

        assert get_depth(expr) <= depth


@pytest.mark.parametrize("p_leaf", [0.0, 0.3, 0.5, 1.0])
def test_valid_expression(p_leaf):
    """Verify full trees"""
    ast = AbstractSyntaxTree(p_leaf=p_leaf)

    for _ in range(1_000):
        expr = ast.generate_expression(max_depth=5)

        assert is_valid(expr, ast)


def test_reproducibility():
    """Seed trees to verify reproducability"""
    ast = AbstractSyntaxTree(p_leaf=0.3)

    random.seed(42)
    first = ast.generate_expression(max_depth=5)

    random.seed(42)
    second = ast.generate_expression(max_depth=5)

    assert first == second


def test_diversity():
    """Test diversity by verifying that one tree is not generated more than 10x (each)"""
    ast = AbstractSyntaxTree(p_leaf=0.3)

    random.seed(42)

    expressions = {
        ast.generate_expression(max_depth=4)
        for _ in range(10_000)
    }

    assert len(expressions) > 1000


def test_unbalanced_trees():
    """Test unbalanced trees""" # TODO better explanation
    ast = AbstractSyntaxTree(p_leaf=0.3)

    random.seed(42)

    expressions = [
        ast.generate_expression(max_depth=4)
        for _ in range(1_000)
    ]

    assert any(
        isinstance(expr, tuple)
        and get_depth(expr[1]) != get_depth(expr[2])
        for expr in expressions
    )


@pytest.mark.parametrize("p_leaf", [-0.1, 1.1])
def test_invalid_probability(p_leaf):
    """Try to generate tree with invalid leaf probability (not in [0, 1])"""
    with pytest.raises(AssertionError):
        AbstractSyntaxTree(p_leaf=p_leaf)