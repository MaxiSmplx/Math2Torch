# usage: python -m pytest tests/test_dataset_generator.py -v

import pytest
import pandas as pd

from Math2Torch.AST import AbstractSyntaxTree
from Math2Torch.DatasetGenerator import DatasetGenerator


@pytest.fixture
def generator():
    return DatasetGenerator(
        ast=AbstractSyntaxTree(p_leaf=0.2),
        random_seed=42
    )


@pytest.mark.parametrize("num_samples", [1, 10, 100, 1000, 10_000])
def test_dataset_size(generator, num_samples):
    dataset = generator.generate_dataset(
        num_samples=num_samples,
        max_depth=3
    )

    assert len(dataset) == num_samples


def test_unique_expressions(generator):
    dataset = generator.generate_dataset(
        num_samples=1000,
        max_depth=3
    )

    assert len(dataset) == len(set(dataset))


@pytest.mark.parametrize("max_depth", [0, 1, 2, 3, 4])
def test_max_depth(generator, max_depth):
    dataset = generator.generate_dataset(
        num_samples=2,
        max_depth=max_depth
    )

    assert all(
        generator.ast.get_depth(expr) <= max_depth
        for expr in dataset
    )


def test_depth_range(generator):
    dataset = generator.generate_dataset(
        num_samples=1000,
        max_depth=range(1, 4)
    )

    assert all(
        generator.ast.get_depth(expr) <= 3
        for expr in dataset
    )


def test_reproducibility(generator):
    first = generator.generate_dataset(
        num_samples=1000,
        max_depth=3
    )

    second = generator.generate_dataset(
        num_samples=1000,
        max_depth=3
    )

    assert set(first) == set(second)


def test_different_seeds():
    first = DatasetGenerator(random_seed=42)
    second = DatasetGenerator(random_seed=43)

    dataset_1 = first.generate_dataset(1000, 3)
    dataset_2 = second.generate_dataset(1000, 3)

    assert set(dataset_1) != set(dataset_2)


def test_empty_dataset(generator):
    dataset = generator.generate_dataset(
        num_samples=0,
        max_depth=3
    )

    assert len(dataset) == 0



def test_impossible_dataset_size():
    generator = DatasetGenerator()

    # At depth zero, only x and y are possible.
    with pytest.raises(RuntimeError):
        generator.generate_dataset(
            num_samples=3,
            max_depth=0
        )


def test_custom_ast():
    ast = AbstractSyntaxTree(p_leaf=1.0)
    generator = DatasetGenerator(ast=ast)

    dataset = generator.generate_dataset(
        num_samples=2,
        max_depth=3
    )

    assert set(dataset) == {"x", "y"}


EXPECTED_COLUMNS = [
    "ast",
    "latex",
    "torch",
    "depth",
    "num_operators"
]


def test_render_return_type(generator):
    dataset = generator.generate_dataset(100, 3)
    df = generator.render_dataset(dataset)

    assert isinstance(df, pd.DataFrame)


def test_render_columns(generator):
    dataset = generator.generate_dataset(100, 3)
    df = generator.render_dataset(dataset)

    assert list(df.columns) == EXPECTED_COLUMNS


def test_render_size(generator):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert len(df) == len(dataset)


def test_render_preserves_expressions(generator):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert set(df["ast"]) == set(dataset)


def test_no_missing_values(generator):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert not df.isna().any().any()


@pytest.mark.parametrize("column", ["ast", "latex", "torch"])
def test_unique_columns(generator, column):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert df[column].is_unique


def test_render_empty_dataset(generator):
    df = generator.render_dataset(set())

    assert df.empty
    assert list(df.columns) == EXPECTED_COLUMNS


def test_render_default_dataset(generator):
    df = generator.render_dataset()

    assert len(df) == 10_000


def test_render_metadata_types(generator):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert pd.api.types.is_integer_dtype(df["depth"])
    assert pd.api.types.is_integer_dtype(df["num_operators"])


def test_render_metadata_values(generator):
    dataset = generator.generate_dataset(1000, 3)
    df = generator.render_dataset(dataset)

    assert (df["depth"] >= 0).all()
    assert (df["num_operators"] >= 0).all()

    assert (
        df["num_operators"] >= df["depth"]
    ).all()

    assert (
        df["num_operators"] <= 2 ** df["depth"] - 1
    ).all()