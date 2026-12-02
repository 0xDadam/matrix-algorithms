import numpy as np
import pytest

from src.matrix_algorithms.lab3.compression import compress


def test_compress_stores_rank_one_matrix_as_one_leaf() -> None:
    column = np.arange(1, 9, dtype=np.float64)
    matrix = np.outer(column, column[::-1])

    tree = compress(matrix, rank=1, delta=1e-10)

    assert tree.is_leaf
    assert np.allclose(tree.reconstruct(), matrix, atol=1e-10)


def test_compress_splits_when_tail_singular_value_equals_tolerance() -> None:
    matrix = np.eye(4, dtype=np.float64)

    tree = compress(matrix, rank=1, delta=1.0)

    assert not tree.is_leaf
    assert np.allclose(tree.reconstruct(), matrix)


@pytest.mark.parametrize(
    ("matrix", "rank", "delta"),
    [
        (np.ones((3, 3)), 1, 0.1),
        (np.ones((4, 4)), 0, 0.1),
        (np.ones((4, 4)), 1, -0.1),
        (np.full((4, 4), np.nan), 1, 0.1),
    ],
)
def test_compress_rejects_invalid_input(
    matrix: np.ndarray,
    rank: int,
    delta: float,
) -> None:
    with pytest.raises(ValueError):
        compress(matrix, rank, delta)
