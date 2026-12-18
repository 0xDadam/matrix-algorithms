from __future__ import annotations

import numpy as np

from matrix_algorithms.lab3.compression import create_tree
from matrix_algorithms.lab4.grid3d import generate_3d_grid_matrix
from matrix_algorithms.lab4.hmatrix_algebra import (
    matrix_matrix_add,
    matrix_matrix_mult,
    matrix_vector_mult,
)


def test_3d_grid_matrix_structure() -> None:
    mat = generate_3d_grid_matrix(k=2, seed=7)
    assert mat.shape == (64, 64)
    assert np.count_nonzero(mat[0]) == 4
    assert np.count_nonzero(mat[21]) == 7


def test_matvec_matches_dense() -> None:
    mat = generate_3d_grid_matrix(k=2, seed=11)
    tree = create_tree(mat, rank=4, delta=1e-10)
    x = np.linspace(-1.0, 2.0, mat.shape[0])

    expected = mat @ x
    actual = matrix_vector_mult(tree, x)
    assert np.allclose(actual, expected, atol=1e-10)


def test_mixed_leaf_and_subdivided_add_and_mult() -> None:
    rng = np.random.default_rng(123)
    u = rng.standard_normal((16, 1))
    v = rng.standard_normal((1, 16))
    mat_a = u @ v

    mat_b = np.diag(np.arange(1, 17, dtype=np.float64))

    tree_a = create_tree(mat_a, rank=2, delta=1e-12)
    tree_b = create_tree(mat_b, rank=2, delta=1e-12)
    assert tree_a.is_leaf and not tree_b.is_leaf

    sum_ab = matrix_matrix_add(tree_a, tree_b, rank=16, delta=1e-12)
    sum_ba = matrix_matrix_add(tree_b, tree_a, rank=16, delta=1e-12)
    assert np.allclose(sum_ab.reconstruct(), mat_a + mat_b, atol=1e-10)
    assert np.allclose(sum_ba.reconstruct(), mat_b + mat_a, atol=1e-10)

    prod_ab = matrix_matrix_mult(tree_a, tree_b, rank=16, delta=1e-12)
    prod_ba = matrix_matrix_mult(tree_b, tree_a, rank=16, delta=1e-12)
    assert np.allclose(prod_ab.reconstruct(), mat_a @ mat_b, atol=1e-10)
    assert np.allclose(prod_ba.reconstruct(), mat_b @ mat_a, atol=1e-10)


def test_grid_matrix_self_multiplication() -> None:
    mat = generate_3d_grid_matrix(k=2, seed=5)
    tree = create_tree(mat, rank=8, delta=1e-10)
    tree_sq = matrix_matrix_mult(tree, tree, rank=8, delta=1e-10)

    expected = mat @ mat
    actual = tree_sq.reconstruct()
    assert np.sum((expected - actual) ** 2) < 1e-18