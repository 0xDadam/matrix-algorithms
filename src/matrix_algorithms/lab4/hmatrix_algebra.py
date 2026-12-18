from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..lab3.compression import CompressionNode, _compress_leaf, truncated_svd

FloatMatrix = NDArray[np.float64]
FloatArray = NDArray[np.float64]


def _clone_tree(node: CompressionNode) -> CompressionNode:
    if node.is_leaf:
        return CompressionNode(
            shape=node.shape,
            rank=node.rank,
            left_factor=None if node.left_factor is None else node.left_factor.copy(),
            right_factor=None if node.right_factor is None else node.right_factor.copy(),
        )
    assert node.children is not None
    c0, c1, c2, c3 = node.children
    return CompressionNode(
        shape=node.shape,
        children=(_clone_tree(c0), _clone_tree(c1), _clone_tree(c2), _clone_tree(c3)),
    )


def _make_leaf_from_factors(
    shape: tuple[int, int],
    left: FloatMatrix,
    right: FloatMatrix,
    *,
    tol: float = 1e-12,
) -> CompressionNode:
    if left.shape[1] == 0 or right.shape[0] == 0:
        return CompressionNode(shape=shape, rank=0)
    if np.all(np.abs(left) <= tol) or np.all(np.abs(right) <= tol):
        return CompressionNode(shape=shape, rank=0)
    return CompressionNode(
        shape=shape,
        rank=int(left.shape[1]),
        left_factor=left,
        right_factor=right,
    )


def _recompress_concatenated_factors(
    shape: tuple[int, int],
    left: FloatMatrix,
    right: FloatMatrix,
    rank: int,
    delta: float,
) -> CompressionNode:
    if left.shape[1] == 0 or right.shape[0] == 0:
        return CompressionNode(shape=shape, rank=0)

    q_u, r_u = np.linalg.qr(left, mode="reduced")
    q_v, r_v = np.linalg.qr(right.T, mode="reduced")
    small_core = r_u @ r_v.T

    if not np.any(small_core):
        return CompressionNode(shape=shape, rank=0)

    u_core, singular_values, vt_core = np.linalg.svd(small_core, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] <= 0.0:
        return CompressionNode(shape=shape, rank=0)

    if delta > 0.0:
        keep = int(np.count_nonzero(singular_values >= delta))
        keep = max(1, min(keep, rank))
    else:
        keep = min(rank, singular_values.size)

    u_compressed = q_u @ u_core[:, :keep]
    vt_compressed = vt_core[:keep, :] @ q_v.T
    return _compress_leaf(shape, u_compressed, singular_values[:keep], vt_compressed, keep)


def split_leaf_into_quadrants(
    leaf: CompressionNode,
) -> tuple[CompressionNode, CompressionNode, CompressionNode, CompressionNode]:
    if not leaf.is_leaf:
        raise ValueError("Oczekiwano liścia drzewa H-macierzy.")

    rows, cols = leaf.shape
    if rows < 2 or cols < 2:
        raise ValueError("Nie można podzielić liścia o wymiarze mniejszym niż 2x2.")

    half_r, half_c = rows // 2, cols // 2
    q_shapes = (
        (half_r, half_c),
        (half_r, cols - half_c),
        (rows - half_r, half_c),
        (rows - half_r, cols - half_c),
    )

    if leaf.is_zero_leaf:
        return tuple(CompressionNode(shape=s, rank=0) for s in q_shapes)

    assert leaf.left_factor is not None and leaf.right_factor is not None
    u_top = leaf.left_factor[:half_r, :]
    u_bot = leaf.left_factor[half_r:, :]
    v_left = leaf.right_factor[:, :half_c]
    v_right = leaf.right_factor[:, half_c:]

    return (
        _make_leaf_from_factors(q_shapes[0], u_top.copy(), v_left.copy()),
        _make_leaf_from_factors(q_shapes[1], u_top.copy(), v_right.copy()),
        _make_leaf_from_factors(q_shapes[2], u_bot.copy(), v_left.copy()),
        _make_leaf_from_factors(q_shapes[3], u_bot.copy(), v_right.copy()),
    )


def matrix_vector_mult(node: CompressionNode, x: NDArray[np.generic]) -> FloatArray:
    vec = np.asarray(x, dtype=np.float64)
    is_1d = vec.ndim == 1
    if is_1d:
        vec2d = vec[:, None]
    elif vec.ndim == 2:
        vec2d = vec
    else:
        raise ValueError("Wektor x musi być tablicą 1D lub 2D.")

    if vec2d.shape[0] != node.shape[1]:
        raise ValueError(
            f"Niezgodne wymiary mnożenia: macierz {node.shape} oraz wektor {vec2d.shape}."
        )

    result2d = _matvec_recursive(node, vec2d)
    return result2d[:, 0] if is_1d else result2d


def _matvec_recursive(node: CompressionNode, x: FloatMatrix) -> FloatMatrix:
    if node.is_leaf:
        if node.is_zero_leaf:
            return np.zeros((node.shape[0], x.shape[1]), dtype=np.float64)
        assert node.left_factor is not None and node.right_factor is not None
        return node.left_factor @ (node.right_factor @ x)

    assert node.children is not None
    half_cols = node.shape[1] // 2
    x1 = x[:half_cols, :]
    x2 = x[half_cols:, :]

    a11, a12, a21, a22 = node.children
    y1 = _matvec_recursive(a11, x1) + _matvec_recursive(a12, x2)
    y2 = _matvec_recursive(a21, x1) + _matvec_recursive(a22, x2)
    return np.vstack((y1, y2))


def matrix_matrix_add(
    a: CompressionNode,
    b: CompressionNode,
    rank: int,
    delta: float,
) -> CompressionNode:

    if a.shape != b.shape:
        raise ValueError(f"Niezgodne wymiary dodawania H-macierzy: {a.shape} oraz {b.shape}.")

    if a.is_leaf and b.is_leaf:
        if a.is_zero_leaf and b.is_zero_leaf:
            return CompressionNode(shape=a.shape, rank=0)
        if a.is_zero_leaf:
            return _clone_tree(b)
        if b.is_zero_leaf:
            return _clone_tree(a)

        assert a.left_factor is not None and a.right_factor is not None
        assert b.left_factor is not None and b.right_factor is not None
        concat_u = np.hstack((a.left_factor, b.left_factor))
        concat_v = np.vstack((a.right_factor, b.right_factor))
        return _recompress_concatenated_factors(a.shape, concat_u, concat_v, rank, delta)

    if not a.is_leaf and not b.is_leaf:
        assert a.children is not None and b.children is not None
        a11, a12, a21, a22 = a.children
        b11, b12, b21, b22 = b.children
        return CompressionNode(
            shape=a.shape,
            children=(
                matrix_matrix_add(a11, b11, rank, delta),
                matrix_matrix_add(a12, b12, rank, delta),
                matrix_matrix_add(a21, b21, rank, delta),
                matrix_matrix_add(a22, b22, rank, delta),
            ),
        )

    if a.is_leaf and not b.is_leaf:
        if a.is_zero_leaf:
            return _clone_tree(b)
        a11, a12, a21, a22 = split_leaf_into_quadrants(a)
        assert b.children is not None
        b11, b12, b21, b22 = b.children
        return CompressionNode(
            shape=a.shape,
            children=(
                matrix_matrix_add(a11, b11, rank, delta),
                matrix_matrix_add(a12, b12, rank, delta),
                matrix_matrix_add(a21, b21, rank, delta),
                matrix_matrix_add(a22, b22, rank, delta),
            ),
        )

    if b.is_zero_leaf:
        return _clone_tree(a)
    assert a.children is not None
    a11, a12, a21, a22 = a.children
    b11, b12, b21, b22 = split_leaf_into_quadrants(b)
    return CompressionNode(
        shape=a.shape,
        children=(
            matrix_matrix_add(a11, b11, rank, delta),
            matrix_matrix_add(a12, b12, rank, delta),
            matrix_matrix_add(a21, b21, rank, delta),
            matrix_matrix_add(a22, b22, rank, delta),
        ),
    )


def matrix_matrix_mult(
    a: CompressionNode,
    b: CompressionNode,
    rank: int,
    delta: float,
) -> CompressionNode:
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Niezgodne wymiary mnożenia H-macierzy: {a.shape} oraz {b.shape}.")

    out_shape = (a.shape[0], b.shape[1])

    if a.is_leaf and b.is_leaf:
        if a.is_zero_leaf or b.is_zero_leaf:
            return CompressionNode(shape=out_shape, rank=0)

        assert a.left_factor is not None and a.right_factor is not None
        assert b.left_factor is not None and b.right_factor is not None
        inner = a.right_factor @ b.left_factor
        if not np.any(inner):
            return CompressionNode(shape=out_shape, rank=0)

        if inner.shape[0] <= inner.shape[1]:
            new_left = a.left_factor @ inner
            new_right = b.right_factor.copy()
        else:
            new_left = a.left_factor.copy()
            new_right = inner @ b.right_factor

        return _recompress_concatenated_factors(out_shape, new_left, new_right, rank, delta)

    if not a.is_leaf and not b.is_leaf:
        assert a.children is not None and b.children is not None
        a11, a12, a21, a22 = a.children
        b11, b12, b21, b22 = b.children
        return _multiply_quadrants(
            out_shape,
            (a11, a12, a21, a22),
            (b11, b12, b21, b22),
            rank,
            delta,
        )

    if a.is_leaf and not b.is_leaf:
        if a.is_zero_leaf:
            return CompressionNode(shape=out_shape, rank=0)
        assert b.children is not None
        return _multiply_quadrants(
            out_shape,
            split_leaf_into_quadrants(a),
            b.children,
            rank,
            delta,
        )

    if b.is_zero_leaf:
        return CompressionNode(shape=out_shape, rank=0)
    assert a.children is not None
    return _multiply_quadrants(
        out_shape,
        a.children,
        split_leaf_into_quadrants(b),
        rank,
        delta,
    )


def _multiply_quadrants(
    out_shape: tuple[int, int],
    a_quads: tuple[CompressionNode, CompressionNode, CompressionNode, CompressionNode],
    b_quads: tuple[CompressionNode, CompressionNode, CompressionNode, CompressionNode],
    rank: int,
    delta: float,
) -> CompressionNode:
    a11, a12, a21, a22 = a_quads
    b11, b12, b21, b22 = b_quads

    c11 = matrix_matrix_add(
        matrix_matrix_mult(a11, b11, rank, delta),
        matrix_matrix_mult(a12, b21, rank, delta),
        rank,
        delta,
    )
    c12 = matrix_matrix_add(
        matrix_matrix_mult(a11, b12, rank, delta),
        matrix_matrix_mult(a12, b22, rank, delta),
        rank,
        delta,
    )
    c21 = matrix_matrix_add(
        matrix_matrix_mult(a21, b11, rank, delta),
        matrix_matrix_mult(a22, b21, rank, delta),
        rank,
        delta,
    )
    c22 = matrix_matrix_add(
        matrix_matrix_mult(a21, b12, rank, delta),
        matrix_matrix_mult(a22, b22, rank, delta),
        rank,
        delta,
    )
    return CompressionNode(shape=out_shape, children=(c11, c12, c21, c22))
