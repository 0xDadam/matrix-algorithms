from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float64]


@dataclass(slots=True)
class CompressionNode:
    shape: tuple[int, int]
    rank: int = 0
    left_factor: FloatMatrix | None = None
    right_factor: FloatMatrix | None = None
    children: tuple[CompressionNode, CompressionNode, CompressionNode, CompressionNode] | None = None

    @property
    def is_leaf(self) -> bool:
        return self.children is None

    @property
    def is_zero_leaf(self) -> bool:
        return self.children is None and self.rank == 0

    @property
    def nbytes(self) -> int:
        total = 0
        if self.left_factor is not None:
            total += int(self.left_factor.nbytes)
        if self.right_factor is not None:
            total += int(self.right_factor.nbytes)
        return total

    def reconstruct(self) -> FloatMatrix:
        if self.children is None:
            if self.rank == 0:
                return np.zeros(self.shape, dtype=np.float64)
            if self.left_factor is None or self.right_factor is None:
                raise RuntimeError("Liść drzewa nie zawiera czynników SVD.")
            return self.left_factor @ self.right_factor

        half = self.shape[0] // 2
        top_left, top_right, bottom_left, bottom_right = self.children
        result = np.empty(self.shape, dtype=np.float64)
        result[:half, :half] = top_left.reconstruct()
        result[:half, half:] = top_right.reconstruct()
        result[half:, :half] = bottom_left.reconstruct()
        result[half:, half:] = bottom_right.reconstruct()
        return result


def truncated_svd(
    block: FloatMatrix,
    target_rank: int,
    *,
    oversampling: int = 8,
    n_iter: int = 2,
) -> tuple[FloatMatrix, NDArray[np.float64], FloatMatrix]:
    """Oblicza częściowy rozkład SVD dla pierwszych ``target_rank`` składowych.

    Dla dużych bloków stosuje zrandomizowany algorytm SVD (Halko-Martinsson-Tropp)
    o złożoności O(N^2 * r) z iteracjami potęgowymi i stałym ziarnem losowości.
    Dla małych bloków, gdzie rzutowanie nie daje zysku, używa dokładnego SVD z NumPy.
    """
    rows, cols = block.shape
    min_dim = min(rows, cols)
    k = min(target_rank, min_dim)
    subspace_dim = k + oversampling

    if subspace_dim * 2 >= min_dim:
        left, singular_values, right = np.linalg.svd(block, full_matrices=False)
        return left[:, :k], singular_values[:k], right[:k, :]

    rng = np.random.default_rng(0)
    omega = rng.standard_normal((cols, subspace_dim))
    q, _ = np.linalg.qr(block @ omega, mode="reduced")

    for _ in range(n_iter):
        q, _ = np.linalg.qr(block.T @ q, mode="reduced")
        q, _ = np.linalg.qr(block @ q, mode="reduced")

    projected = q.T @ block
    u_small, singular_values, right = np.linalg.svd(projected, full_matrices=False)
    left = q @ u_small
    return left[:, :k], singular_values[:k], right[:k, :]


def _compress_leaf(
    block_shape: tuple[int, int],
    left: FloatMatrix,
    singular_values: NDArray[np.float64],
    right: FloatMatrix,
    rank: int,
) -> CompressionNode:
    if singular_values.size == 0 or singular_values[0] <= 0.0:
        return CompressionNode(shape=block_shape, rank=0)

    retained_rank = min(rank, singular_values.size)
    zero_tol = 1e-12 * float(singular_values[0])
    effective_rank = int(np.count_nonzero(singular_values[:retained_rank] > zero_tol))
    if effective_rank == 0:
        return CompressionNode(shape=block_shape, rank=0)

    return CompressionNode(
        shape=block_shape,
        rank=effective_rank,
        left_factor=left[:, :effective_rank].copy(),
        right_factor=singular_values[:effective_rank, None] * right[:effective_rank, :],
    )


def _create_tree(
    block: FloatMatrix,
    rank: int,
    delta: float,
) -> CompressionNode:
    if not np.any(block):
        return CompressionNode(shape=block.shape, rank=0)

    rows, columns = block.shape
    min_dim = min(rows, columns)
    left, singular_values, right = truncated_svd(block, min(rank + 1, min_dim))

    if min_dim <= rank or singular_values[rank] < delta:
        return _compress_leaf(block.shape, left, singular_values, right, rank)

    half_rows, half_columns = rows // 2, columns // 2
    children = (
        _create_tree(block[:half_rows, :half_columns], rank, delta),
        _create_tree(block[:half_rows, half_columns:], rank, delta),
        _create_tree(block[half_rows:, :half_columns], rank, delta),
        _create_tree(block[half_rows:, half_columns:], rank, delta),
    )
    return CompressionNode(shape=block.shape, children=children)


def create_tree(
    matrix: NDArray[np.generic],
    rank: int,
    delta: float,
) -> CompressionNode:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("Ranga r musi być dodatnią liczbą całkowitą.")

    try:
        tolerance = float(delta)
    except (TypeError, ValueError) as error:
        raise ValueError("Tolerancja delta musi być nieujemną liczbą.") from error
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerancja delta musi być nieujemną liczbą skończoną.")

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("Macierz wejściowa musi być kwadratowa.")
    size = values.shape[0]
    if size == 0 or size & (size - 1):
        raise ValueError("Rozmiar macierzy musi być dodatnią potęgą liczby 2.")
    if not np.isfinite(values).all():
        raise ValueError("Macierz wejściowa musi zawierać skończone wartości.")

    return _create_tree(values, rank, tolerance)


def compress_matrix(
    matrix: NDArray[np.generic],
    rank: int,
    delta: float,
) -> CompressionNode:
    return create_tree(matrix, rank, delta)


def compress(
    matrix: NDArray[np.generic],
    rank: int,
    delta: float,
) -> CompressionNode:
    return create_tree(matrix, rank, delta)
