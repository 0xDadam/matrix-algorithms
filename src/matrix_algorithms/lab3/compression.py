from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float64]


@dataclass(slots=True)
class CompressionNode:
    shape: tuple[int, int]
    left_factor: FloatMatrix | None = None
    right_factor: FloatMatrix | None = None
    children: tuple[CompressionNode, CompressionNode, CompressionNode, CompressionNode] | None = None

    @property
    def is_leaf(self) -> bool:
        return self.children is None

    def reconstruct(self) -> FloatMatrix:
        if self.children is None:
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


def _compress_block(
    block: FloatMatrix,
    rank: int,
    delta: float,
) -> CompressionNode:
    rows, columns = block.shape
    left, singular_values, right = np.linalg.svd(block, full_matrices=False)
    retained_rank = min(rank, singular_values.size)

    if retained_rank == singular_values.size or singular_values[rank] < delta:
        return CompressionNode(
            shape=block.shape,
            left_factor=left[:, :retained_rank],
            right_factor=singular_values[:retained_rank, None] * right[:retained_rank, :],
        )

    half_rows, half_columns = rows // 2, columns // 2
    children = (
        _compress_block(block[:half_rows, :half_columns], rank, delta),
        _compress_block(block[:half_rows, half_columns:], rank, delta),
        _compress_block(block[half_rows:, :half_columns], rank, delta),
        _compress_block(block[half_rows:, half_columns:], rank, delta),
    )
    return CompressionNode(shape=block.shape, children=children)


def compress_matrix(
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

    return _compress_block(values, rank, tolerance)


def create_tree(
    matrix: NDArray[np.generic],
    rank: int,
    delta: float,
) -> CompressionNode:
    return compress_matrix(matrix, rank, delta)


def compress(
    matrix: NDArray[np.generic],
    rank: int,
    delta: float,
) -> CompressionNode:
    return create_tree(matrix, rank, delta)
