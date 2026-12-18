from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatMatrix = NDArray[np.float64]


def grid_coords_to_index(x: int, y: int, z: int, side: int) -> int:
    return (z * side + y) * side + x


def index_to_grid_coords(index: int, side: int) -> tuple[int, int, int]:
    z, rem = divmod(index, side * side)
    y, x = divmod(rem, side)
    return x, y, z


def generate_3d_grid_matrix(
    k: int,
    *,
    seed: int = 42,
    include_diagonal: bool = True,
    low: float = 0.2,
    high: float = 1.0,
) -> FloatMatrix:

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("Parametr k musi być dodatnią liczbą całkowitą.")

    side = 1 << k
    n = side**3
    rng = np.random.default_rng(seed)
    matrix = np.zeros((n, n), dtype=np.float64)

    offsets = (
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    )

    for z in range(side):
        for y in range(side):
            for x in range(side):
                row = grid_coords_to_index(x, y, z, side)
                if include_diagonal:
                    matrix[row, row] = float(rng.uniform(low, high))
                for dx, dy, dz in offsets:
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < side and 0 <= ny < side and 0 <= nz < side:
                        col = grid_coords_to_index(nx, ny, nz, side)
                        matrix[row, col] = float(rng.uniform(low, high))

    return matrix
