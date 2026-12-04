import numpy as np
import pytest

from src.matrix_algorithms.lab3.compression import compress
from src.matrix_algorithms.lab3.generate_report_assets import convert_rgb_to_hsv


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


def test_rgb_to_hsv_converts_primary_colors_and_neutral_gray() -> None:
    rgb = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [100, 100, 100]],
        ],
        dtype=np.uint8,
    )

    hsv = convert_rgb_to_hsv(rgb)

    assert hsv.tolist() == [
        [[0, 255, 255], [85, 255, 255]],
        [[170, 255, 255], [0, 0, 100]],
    ]


from src.matrix_algorithms.lab3.visualization import (
    compute_psnr,
    compute_tree_stats,
    draw_compressed_matrix,
    reconstruct_hsv_to_rgb,
)


def test_tree_stats_and_visualization_work_for_compressed_tree() -> None:
    rng = np.random.default_rng(42)
    matrix = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    tree = compress(matrix, rank=2, delta=150.0)

    stats = compute_tree_stats(tree)
    assert stats.matrix_size == 16
    assert stats.leaf_count >= 1
    assert stats.stored_floats > 0

    rendered = draw_compressed_matrix(tree, max_rank=2, scale=4)
    assert rendered.size == (64, 64)


def test_reconstruct_hsv_to_rgb_preserves_exact_image_when_lossless() -> None:
    rng = np.random.default_rng(7)
    hsv = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    tree_h = compress(hsv[:, :, 0], rank=8, delta=0.0)
    tree_s = compress(hsv[:, :, 1], rank=8, delta=0.0)
    tree_v = compress(hsv[:, :, 2], rank=8, delta=0.0)

    rgb_out, channels = reconstruct_hsv_to_rgb(tree_h, tree_s, tree_v)
    assert rgb_out.shape == (8, 8, 3)
    assert np.array_equal(channels["H"], hsv[:, :, 0])
    assert compute_psnr(rgb_out, rgb_out) == float("inf")


def test_compress_stores_zero_matrix_as_zero_byte_leaf() -> None:
    matrix = np.zeros((32, 32), dtype=np.float64)

    tree = compress(matrix, rank=4, delta=1e-6)

    assert tree.is_leaf
    assert tree.is_zero_leaf
    assert tree.rank == 0
    assert tree.nbytes == 0
    assert np.array_equal(tree.reconstruct(), matrix)

    stats = compute_tree_stats(tree)
    assert stats.zero_leaf_count == 1
    assert stats.stored_bytes == 0


def test_truncated_svd_accurately_compresses_large_low_rank_matrix() -> None:
    rng = np.random.default_rng(123)
    left = rng.standard_normal((64, 3))
    right = rng.standard_normal((3, 64))
    matrix = left @ right

    tree = compress(matrix, rank=3, delta=1e-8)

    assert tree.is_leaf
    assert tree.rank == 3
    assert tree.nbytes == 3 * (64 + 64) * 8
    assert np.allclose(tree.reconstruct(), matrix, atol=1e-8)

    stats = compute_tree_stats(tree)
    assert stats.stored_bytes == 3 * (64 + 64) * 8
    assert stats.raw_uint8_bytes == 64 * 64
    assert stats.raw_float64_bytes == 64 * 64 * 8
    assert np.isclose(stats.byte_compression_ratio_vs_uint8, (64 * 64) / stats.stored_bytes)