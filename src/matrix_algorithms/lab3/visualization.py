from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .compression import CompressionNode

FloatMatrix = NDArray[np.float64]
UInt8Image = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class TreeStats:
    matrix_size: int
    total_nodes: int
    leaf_count: int
    zero_leaf_count: int
    max_depth: int
    stored_floats: int
    stored_bytes: int
    rank_histogram: dict[int, int]

    @property
    def raw_elements(self) -> int:
        return self.matrix_size * self.matrix_size

    @property
    def raw_uint8_bytes(self) -> int:
        return self.matrix_size * self.matrix_size

    @property
    def raw_float64_bytes(self) -> int:
        return self.matrix_size * self.matrix_size * 8

    @property
    def compression_ratio(self) -> float:
        if self.stored_bytes == 0:
            return float("inf")
        return self.raw_float64_bytes / self.stored_bytes

    @property
    def byte_compression_ratio_vs_uint8(self) -> float:
        if self.stored_bytes == 0:
            return float("inf")
        return self.raw_uint8_bytes / self.stored_bytes

    @property
    def space_saving_percent(self) -> float:
        return (1.0 - self.stored_bytes / self.raw_float64_bytes) * 100.0

    @property
    def uint8_space_saving_percent(self) -> float:
        return (1.0 - self.stored_bytes / self.raw_uint8_bytes) * 100.0


def leaf_effective_rank(node: CompressionNode, tol: float = 1e-12) -> int:
    if not node.is_leaf or node.rank == 0:
        return 0
    if node.left_factor is None or node.right_factor is None:
        return 0
    if np.all(np.abs(node.right_factor) <= tol):
        return 0
    return int(node.left_factor.shape[1])


def compute_tree_stats(root: CompressionNode) -> TreeStats:
    total_nodes = 0
    leaf_count = 0
    zero_leaf_count = 0
    max_depth = 0
    stored_floats = 0
    stored_bytes = 0
    rank_histogram: dict[int, int] = {}

    def walk(node: CompressionNode, depth: int) -> None:
        nonlocal total_nodes, leaf_count, zero_leaf_count, max_depth, stored_floats, stored_bytes
        total_nodes += 1
        if depth > max_depth:
            max_depth = depth

        if node.is_leaf:
            leaf_count += 1
            rank = leaf_effective_rank(node)
            rank_histogram[rank] = rank_histogram.get(rank, 0) + 1
            if rank == 0:
                zero_leaf_count += 1
            else:
                rows, cols = node.shape
                stored_floats += rank * (rows + cols)
                stored_bytes += node.nbytes
            return

        assert node.children is not None
        for child in node.children:
            walk(child, depth + 1)

    walk(root, 0)
    return TreeStats(
        matrix_size=root.shape[0],
        total_nodes=total_nodes,
        leaf_count=leaf_count,
        zero_leaf_count=zero_leaf_count,
        max_depth=max_depth,
        stored_floats=stored_floats,
        stored_bytes=stored_bytes,
        rank_histogram=dict(sorted(rank_histogram.items())),
    )


def draw_compressed_matrix(
    root: CompressionNode,
    output_path: Path | None = None,
    max_rank: int | None = None,
    scale: int = 1,
    show_svd_strips: bool = True,
) -> Image.Image:
    """Rysuje strukturę blokową H-macierzy (quadtree).

    Każdy niezerowy liść przedstawiany jest z czarnymi paskami SVD wzdłuż lewej
    (U) i górnej (Sigma * V^T) krawędzi o grubości proporcjonalnej do jego rangi.
    Bloki zerowe (rank = 0) wyróżnione są jasnoszarym wypełnieniem.
    """
    _ = max_rank  # zachowane dla zgodności API
    size = root.shape[0]
    canvas_size = size * scale
    image = Image.new("RGB", (canvas_size, canvas_size), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)

    leaves: list[tuple[int, int, int, int, int]] = []

    def collect(node: CompressionNode, row0: int, col0: int) -> None:
        h, w = node.shape
        if node.is_leaf:
            leaves.append((row0, col0, h, w, leaf_effective_rank(node)))
            return
        assert node.children is not None
        half_h, half_w = h // 2, w // 2
        c_tl, c_tr, c_bl, c_br = node.children
        collect(c_tl, row0, col0)
        collect(c_tr, row0, col0 + half_w)
        collect(c_bl, row0 + half_h, col0)
        collect(c_br, row0 + half_h, col0 + half_w)

    collect(root, 0, 0)

    for row0, col0, h, w, rank in leaves:
        x0 = col0 * scale
        y0 = row0 * scale
        x1 = (col0 + w) * scale - 1
        y1 = (row0 + h) * scale - 1
        block_px = min(w * scale, h * scale)

        if rank == 0:
            draw.rectangle(
                [x0, y0, x1, y1],
                fill=(242, 242, 242),
                outline=(120, 120, 120),
                width=1,
            )
            continue

        if show_svd_strips and block_px >= 4:
            strip = min(max(2, rank * scale), max(2, block_px // 2))
            draw.rectangle([x0, y0, x0 + strip - 1, y1], fill=(25, 25, 25))
            draw.rectangle([x0, y0, x1, y0 + strip - 1], fill=(25, 25, 25))

        draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=1)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)

    return image


def reconstruct_channel(root: CompressionNode) -> UInt8Image:
    reconstructed = root.reconstruct()
    return np.clip(np.rint(reconstructed), 0, 255).astype(np.uint8)


def reconstruct_hsv_to_rgb(
    tree_h: CompressionNode,
    tree_s: CompressionNode,
    tree_v: CompressionNode,
) -> tuple[UInt8Image, dict[str, UInt8Image]]:
    h_chan = reconstruct_channel(tree_h)
    s_chan = reconstruct_channel(tree_s)
    v_chan = reconstruct_channel(tree_v)

    hsv_pixels = np.stack((h_chan, s_chan, v_chan), axis=-1)
    hsv_image = Image.frombytes(
        "HSV",
        (hsv_pixels.shape[1], hsv_pixels.shape[0]),
        hsv_pixels.tobytes(),
    )
    rgb_pixels = np.asarray(hsv_image.convert("RGB"), dtype=np.uint8).copy()
    return rgb_pixels, {"H": h_chan, "S": s_chan, "V": v_chan}


def render_channel_preview(
    channel_name: str,
    reconstructed_channels: dict[str, UInt8Image],
) -> Image.Image:
    values = reconstructed_channels[channel_name]
    if channel_name == "H":
        hue_view = np.empty((*values.shape, 3), dtype=np.uint8)
        hue_view[:, :, 0] = values
        hue_view[:, :, 1] = reconstructed_channels["S"]
        hue_view[:, :, 2] = 255
        return Image.frombytes(
            "HSV",
            (hue_view.shape[1], hue_view.shape[0]),
            hue_view.tobytes(),
        ).convert("RGB")
    return Image.fromarray(values)


def compute_psnr(original: UInt8Image, reconstructed: UInt8Image) -> float:
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_rmse(original: UInt8Image, reconstructed: UInt8Image) -> float:
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))
