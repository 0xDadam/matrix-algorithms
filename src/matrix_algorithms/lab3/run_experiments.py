from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .compression import compress
from .generate_report_assets import CHANNELS, DEFAULT_IMAGE, load_rgb_and_hsv_bitmap
from .visualization import (
    compute_psnr,
    compute_rmse,
    compute_tree_stats,
    draw_compressed_matrix,
    reconstruct_hsv_to_rgb,
    render_channel_preview,
)

DEFAULT_EXPERIMENTS_DIR = Path(__file__).resolve().parent / "generated" / "experiments"


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    slug: str
    label: str
    rank: int
    delta_mode: str  # "sigma_1", "sigma_256", "sigma_512", "fixed"
    fixed_delta: float | None = None


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    # 6 wariantow z instrukcji
    ExperimentSpec("r1_sigma_1", "r = 1, delta = sigma_1", 1, "sigma_1"),
    ExperimentSpec("r1_sigma_256", "r = 1, delta = sigma_256", 1, "sigma_256"),
    ExperimentSpec("r1_sigma_512", "r = 1, delta = sigma_512", 1, "sigma_512"),
    ExperimentSpec("r4_sigma_1", "r = 4, delta = sigma_1", 4, "sigma_1"),
    ExperimentSpec("r4_sigma_256", "r = 4, delta = sigma_256", 4, "sigma_256"),
    ExperimentSpec("r4_sigma_512", "r = 4, delta = sigma_512", 4, "sigma_512"),
    # warianty wlasne
    ExperimentSpec("custom_r1_d2500", "r = 1, delta = 2500 (wlasny)", 1, "fixed", 2500.0),
    ExperimentSpec("custom_r2_d1200", "r = 2, delta = 1200 (wlasny)", 2, "fixed", 1200.0),
    ExperimentSpec("custom_r4_d1000", "r = 4, delta = 1000 (wlasny)", 4, "fixed", 1000.0),
    ExperimentSpec("custom_r6_d600", "r = 6, delta = 600 (wlasny)", 6, "fixed", 600.0),
)


def resolve_delta(
    spec: ExperimentSpec,
    singular_values: NDArray[np.float64],
) -> float:
    if spec.delta_mode == "sigma_1":
        return float(singular_values[0])
    if spec.delta_mode == "sigma_256":
        return float(singular_values[singular_values.size // 2 - 1])
    if spec.delta_mode == "sigma_512":
        return float(singular_values[-1])
    if spec.delta_mode == "fixed" and spec.fixed_delta is not None:
        return spec.fixed_delta
    raise ValueError(f"Nieznany tryb delta: {spec.delta_mode}")


def run_all_experiments(image_path: Path, output_dir: Path) -> None:
    rgb_original, hsv_original = load_rgb_and_hsv_bitmap(image_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    spectra: dict[str, NDArray[np.float64]] = {}
    for channel_name, idx in CHANNELS:
        spectra[channel_name] = np.linalg.svd(
            hsv_original[:, :, idx].astype(np.float64),
            compute_uv=False,
        )

    summary_rows: list[dict[str, object]] = []

    for spec in EXPERIMENTS:
        exp_dir = output_dir / spec.slug
        exp_dir.mkdir(parents=True, exist_ok=True)

        trees = {}
        deltas_used: dict[str, float] = {}
        stats_by_channel = {}

        for channel_name, idx in CHANNELS:
            delta_val = resolve_delta(spec, spectra[channel_name])
            deltas_used[channel_name] = delta_val
            tree = compress(hsv_original[:, :, idx], rank=spec.rank, delta=delta_val)
            trees[channel_name] = tree
            stats_by_channel[channel_name] = compute_tree_stats(tree)

            draw_compressed_matrix(
                tree,
                output_path=exp_dir / f"matrix_{channel_name}.png",
                max_rank=spec.rank,
                scale=2,
            )

        reconstructed_rgb, reconstructed_channels = reconstruct_hsv_to_rgb(
            trees["H"], trees["S"], trees["V"]
        )
        Image.fromarray(reconstructed_rgb).save(exp_dir / "reconstructed_rgb.png")

        for channel_name, _ in CHANNELS:
            preview = render_channel_preview(channel_name, reconstructed_channels)
            preview.save(exp_dir / f"reconstructed_{channel_name}.png")

        total_raw_uint8_bytes = sum(stats_by_channel[ch].raw_uint8_bytes for ch, _ in CHANNELS)
        total_raw_float64_bytes = sum(stats_by_channel[ch].raw_float64_bytes for ch, _ in CHANNELS)
        total_stored_floats = sum(stats_by_channel[ch].stored_floats for ch, _ in CHANNELS)
        total_stored_bytes = sum(stats_by_channel[ch].stored_bytes for ch, _ in CHANNELS)
        total_leaves = sum(stats_by_channel[ch].leaf_count for ch, _ in CHANNELS)
        total_zero_leaves = sum(stats_by_channel[ch].zero_leaf_count for ch, _ in CHANNELS)

        cr_float64 = (
            total_raw_float64_bytes / total_stored_bytes
            if total_stored_bytes > 0
            else float("inf")
        )
        saving_float64_pct = (1.0 - total_stored_bytes / total_raw_float64_bytes) * 100.0
        cr_uint8 = (
            total_raw_uint8_bytes / total_stored_bytes
            if total_stored_bytes > 0
            else float("inf")
        )
        saving_uint8_pct = (1.0 - total_stored_bytes / total_raw_uint8_bytes) * 100.0
        psnr_rgb = compute_psnr(rgb_original, reconstructed_rgb)
        rmse_rgb = compute_rmse(rgb_original, reconstructed_rgb)

        row = {
            "slug": spec.slug,
            "label": spec.label,
            "rank": spec.rank,
            "delta_H": f"{deltas_used['H']:.4f}",
            "delta_S": f"{deltas_used['S']:.4f}",
            "delta_V": f"{deltas_used['V']:.4f}",
            "leaves_H": stats_by_channel["H"].leaf_count,
            "leaves_S": stats_by_channel["S"].leaf_count,
            "leaves_V": stats_by_channel["V"].leaf_count,
            "total_leaves": total_leaves,
            "zero_leaves": total_zero_leaves,
            "stored_bytes_H": stats_by_channel["H"].stored_bytes,
            "stored_bytes_S": stats_by_channel["S"].stored_bytes,
            "stored_bytes_V": stats_by_channel["V"].stored_bytes,
            "total_stored_bytes": total_stored_bytes,
            "raw_uint8_bytes": total_raw_uint8_bytes,
            "raw_float64_bytes": total_raw_float64_bytes,
            "total_stored_floats": total_stored_floats,
            "cr_vs_uint8": f"{cr_uint8:.2f}",
            "saving_vs_uint8_pct": f"{saving_uint8_pct:.2f}",
            "cr_vs_float64": f"{cr_float64:.2f}",
            "saving_vs_float64_pct": f"{saving_float64_pct:.2f}",
            "psnr_rgb_db": f"{psnr_rgb:.2f}",
            "rmse_rgb": f"{rmse_rgb:.2f}",
        }
        summary_rows.append(row)
        print(
            f"[{spec.slug:<16}] leaves={total_leaves:<6} (zero={total_zero_leaves:<4}) "
            f"bytes={total_stored_bytes:<9} "
            f"CR(f64)={cr_float64:>6.2f}x ({saving_float64_pct:>6.2f}%) "
            f"CR(u8)={cr_uint8:>5.2f}x ({saving_uint8_pct:>7.2f}%) "
            f"PSNR={psnr_rgb:>5.2f} dB"
        )

    csv_path = output_dir / "experiments_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nZapisano wyniki eksperymentow do: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generuje macierze blokowe i zrekonstruowane obrazy dla eksperymentow Lab 3."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    args = parser.parse_args()
    run_all_experiments(args.image, args.output_dir)


if __name__ == "__main__":
    main()
