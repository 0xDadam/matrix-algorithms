from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_IMAGE = PROJECT_ROOT / "resources" / "zdjecie_macierz2.png"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "generated"
CHANNELS = (("R", 0), ("G", 1), ("B", 2))
IMAGE_SIZE = 512


def load_rgb_bitmap(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
        if rgb_image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Obraz musi mieć rozmiar {IMAGE_SIZE} x {IMAGE_SIZE}, "
                f"otrzymano {rgb_image.width} x {rgb_image.height}."
            )
        return np.asarray(rgb_image, dtype=np.uint8)


def save_channel_images(
    pixels: NDArray[np.uint8],
    output_dir: Path,
) -> None:
    for channel, index in CHANNELS:
        Image.fromarray(pixels[:, :, index]).save(
            output_dir / f"channel_{channel}_gray.png"
        )
        isolated = np.zeros_like(pixels)
        isolated[:, :, index] = pixels[:, :, index]
        Image.fromarray(isolated).save(output_dir / f"channel_{channel}.png")


def save_singular_value_plots(
    pixels: NDArray[np.uint8],
    output_dir: Path,
) -> dict[str, NDArray[np.float64]]:
    spectra: dict[str, NDArray[np.float64]] = {}
    summary_rows: list[dict[str, int | float | str]] = []

    for channel, index in CHANNELS:
        matrix = pixels[:, :, index].astype(np.float64)
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        spectra[channel] = singular_values
        summary_rows.append({
            "channel": channel,
            "sigma_1": float(singular_values[0]),
            "sigma_256": float(singular_values[IMAGE_SIZE // 2 - 1]),
            "sigma_512": float(singular_values[-1]),
        })

        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.semilogy(
            np.arange(1, singular_values.size + 1),
            np.maximum(singular_values, np.finfo(np.float64).tiny),
        )
        axis.set(
            title=f"Wartości osobliwe macierzy {channel}",
            xlabel="Indeks i",
            ylabel="Wartość osobliwa σᵢ",
            xlim=(1, IMAGE_SIZE),
        )
        axis.grid(True, which="both", linestyle="--", alpha=0.45)
        figure.tight_layout()
        figure.savefig(output_dir / f"singular_values_{channel}.png", dpi=180)
        plt.close(figure)

    with (output_dir / "singular_values.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("index", "R", "G", "B"))
        for index in range(IMAGE_SIZE):
            writer.writerow(
                (index + 1, *(spectra[channel][index] for channel, _ in CHANNELS))
            )

    with (output_dir / "singular_value_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=("channel", "sigma_1", "sigma_256", "sigma_512"),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    return spectra


def generate_assets(image_path: Path, output_dir: Path) -> None:
    pixels = load_rgb_bitmap(image_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output_dir / "original_rgb.png")
    save_channel_images(pixels, output_dir)
    spectra = save_singular_value_plots(pixels, output_dir)

    print(f"Obraz: {image_path}")
    print(f"Wymiary: {pixels.shape[1]} x {pixels.shape[0]}, zakres: [0, 255]")
    print("Channel | sigma_1 | sigma_256 | sigma_512")
    for channel, _ in CHANNELS:
        values = spectra[channel]
        print(
            f"{channel:>6} | {values[0]:.6f} | "
            f"{values[IMAGE_SIZE // 2 - 1]:.6f} | {values[-1]:.6e}"
        )
    print(f"Saved plots and channels to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Przygotowuje kanały RGB i wykresy widm osobliwych."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_assets(args.image, args.output_dir)


if __name__ == "__main__":
    main()
