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
CHANNELS = (("H", 0), ("S", 1), ("V", 2))
IMAGE_SIZE = 512


def convert_rgb_to_hsv(
    rgb_pixels: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    rgb_image = Image.fromarray(rgb_pixels)
    return np.asarray(rgb_image.convert("HSV"), dtype=np.uint8).copy()


def load_rgb_and_hsv_bitmap(
    path: Path,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
        if rgb_image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Obraz musi mieć rozmiar {IMAGE_SIZE} x {IMAGE_SIZE}, "
                f"otrzymano {rgb_image.width} x {rgb_image.height}."
            )
        rgb_pixels = np.asarray(rgb_image, dtype=np.uint8).copy()
        hsv_pixels = convert_rgb_to_hsv(rgb_pixels)
        return rgb_pixels, hsv_pixels


def save_channel_images(
    hsv_pixels: NDArray[np.uint8],
    output_dir: Path,
) -> None:
    for channel, index in CHANNELS:
        values = hsv_pixels[:, :, index]
        Image.fromarray(values).save(output_dir / f"channel_{channel}_gray.png")

        if channel == "H":
            hue_view = np.empty_like(hsv_pixels)
            hue_view[:, :, 0] = values
            hue_view[:, :, 1] = hsv_pixels[:, :, 1]
            hue_view[:, :, 2] = 255
            hue_image = Image.frombytes(
                "HSV",
                (hue_view.shape[1], hue_view.shape[0]),
                hue_view.tobytes(),
            )
            hue_image.convert("RGB").save(output_dir / "channel_H.png")
        else:
            Image.fromarray(values).save(output_dir / f"channel_{channel}.png")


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
        writer.writerow(("index", "H", "S", "V"))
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
    rgb_pixels, hsv_pixels = load_rgb_and_hsv_bitmap(image_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_pixels).save(output_dir / "original_rgb.png")
    save_channel_images(hsv_pixels, output_dir)
    spectra = save_singular_value_plots(hsv_pixels, output_dir)

    print(f"Obraz: {image_path}")
    print(f"Wymiary: {hsv_pixels.shape[1]} x {hsv_pixels.shape[0]}, HSV: [0, 255]")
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
        description="Przygotowuje kanały HSV i wykresy widm osobliwych."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_assets(args.image, args.output_dir)


if __name__ == "__main__":
    main()
