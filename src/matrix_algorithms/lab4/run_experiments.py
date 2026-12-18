from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..lab3.compression import create_tree  # noqa: E402
from ..lab3.visualization import compute_tree_stats, draw_compressed_matrix  # noqa: E402
from .grid3d import generate_3d_grid_matrix  # noqa: E402
from .hmatrix_algebra import matrix_matrix_mult, matrix_vector_mult  # noqa: E402

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "generated"


@dataclass(frozen=True, slots=True)
class Lab4ExperimentRow:
    k: int
    grid_side: int
    matrix_size: int
    nnz: int
    leaf_count: int
    zero_leaf_count: int
    compression_ratio_f64: float
    matvec_time_s: float
    matmat_time_s: float
    matvec_sq_error: float
    matmat_fro_sq_error: float


def fit_power_law(sizes: NDArray[np.float64], times: NDArray[np.float64]) -> tuple[float, float]:
    """Dopasowuje model T(N) = alpha * N^beta regresją liniową w skali log-log."""
    log_n = np.log(sizes)
    log_t = np.log(times)
    beta, log_alpha = np.polyfit(log_n, log_t, deg=1)
    return float(np.exp(log_alpha)), float(beta)


def plot_scaling(
    sizes: NDArray[np.float64],
    times: NDArray[np.float64],
    alpha: float,
    beta: float,
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_dense = np.geomspace(float(sizes.min()), float(sizes.max()), 200)
    t_fit = alpha * (n_dense**beta)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    ax.loglog(sizes, times, "o-", linewidth=2, markersize=7, label="Pomiar eksperymentalny")
    ax.loglog(
        n_dense,
        t_fit,
        "--",
        linewidth=1.8,
        label=rf"Dopasowanie $\alpha N^{{\beta}}$: $\alpha={alpha:.2e}$, $\beta={beta:.3f}$",
    )
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Rozmiar macierzy $N = 2^{3k}$")
    ax.set_ylabel("Czas wykonania [s]")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_all_experiments(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    ks: tuple[int, ...] = (2, 3, 4),
    rank: int = 8,
    delta: float = 1e-8,
    seed: int = 42,
) -> list[Lab4ExperimentRow]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 100)
    rows: list[Lab4ExperimentRow] = []

    for k in ks:
        matrix_a = generate_3d_grid_matrix(k, seed=seed)
        n = matrix_a.shape[0]
        nnz = int(np.count_nonzero(matrix_a))

        tree_h = create_tree(matrix_a, rank=rank, delta=delta)
        stats = compute_tree_stats(tree_h)

        scale = 8 if n <= 64 else (2 if n <= 512 else 1)
        draw_compressed_matrix(
            tree_h,
            output_path=output_dir / f"hmatrix_k{k}_N{n}.png",
            scale=scale,
            show_svd_strips=True,
        )

        x = rng.standard_normal(n)

        matvec_repeats = 50 if n <= 512 else 15
        _ = matrix_vector_mult(tree_h, x)
        t0 = time.perf_counter()
        hx = x
        for _ in range(matvec_repeats):
            hx = matrix_vector_mult(tree_h, x)
        matvec_time = (time.perf_counter() - t0) / matvec_repeats

        matmat_repeats = 10 if n <= 64 else (3 if n <= 512 else 1)
        _ = matrix_matrix_mult(tree_h, tree_h, rank=rank, delta=delta)
        t0 = time.perf_counter()
        tree_h2 = tree_h
        for _ in range(matmat_repeats):
            tree_h2 = matrix_matrix_mult(tree_h, tree_h, rank=rank, delta=delta)
        matmat_time = (time.perf_counter() - t0) / matmat_repeats

        ax_ref = matrix_a @ x
        matvec_sq_err = float(np.sum((ax_ref - hx) ** 2))

        a2_ref = matrix_a @ matrix_a
        h2_dense = tree_h2.reconstruct()
        matmat_fro_sq_err = float(np.sum((a2_ref - h2_dense) ** 2))

        rows.append(
            Lab4ExperimentRow(
                k=k,
                grid_side=1 << k,
                matrix_size=n,
                nnz=nnz,
                leaf_count=stats.leaf_count,
                zero_leaf_count=stats.zero_leaf_count,
                compression_ratio_f64=stats.compression_ratio,
                matvec_time_s=matvec_time,
                matmat_time_s=matmat_time,
                matvec_sq_error=matvec_sq_err,
                matmat_fro_sq_error=matmat_fro_sq_err,
            )
        )

    sizes_arr = np.array([r.matrix_size for r in rows], dtype=np.float64)
    matvec_arr = np.array([r.matvec_time_s for r in rows], dtype=np.float64)
    matmat_arr = np.array([r.matmat_time_s for r in rows], dtype=np.float64)

    alpha_mv, beta_mv = fit_power_law(sizes_arr, matvec_arr)
    alpha_mm, beta_mm = fit_power_law(sizes_arr, matmat_arr)

    plot_scaling(
        sizes_arr,
        matvec_arr,
        alpha_mv,
        beta_mv,
        title="Czas mnożenia H-macierzy przez wektor (H * x)",
        output_path=output_dir / "time_matvec.png",
    )
    plot_scaling(
        sizes_arr,
        matmat_arr,
        alpha_mm,
        beta_mm,
        title="Czas mnożenia H-macierzy przez samą siebie (H * H)",
        output_path=output_dir / "time_matmat.png",
    )

    csv_path = output_dir / "results_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "k",
                "grid_side",
                "matrix_size",
                "nnz",
                "leaf_count",
                "zero_leaf_count",
                "compression_ratio_f64",
                "matvec_time_s",
                "matmat_time_s",
                "matvec_sq_error",
                "matmat_fro_sq_error",
                "alpha_matvec",
                "beta_matvec",
                "alpha_matmat",
                "beta_matmat",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.k,
                    r.grid_side,
                    r.matrix_size,
                    r.nnz,
                    r.leaf_count,
                    r.zero_leaf_count,
                    f"{r.compression_ratio_f64:.4f}",
                    f"{r.matvec_time_s:.8f}",
                    f"{r.matmat_time_s:.8f}",
                    f"{r.matvec_sq_error:.6e}",
                    f"{r.matmat_fro_sq_error:.6e}",
                    f"{alpha_mv:.6e}",
                    f"{beta_mv:.4f}",
                    f"{alpha_mm:.6e}",
                    f"{beta_mm:.4f}",
                ]
            )

    return rows


if __name__ == "__main__":
    results = run_all_experiments()
    for item in results:
        print(
            f"k={item.k} (N={item.matrix_size}): "
            f"liście={item.leaf_count} (zera={item.zero_leaf_count}), "
            f"t(Hx)={item.matvec_time_s*1000:.3f} ms, "
            f"t(H^2)={item.matmat_time_s*1000:.3f} ms, "
            f"err(Hx)={item.matvec_sq_error:.2e}, "
            f"err(H^2)={item.matmat_fro_sq_error:.2e}"
        )
    print(f"Zapisano wyniki do: {DEFAULT_OUTPUT_DIR}")
