"""Numerically reproduce the paper's EOTF color-difference experiment.

The paper is analytical; this script is independent of the learned models.
It compares sRGB input (gamma 2.2) with a BT.2020 display at gamma 2.8,
then applies the two gamma strategies described in the paper.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def rgb_to_xyz_matrix(primaries: np.ndarray, white: tuple[float, float]) -> np.ndarray:
    """Build an RGB-to-XYZ matrix from xy primaries and a reference white."""
    xy = np.asarray(primaries, dtype=np.float64)
    xyz = np.array((xy[:, 0] / xy[:, 1], np.ones(3),
                    (1 - xy.sum(axis=1)) / xy[:, 1]), dtype=np.float64)
    wx, wy = white
    w = np.array([wx / wy, 1.0, (1 - wx - wy) / wy])
    scales = np.linalg.solve(xyz, w)
    return xyz * scales[np.newaxis, :]


def xyz_to_uv(xyz: np.ndarray) -> np.ndarray:
    denom = xyz[..., 0] + 15 * xyz[..., 1] + 3 * xyz[..., 2]
    return np.stack((4 * xyz[..., 0] / np.maximum(denom, 1e-20),
                     9 * xyz[..., 1] / np.maximum(denom, 1e-20)), axis=-1)


def main() -> None:
    out_dir = Path("outputs") / "liu_experiment"
    out_dir.mkdir(exist_ok=True)

    # BT.2020 and sRGB primaries, both referenced to D65.
    bt2020 = rgb_to_xyz_matrix(
        np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]), (0.3127, 0.3290)
    )
    srgb = rgb_to_xyz_matrix(
        np.array([[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]]), (0.3127, 0.3290)
    )

    # The paper samples each channel at 0:0.01:1 (101 values per channel).
    axis = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb = np.stack((r.ravel(), g.ravel(), b.ravel()), axis=1)
    reference = xyz_to_uv((rgb ** 2.2) @ srgb.T)

    rows: list[dict[str, float | str]] = []
    for gamma in np.arange(2.0, 2.71, 0.1):
        gamma = round(float(gamma), 1)
        for strategy, channel_gamma in (
            ("strategy1_all_channels", np.array([gamma, gamma, gamma])),
            ("strategy2_red_only", np.array([gamma, 2.8, 2.8])),
        ):
            corrected = xyz_to_uv((rgb ** channel_gamma) @ bt2020.T)
            delta = np.linalg.norm(corrected - reference, axis=1)
            rows.append({
                "strategy": strategy,
                "variable_gamma": gamma,
                "mean_delta_uv": float(delta.mean()),
                "std_delta_uv": float(delta.std()),
                "variance_delta_uv": float(delta.var()),
                "samples": int(delta.size),
            })

    baseline = xyz_to_uv((rgb ** 2.8) @ bt2020.T)
    baseline_delta = np.linalg.norm(baseline - reference, axis=1)
    rows.append({
        "strategy": "origin_gamma_2.8",
        "variable_gamma": 2.8,
        "mean_delta_uv": float(baseline_delta.mean()),
        "std_delta_uv": float(baseline_delta.std()),
        "variance_delta_uv": float(baseline_delta.var()),
        "samples": int(baseline_delta.size),
    })

    csv_path = out_dir / "paper_gamma_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluated {rgb.shape[0]:,} RGB samples; wrote {csv_path}")
    print("This is a transparent numerical reimplementation, not a learned model.")


if __name__ == "__main__":
    main()
