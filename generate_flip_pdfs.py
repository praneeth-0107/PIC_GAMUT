"""LDR-FLIP error maps of the test set, written straight to PDF (no intermediate PNGs).

For every test image the FLIP map of each method is computed exactly as in
evaluate_fair_comparison.py (16-bit Adobe RGB target clipped to [0,1], LDR-FLIP,
67 pixels per degree) and colour-mapped with magma on a fixed 0-1 scale, so
maps of different methods and images are directly comparable.

Outputs
  outputs/comparison/flip_pdfs/<image>.pdf
      one page per image at NATIVE resolution (5616x3744 per panel, embedded
      losslessly): Adobe RGB target | EOTF Strategy 1 | PIC-Gamut (five fields).
  research_paper/figures/flip_maps_test_a.pdf, flip_maps_test_b.pdf
      paper figures, five test images each, panels embedded at PAPER_PX px
      wide (>500 dpi at print size); text, labels and colour bar are vector.
  outputs/comparison/flip_pdfs/flip_means.csv
      mean FLIP per image and method (checked against fair_comparison/per_image.csv).

Usage: python generate_flip_pdfs.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent
CMP = ROOT / "outputs" / "comparison"
BASELINES = ROOT / "outputs" / "comparison" / "baselines"
FULL_DIR = CMP / "flip_pdfs"
PAPER_DIR = ROOT / "research_paper" / "figures"
PAPER_PX = 1200  # panel width embedded in the paper figure

# (label shown in figures, label in per_image.csv, folder of Adobe RGB PNGs)
METHODS = (
    ("EOTF Strategy 1", "EOTF Strategy 1 (Adobe RGB primaries)", BASELINES / "paper_strategy1_adobe"),
    ("PIC-Gamut", "PIC-Gamut", CMP / "pic_v2"),
)

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8})

ADOBE_TO_XYZ = np.array([[.5767309, .1855540, .1881852],
                         [.2973769, .6273491, .0752741],
                         [.0270343, .0706872, .9911085]])
XYZ_TO_SRGB = np.linalg.inv(np.array([[.4124564, .3575761, .1804375],
                                      [.2126729, .7151522, .0721750],
                                      [.0193339, .1191920, .9503041]]))


def adobe_to_srgb_display(adobe: np.ndarray) -> np.ndarray:
    """Encoded Adobe RGB in [0,1] -> encoded sRGB in [0,1] for display."""
    lin = np.clip(adobe, 0, 1) ** (563.0 / 256.0)
    srgb = np.clip(lin @ (XYZ_TO_SRGB @ ADOBE_TO_XYZ).T, 0, 1)
    return np.where(srgb <= .0031308, 12.92 * srgb, 1.055 * srgb ** (1 / 2.4) - .055).astype(np.float32)


def flip_map(target: np.ndarray, generated: np.ndarray) -> tuple[np.ndarray, float]:
    import flip_evaluator as flip
    error, mean, _ = flip.evaluate(
        np.ascontiguousarray(target, dtype=np.float32),
        np.ascontiguousarray(generated, dtype=np.float32), "LDR",
        inputsRGB=True, applyMagma=False, computeMeanError=True,
        parameters={"ppd": 67.0})
    error = np.asarray(error, dtype=np.float32)
    if error.ndim == 3:
        error = error[..., 0]
    return error, float(mean)


def shrink(arr: np.ndarray, width: int) -> np.ndarray:
    """Area-average downsampling of a float image (HxW or HxWx3)."""
    h, w = arr.shape[:2]
    size = (width, round(h * width / w))
    if arr.ndim == 2:
        return np.asarray(Image.fromarray(arr, "F").resize(size, Image.Resampling.BOX))
    return np.stack([np.asarray(Image.fromarray(arr[..., c], "F").resize(size, Image.Resampling.BOX))
                     for c in range(3)], axis=-1)


def full_resolution_pdf(path: Path, stem: str, target_disp, maps, means):
    h, w = target_disp.shape[:2]
    panel_w, panel_h = 6.0, 6.0 * h / w
    fig = plt.figure(figsize=(3 * panel_w + 1.0, panel_h + 1.1))
    W, H = fig.get_size_inches()
    titles = ["Adobe RGB target (shown in sRGB)"] + [f"{m[0]}  -  mean FLIP {v:.4f}" for m, v in zip(METHODS, means)]
    images = [target_disp] + maps
    for i, (title, img) in enumerate(zip(titles, images)):
        ax = fig.add_axes(((0.15 + i * panel_w) / W, 0.25 / H, (panel_w - 0.1) / W, panel_h / H))
        if img.ndim == 2:
            ax.imshow(img, cmap="magma", vmin=0, vmax=1, interpolation="none")
        else:
            ax.imshow(img, interpolation="none")
        ax.set_axis_off()
        ax.set_title(title, fontsize=13)
    cax = fig.add_axes(((3 * panel_w + 0.2) / W, 0.25 / H, 0.18 / W, panel_h / H))
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="magma"), cax=cax)
    cax.set_ylabel("LDR-FLIP error", fontsize=11)
    fig.suptitle(f"Test image {stem[-4:]}  (native {w}x{h} panels)", fontsize=15, y=0.99)
    fig.savefig(path)
    plt.close(fig)


def paper_figure(path: Path, rows):
    """rows: list of (stem, target_small, [map_small...], [mean...])."""
    n = len(rows)
    left, right, top, bottom, gap = 0.32, 0.08, 0.22, 0.62, 0.04
    width = 6.8
    panel_w = (width - left - right - 2 * gap) / 3
    h, w = rows[0][1].shape[:2]
    panel_h = panel_w * h / w
    height = top + bottom + n * panel_h + (n - 1) * gap
    fig = plt.figure(figsize=(width, height))
    headers = ["Adobe RGB target"] + [m[0] for m in METHODS]
    for r, (stem, tgt, maps, means) in enumerate(rows):
        y = height - top - (r + 1) * panel_h - r * gap
        for c, img in enumerate([tgt] + maps):
            x = left + c * (panel_w + gap)
            ax = fig.add_axes((x / width, y / height, panel_w / width, panel_h / height))
            if img.ndim == 2:
                ax.imshow(img, cmap="magma", vmin=0, vmax=1, interpolation="none")
                ax.text(0.98, 0.04, f"{means[c - 1]:.3f}", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7, color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
            else:
                ax.imshow(img, interpolation="none")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title(headers[c], fontsize=8, pad=3)
                ax.text(0.0, 1.0, "abc"[c], transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=9, fontweight="bold")  # panel letter (journal style)
        fig.text((left - 0.08) / width, (y + panel_h / 2) / height, stem[-4:], rotation=90,
                 ha="center", va="center", fontsize=8)
    cax = fig.add_axes(((left + panel_w + gap) / width, 0.36 / height, (2 * panel_w + gap) / width, 0.08 / height))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="magma"), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("LDR-FLIP error (0 = identical to target)", fontsize=7, labelpad=1)
    fig.savefig(path)
    plt.close(fig)


def main():
    from data.dataset import _read_rgb
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    targets = sorted((CMP / "target").glob("*.tif"))
    rows, records = [], []
    for tpath in targets:
        stem = tpath.stem
        target, _ = _read_rgb(tpath, "Adobe RGB (1998)", target=True)
        target = np.clip(target, 0, 1)
        target_disp = adobe_to_srgb_display(target)
        maps, means = [], []
        for label, csv_label, folder in METHODS:
            generated, _ = _read_rgb(folder / f"{stem}.png", "Adobe RGB (1998)", target=False)
            error, mean = flip_map(target, generated)
            maps.append(error); means.append(mean)
            records.append({"image": stem, "method": csv_label, "flip": mean})
            print(f"{stem} {label}: mean FLIP {mean:.4f}", flush=True)
        full_resolution_pdf(FULL_DIR / f"{stem}.pdf", stem, target_disp, maps, means)
        rows.append((stem, shrink(target_disp, PAPER_PX), [shrink(m, PAPER_PX) for m in maps], means))
        del maps, target, target_disp
    with open(FULL_DIR / "flip_means.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "method", "flip"])
        writer.writeheader(); writer.writerows(records)
    import pickle
    (FULL_DIR / "paper_rows.pkl").write_bytes(pickle.dumps(rows))  # lets the paper figure be re-laid out quickly
    half = (len(rows) + 1) // 2
    paper_figure(PAPER_DIR / "flip_maps_test_a.pdf", rows[:half])
    paper_figure(PAPER_DIR / "flip_maps_test_b.pdf", rows[half:])
    print("done", flush=True)


if __name__ == "__main__":
    main()
