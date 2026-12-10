"""Figure 2 (qualitative comparison) and the single-image FLIP figure of the paper.

Both figures are drawn at their printed size (7.0 in wide) so that 8 pt labels stay 8 pt in the
paper, on a white background with bold panel letters (Scientific Reports figure style).

  research_paper/figures/qualitative_comparison.pdf
      rows: test images 0095, 0029, 0014; columns: a sRGB input, b EOTF Strategy 1,
      c EOTF Strategy 2 (both with Adobe RGB primaries), d Direct U-Net, e PIC-Gamut,
      f Adobe RGB target. All panels converted to sRGB for display.
  research_paper/figures/flip_maps.pdf
      test image 0095: a Adobe RGB target, LDR-FLIP maps of b EOTF Strategy 1, c EOTF
      Strategy 2, d Direct U-Net, e PIC-Gamut, on one 0-1 magma scale. FLIP is computed exactly
      as in evaluate_fair_comparison.py (native resolution, 16-bit target, 67 ppd) and the
      means are checked against outputs/comparison/fair_comparison/per_image.csv.

Usage: python build_comparison_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from generate_flip_pdfs import adobe_to_srgb_display, flip_map, shrink  # noqa: E402

ROOT = Path(__file__).resolve().parent
CMP = ROOT / "outputs" / "comparison"
BASE = ROOT / "outputs" / "comparison" / "baselines"
OUT = ROOT / "research_paper" / "figures"
QUALITATIVE = ("Canon1DsMkIII_0095", "Canon1DsMkIII_0029", "Canon1DsMkIII_0014")
FLIP_IMAGE = "Canon1DsMkIII_0095"
# (column label, label in per_image.csv, folder of full-resolution Adobe RGB PNGs)
METHODS = (
    ("EOTF Strategy 1", "EOTF Strategy 1 (Adobe RGB primaries)", BASE / "paper_strategy1_adobe"),
    ("EOTF Strategy 2", "EOTF Strategy 2 (Adobe RGB primaries)", BASE / "paper_strategy2_adobe"),
    ("Direct U-Net", "Direct U-Net (parameter-matched)", CMP / "direct_unet"),
    ("PIC-Gamut", "PIC-Gamut", CMP / "pic_v2"),
)
WIDTH_IN = 7.0
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8})


def read_adobe(path):
    from data.dataset import _read_rgb
    arr, _ = _read_rgb(path, "Adobe RGB (1998)", target=str(path).endswith(".tif"))
    return np.clip(arr, 0, 1)


def read_srgb(path):
    from data.dataset import _read_rgb
    arr, _ = _read_rgb(path, "sRGB IEC61966-2.1", target=False)
    return arr


def panel(fig, rect, img, letter=None, title=None, cmap=None):
    ax = fig.add_axes(rect)
    if cmap:
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="none")
    else:
        ax.imshow(np.clip(img, 0, 1), interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2)
    if letter:
        ax.text(0.0, 1.0, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=9,
                fontweight="bold")
    return ax


def qualitative():
    px = 700  # embedded panel width: ~630 dpi at the printed panel width
    cols = ["sRGB input"] + [m[0] for m in METHODS] + ["Adobe RGB target"]
    n_c, n_r = len(cols), len(QUALITATIVE)
    left, right, top, bottom, gap = 0.2, 0.03, 0.2, 0.05, 0.03
    pw = (WIDTH_IN - left - right - (n_c - 1) * gap) / n_c
    ph = pw * 2 / 3
    H = top + bottom + n_r * ph + (n_r - 1) * gap
    fig = plt.figure(figsize=(WIDTH_IN, H))
    for r, stem in enumerate(QUALITATIVE):
        imgs = [read_srgb(CMP / "input" / f"{stem}.JPG")]
        imgs += [adobe_to_srgb_display(read_adobe(m[2] / f"{stem}.png")) for m in METHODS]
        imgs += [adobe_to_srgb_display(read_adobe(CMP / "target" / f"{stem}.tif"))]
        y = H - top - (r + 1) * ph - r * gap
        for c, img in enumerate(imgs):
            x = left + c * (pw + gap)
            panel(fig, (x / WIDTH_IN, y / H, pw / WIDTH_IN, ph / H), shrink(img, px),
                  letter="abcdef"[c] if r == 0 else None, title=cols[c] if r == 0 else None)
        fig.text((left - 0.08) / WIDTH_IN, (y + ph / 2) / H, stem[-4:], rotation=90,
                 ha="center", va="center", fontsize=7.5)
        print("qualitative row", stem, flush=True)
    fig.savefig(OUT / "qualitative_comparison.pdf")
    plt.close(fig)


def flip_figure():
    ref = {(r["method"], r["image"]): float(r["flip"])
           for r in csv.DictReader(open(CMP / "fair_comparison" / "per_image.csv"))}
    target = read_adobe(CMP / "target" / f"{FLIP_IMAGE}.tif")
    px = 1400
    panels = [("Adobe RGB target", shrink(adobe_to_srgb_display(target), px), None)]
    for label, csv_label, folder in METHODS:
        error, mean = flip_map(target, read_adobe(folder / f"{FLIP_IMAGE}.png"))
        expected = ref[(csv_label, FLIP_IMAGE)]
        assert abs(mean - expected) < 1e-6, (label, mean, expected)
        panels.append((f"{label}  (mean {mean:.3f})", shrink(error, px), "magma"))
        print("flip", label, round(mean, 4), flush=True)
    left, right, top, bottom, gap, vgap = 0.03, 0.03, 0.2, 0.05, 0.06, 0.24
    pw = (WIDTH_IN - left - right - 2 * gap) / 3
    ph = pw * 2 / 3
    H = top + bottom + 2 * ph + vgap
    fig = plt.figure(figsize=(WIDTH_IN, H))
    for i, (title, img, cmap) in enumerate(panels):
        r, c = divmod(i, 3)
        x = left + c * (pw + gap)
        y = H - top - (r + 1) * ph - r * vgap
        panel(fig, (x / WIDTH_IN, y / H, pw / WIDTH_IN, ph / H), img, letter="abcde"[i], title=title, cmap=cmap)
    # colour bar in the free sixth slot
    x = left + 2 * (pw + gap) + 0.25 * pw
    cax = fig.add_axes((x / WIDTH_IN, (bottom + 0.45 * ph) / H, 0.5 * pw / WIDTH_IN, 0.06 / H))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="magma"), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("LDR-FLIP error", fontsize=7.5, labelpad=2)
    fig.savefig(OUT / "flip_maps.pdf")
    plt.close(fig)


if __name__ == "__main__":
    qualitative()
    flip_figure()
    print("done", flush=True)
