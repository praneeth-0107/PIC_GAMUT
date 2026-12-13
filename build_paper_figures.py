"""Build the research-paper result figures as PDFs in the shared pdf_figures format.

Writes to research_paper/figures/:
  (qualitative_comparison.pdf and flip_maps.pdf: build_comparison_figures.py)
  (FLIP maps of all test images: generate_flip_pdfs.py)
  gamut_0004.pdf              - gamut-spreading sheet for 0004 (input/target/PIC-Gamut)

Run from the codex folder after the baselines and FLIP results exist.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import pdf_figures
from pdf_figures import load_rgb, psnr, save_comparison_pdf, save_gamut_pdf, save_grid_pdf

# Paper figures print at a few inches wide; 1000 px per panel is >300 dpi and keeps files small.
pdf_figures.MAX_PANEL_PX = 1000
# Scientific Reports: display items on a white background without decorative boxing.
# (Overridden here so the shared pdf_figures.py stays identical across projects.)
pdf_figures.PAGE_BG = "#ffffff"
pdf_figures.CARD_EDGE = "#ffffff"

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_paper" / "figures"
CMP = ROOT / "outputs" / "comparison"
BASE = ROOT.parent / "traditional_mapping" / "results" / "image_model" / "comparison"
QUALITATIVE = ("Canon1DsMkIII_0095", "Canon1DsMkIII_0029", "Canon1DsMkIII_0014")
FLIP_IMAGE = "Canon1DsMkIII_0095"
GAMUT_IMAGE = "Canon1DsMkIII_0004"
PIC = CMP / "pic_v2"  # PIC-Gamut (five-field model) full-resolution outputs


def flip_map(method: str, generated: Path, stem: str) -> tuple[Path, float]:
    """LDR-FLIP map computed exactly as in evaluate_fair_comparison.py (16-bit target,
    67 ppd), so the values printed on the figure match the paper's per-image table."""
    import flip_evaluator as flip
    from data.dataset import _read_rgb
    target, _ = _read_rgb(CMP / "target" / f"{stem}.tif", "Adobe RGB (1998)", target=True)
    test, _ = _read_rgb(generated, "Adobe RGB (1998)", target=False)
    error_map, mean_error, _ = flip.evaluate(
        np.ascontiguousarray(np.clip(target, 0, 1), dtype=np.float32),
        np.ascontiguousarray(test, dtype=np.float32), "LDR",
        inputsRGB=True, applyMagma=True, computeMeanError=True, parameters={"ppd": 67.0})
    path = CMP / "fair_comparison" / f"{stem}_{method}.flip.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((error_map.clip(0, 1) * 255).astype("uint8")).save(path)
    return path, float(mean_error)


def gamut_figure(path, specs):
    """Figure 4 at its printed width (6.32 in): images (a-c) above chromaticity plots (d-f)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from pdf_figures import (ADOBE_COLOR, ADOBE_PRIMARIES, CHROMA_SAMPLE, LOCUS, SRGB_COLOR,
                             SRGB_PRIMARIES, _limit, _locus_color, rgb_to_xy)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    W, left, gap, top = 6.32, 0.42, 0.12, 0.2
    pw = (W - left - 0.03 - 2 * gap) / 3
    ih, ch = pw * 2 / 3, pw * 0.9 / 0.8
    H = top + ih + 0.28 + ch + 0.4
    fig = plt.figure(figsize=(W, H), facecolor="white")

    def label(ax, letter, text):
        for t, x, kw in ((letter, 0, dict(fontsize=9, fontweight="bold")), (text, 9, dict(fontsize=8))):
            ax.annotate(t, (0, 1), xycoords="axes fraction", xytext=(x, 4), textcoords="offset points",
                        ha="left", va="baseline", annotation_clip=False, **kw)

    for c, (name, source, space) in enumerate(specs):
        raw, display = load_rgb(source)
        x = (left + c * (pw + gap)) / W
        ax = fig.add_axes((x, (H - top - ih) / H, pw / W, ih / H))
        ax.imshow(np.asarray(_limit(display)), interpolation="none", aspect="auto")
        ax.set_axis_off()
        label(ax, "abc"[c], name)
        ax = fig.add_axes((x, 0.4 / H, pw / W, ch / H))
        size = (CHROMA_SAMPLE, CHROMA_SAMPLE)
        enc = np.asarray(raw.resize(size, Image.Resampling.BILINEAR), np.uint8)
        shown = np.asarray(display.resize(size, Image.Resampling.BILINEAR), np.uint8)
        xx, yy, ok = rgb_to_xy(enc, space)
        ok = ok.ravel()
        ax.scatter(xx.ravel()[ok], yy.ravel()[ok], c=shown.reshape(-1, 3)[ok] / 255.0, s=.35,
                   marker=".", linewidths=0, rasterized=True, zorder=2)
        segs = [((a[1], a[2]), (b[1], b[2])) for a, b in zip(LOCUS[:-1], LOCUS[1:])]
        ax.add_collection(LineCollection(segs, colors=[_locus_color((a[0] + b[0]) / 2) for a, b in
                                                       zip(LOCUS[:-1], LOCUS[1:])], linewidths=1.2, zorder=3))
        ax.plot([LOCUS[-1][1], LOCUS[0][1]], [LOCUS[-1][2], LOCUS[0][2]], color="#8d24bd", lw=1.2, zorder=3)
        for prim, color, n in ((SRGB_PRIMARIES, SRGB_COLOR, "sRGB"), (ADOBE_PRIMARIES, ADOBE_COLOR, "Adobe RGB")):
            pts = np.array([*prim, prim[0]])
            ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.2, label=n, zorder=4)
        ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.9)
        ax.set_xticks([0, .2, .4, .6]); ax.set_yticks([0, .2, .4, .6, .8])
        ax.set_xticklabels(["0", "0.2", "0.4", "0.6"]); ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"] if c == 0 else [])
        ax.tick_params(labelsize=8, width=1, length=3, pad=2)
        for s in ax.spines.values():
            s.set_linewidth(1); s.set_color("black")
        ax.set_xlabel("CIE x", fontsize=8, labelpad=1)
        if c == 0:
            ax.set_ylabel("CIE y", fontsize=8, labelpad=2)
        ax.legend(loc="upper right", fontsize=8, frameon=False, handlelength=1.2, borderaxespad=0.2, handletextpad=0.5)
        label(ax, "def"[c], name)
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
    return path


def main():
    # 1. Qualitative grid and the single-image FLIP figure are written by
    #    build_comparison_figures.py (six methods, print-size layout).

    # 2. FLIP maps of all test images are written by generate_flip_pdfs.py.
    if False:  # legacy single-image figure (0095, PIC-Gamut two-field variant)
      panels = []
      for label, method, png in (("EOTF Strategy 1", "paper_strategy1", BASE / "paper_strategy1" / f"{FLIP_IMAGE}.png"),
                               ("PIC-Gamut (ours)", "pic_gamut", CMP / "generated" / f"{FLIP_IMAGE}.png")):
          path, mean = flip_map(method, png, FLIP_IMAGE)
          panels.append((label, path, f"mean FLIP {mean:.3f}"))
          print(label, round(mean, 4))
      print(save_comparison_pdf(OUT / "flip_maps.pdf", panels))

    # 3. Gamut spreading
    target, generated = CMP / "target" / f"{GAMUT_IMAGE}.tif", PIC / f"{GAMUT_IMAGE}.png"
    print(gamut_figure(OUT / "gamut_0004.pdf", (
        ("sRGB input", CMP / "input" / f"{GAMUT_IMAGE}.JPG", "srgb"),
        ("Adobe RGB target", target, "adobe"),
        ("PIC-Gamut output", generated, "adobe"))))


if __name__ == "__main__":
    main()
