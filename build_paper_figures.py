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
BASE = ROOT / "outputs" / "comparison" / "baselines"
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


def main():
    # 1. Qualitative grid and the single-image FLIP figure are written by
    #    build_comparison_figures.py (six methods, print-size layout).

    # 2. FLIP maps of all test images are written by generate_flip_pdfs.py.
    if False:  # legacy single-image figure (0095, PIC-Gamut two-field variant)
      panels = []
      for label, method, png in (("EOTF Strategy 1", "paper_strategy1", BASE / "paper_strategy1" / f"{FLIP_IMAGE}.png"),
                               ("PIC-Gamut (two-field)", "pic_gamut", CMP / "generated" / f"{FLIP_IMAGE}.png")):
          path, mean = flip_map(method, png, FLIP_IMAGE)
          panels.append((label, path, f"mean FLIP {mean:.3f}"))
          print(label, round(mean, 4))
      print(save_comparison_pdf(OUT / "flip_maps.pdf", panels))

    # 3. Gamut spreading
    target, generated = CMP / "target" / f"{GAMUT_IMAGE}.tif", PIC / f"{GAMUT_IMAGE}.png"
    score = psnr(load_rgb(target)[0], load_rgb(generated)[0])
    print(save_gamut_pdf(OUT / "gamut_0004.pdf", (
        ("Input sRGB", CMP / "input" / f"{GAMUT_IMAGE}.JPG", "srgb"),
        ("Target Adobe RGB", target, "adobe"),
        ("PIC-Gamut Adobe RGB", generated, "adobe", f"PSNR {score:.2f} dB"))))


if __name__ == "__main__":
    main()
