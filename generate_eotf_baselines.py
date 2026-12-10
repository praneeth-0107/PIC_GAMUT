"""Generate the non-learned baselines for the held-out test inputs at full resolution.

Deterministic simulations, not learned models. Methods:

* ``paper_strategy1`` / ``paper_strategy2`` - the EOTF strategies of Liu et al.
  exactly as published: BT.2020 display primaries with power-law EOTFs
  (2.2/2.2/2.2 and 2.2/2.8/2.8). The simulated display XYZ is encoded as
  Adobe RGB (1998).
* ``paper_strategy1_adobe`` / ``paper_strategy2_adobe`` - the same EOTFs, but
  with Adobe RGB (1998) display primaries, so the baseline targets the same
  gamut as the reference images (fairness control requested in review).
* ``colorimetric`` - plain colorimetric sRGB -> Adobe RGB (1998) conversion
  (sRGB EOTF, D65 matrices, Adobe RGB encoding), the neutral reference.

Outputs are full-resolution 8-bit PNGs with the Adobe RGB ICC profile embedded.
Metrics are NOT computed here: every method, including PIC-Gamut, is scored by
the single shared evaluator ``evaluate_fair_comparison.py``. The only
number recorded here is the pre-clip out-of-gamut rate, which needs the
unclipped linear values (``baseline_oog_preclip.csv``).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image



ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "dataset_split" / "test"
COMPARE = ROOT / "outputs" / "comparison" / "baselines"
INPUT_DIR = SPLIT / "input"
TARGET_DIR = SPLIT / "target"

# CIE XYZ matrices using D65 white, RGB primaries from the paper / ICC spaces.
BT2020_TO_XYZ = np.array([
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0000000, 0.0280727, 1.0609851],
], dtype=np.float64)
XYZ_TO_ADOBE = np.linalg.inv(np.array([
    [0.5767309, 0.1855540, 0.1881852],
    [0.2973769, 0.6273491, 0.0752741],
    [0.0270343, 0.0706872, 0.9911085],
], dtype=np.float64))
ADOBE_TO_XYZ = np.linalg.inv(XYZ_TO_ADOBE)
SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
ADOBE_GAMMA = 563 / 256

# name -> (EOTF: per-channel gamma or "srgb", display primaries -> XYZ matrix)
METHODS = {
    "paper_strategy1": (np.array([2.2, 2.2, 2.2]), BT2020_TO_XYZ),
    "paper_strategy2": (np.array([2.2, 2.8, 2.8]), BT2020_TO_XYZ),
    "paper_strategy1_adobe": (np.array([2.2, 2.2, 2.2]), ADOBE_TO_XYZ),
    "paper_strategy2_adobe": (np.array([2.2, 2.8, 2.8]), ADOBE_TO_XYZ),
    "colorimetric": ("srgb", SRGB_TO_XYZ),
}


def get_target(stem: str) -> Path:
    for suffix in (".tif", ".tiff", ".png"):
        candidate = TARGET_DIR / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No target found for {stem} in {TARGET_DIR}")


def simulate(encoded_srgb: np.ndarray, eotf, primaries_to_xyz: np.ndarray, rows: int = 512):
    """Return clipped Adobe RGB bytes and the pre-clip out-of-gamut pixel count.

    Processed in row chunks to keep memory low on 21-megapixel images.
    """
    out = np.empty_like(encoded_srgb, dtype=np.uint8)
    oog = 0
    matrix = (XYZ_TO_ADOBE @ primaries_to_xyz).T
    for top in range(0, encoded_srgb.shape[0], rows):
        signal = encoded_srgb[top:top + rows].astype(np.float64) / 255.0
        if isinstance(eotf, str):  # sRGB piecewise EOTF
            linear = np.where(signal <= 0.04045, signal / 12.92,
                              ((signal + 0.055) / 1.055) ** 2.4)
        else:  # the paper's per-channel power-law EOTF
            linear = np.power(signal, eotf.reshape(1, 1, 3))
        adobe_linear = linear @ matrix
        oog += int(np.any((adobe_linear < -1e-6) | (adobe_linear > 1 + 1e-6), axis=-1).sum())
        encoded = np.power(np.clip(adobe_linear, 0.0, 1.0), 1.0 / ADOBE_GAMMA)
        out[top:top + rows] = np.round(encoded * 255.0).astype(np.uint8)
    return out, oog


def main():
    rows = []
    inputs = sorted(INPUT_DIR.glob("*.JPG"))
    for method, (eotf, primaries) in METHODS.items():
        out_dir = COMPARE / method
        out_dir.mkdir(parents=True, exist_ok=True)
        total_oog = total_pixels = 0
        for input_path in inputs:
            stem = input_path.stem
            target_path = get_target(stem)
            with Image.open(target_path) as target_image:
                target_size = target_image.size
                icc = target_image.info.get("icc_profile")
            source = np.asarray(Image.open(input_path).convert("RGB"))
            if target_size != (source.shape[1], source.shape[0]):
                raise ValueError(f"Input/target size mismatch for {stem}")
            output, oog = simulate(source, eotf, primaries)
            Image.fromarray(output, "RGB").save(out_dir / f"{stem}.png", icc_profile=icc)
            pixels = source.shape[0] * source.shape[1]
            total_oog += oog
            total_pixels += pixels
            rows.append({"method": method, "image": stem, "pixels": pixels,
                         "out_of_gamut_pct_preclip": 100.0 * oog / pixels})
            print(f"{method} {stem}: OOG before clipping {100.0 * oog / pixels:.3f}%", flush=True)
        rows.append({"method": method, "image": "ALL_PIXELS", "pixels": total_pixels,
                     "out_of_gamut_pct_preclip": 100.0 * total_oog / total_pixels})

    with (COMPARE / "baseline_oog_preclip.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(METHODS)} full-resolution baseline sets under {COMPARE}")


if __name__ == "__main__":
    main()
