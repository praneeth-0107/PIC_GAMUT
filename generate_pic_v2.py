"""Full-resolution test outputs of PIC-Gamut (five fields).

Same protocol as generate_direct_unet.py: 512 px tiles with 64 px context on the ten test
images at native 5616x3744, 8-bit Adobe RGB PNGs (clipped, Adobe RGB ICC profile) written to
outputs/comparison/pic_v2/, and the pre-clip out-of-gamut rate measured on the unclipped
linear Adobe RGB values of the display model (the same strict [0, 1] test as for PIC-Gamut (two-field)).

Usage:  python generate_pic_v2.py [--checkpoint outputs/pic_v2/best.pt]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.dataset import _read_rgb
from inference import load_model
from models.display_model import apply_fields

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "comparison" / "pic_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "pic_v2" / "best.pt"))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    a = ap.parse_args()
    model = load_model(a.checkpoint)
    if model["arch"] != "pic_v2":
        raise SystemExit(f"Expected a pic_v2 checkpoint, got {model['arch']!r}")
    net, display, device = model["net"], model["display"], model["device"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted((ROOT / "dataset_split" / "test" / "input").iterdir()):
        x, _ = _read_rgb(p, "sRGB IEC61966-2.1")
        h, w = x.shape[:2]
        out = np.empty((h, w, 3), np.uint8); oog = 0
        with torch.no_grad():
            for y0 in range(0, h, a.tile):
                for x0 in range(0, w, a.tile):
                    y1, x1 = min(y0 + a.tile, h), min(x0 + a.tile, w)
                    iy0, iy1 = max(0, y0 - a.overlap), min(h, y1 + a.overlap)
                    ix0, ix1 = max(0, x0 - a.overlap), min(w, x1 + a.overlap)
                    patch = torch.from_numpy(x[iy0:iy1, ix0:ix1].transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
                    mapped, aux = apply_fields(display, patch, net(patch))
                    sl = (slice(None), slice(y0 - iy0, y1 - iy0), slice(x0 - ix0, x1 - ix0))
                    lin = aux["linear_target"][0][sl]
                    oog += int(((lin < 0) | (lin > 1)).any(dim=0).sum())
                    out[y0:y1, x0:x1] = (mapped[0][sl].clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(OUT / f"{p.stem}.png", icc_profile=model["icc"])
        rows.append({"method": "pic_v2", "image": p.stem, "pixels": h * w,
                     "out_of_gamut_pct_preclip": 100.0 * oog / (h * w)})
        print(f"{p.stem}: OOG before clipping {100.0 * oog / (h * w):.4f}%", flush=True)
    with (OUT / "pic_v2_oog_preclip.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
