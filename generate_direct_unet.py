"""Full-resolution test outputs of the parameter-matched direct U-Net baseline.

Uses the same tiling as PIC-Gamut (512 px tiles, 64 px overlap) on the ten test images at
native 5616x3744, writes 8-bit Adobe RGB PNGs (clipped, Adobe RGB ICC profile) to
outputs/comparison/direct_unet/, and records the pre-clip out-of-gamut rate: a pixel is out of
gamut when any unclipped output channel lies outside [0, 1] (the same strict test used for
PIC-Gamut; the Adobe RGB encoding is monotonic, so this equals the linear-value test).

Usage:  python generate_direct_unet.py [--checkpoint outputs/direct_unet/best.pt]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.dataset import _read_rgb
from inference import load_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "comparison" / "direct_unet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "direct_unet" / "best.pt"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    a = ap.parse_args()
    model = load_model(a.checkpoint)
    if model["arch"] != "direct_unet":
        raise SystemExit(f"Expected a direct_unet checkpoint, got {model['arch']!r}")
    net, device = model["net"], model["device"]
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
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
                    raw = net(patch)[0, :, y0 - iy0:y1 - iy0, x0 - ix0:x1 - ix0]
                    oog += int(((raw < 0) | (raw > 1)).any(dim=0).sum())
                    out[y0:y1, x0:x1] = (raw.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(out_dir / f"{p.stem}.png", icc_profile=model["icc"])
        rows.append({"method": "direct_unet", "image": p.stem, "pixels": h * w,
                     "out_of_gamut_pct_preclip": 100.0 * oog / (h * w)})
        print(f"{p.stem}: OOG before clipping {100.0 * oog / (h * w):.4f}%", flush=True)
    with (out_dir / "direct_unet_oog_preclip.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
