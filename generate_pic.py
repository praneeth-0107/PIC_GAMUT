"""Full-resolution test outputs of a PIC-Gamut model or of a global (spatially constant) baseline.

Either --checkpoint (a pic / pic_v2 network) or --global-json (constant fields written by
fit_global_baseline.py) drives the same display model, with the final boundary projection.
512 px tiles with 64 px context on the ten test images at native 5616x3744; 8-bit Adobe RGB
PNGs (clipped, Adobe RGB ICC profile) are written to --out, and the pre-clip out-of-gamut rate
(strict [0, 1] test) and largest excess on the unclipped linear Adobe RGB values to
<out>/<label>_oog_preclip.csv.

Usage:
  python generate_pic.py --checkpoint outputs/pic_v2/best.pt --out outputs/comparison/pic_v2 --label pic_v2
  python generate_pic.py --global-json outputs/global/global_chroma.json --out outputs/comparison/global_chroma --label global_chroma
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.dataset import _read_rgb
from inference import load_model
from models.display_model import DisplayModel, apply_fields

ROOT = Path(__file__).resolve().parent


def constant_fields(params, shape):
    """Spatially constant fields (already bounded) for a batch of shape (1, 3, h, w)."""
    h, w = shape[-2:]
    full = lambda v: torch.full((1, 1, h, w), float(v))
    return {"eotf": full(params.get("eotf", 0.0)), "curvature": full(params.get("curvature", 0.0)),
            "lightness": full(params.get("lightness", 0.0)), "chroma_gain": full(params.get("chroma_gain", 0.0)),
            "hue": full(params.get("hue", 0.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--global-json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    a = ap.parse_args()
    if bool(a.checkpoint) == bool(a.global_json):
        raise SystemExit("Give exactly one of --checkpoint or --global-json")
    if a.checkpoint:
        model = load_model(a.checkpoint)
        if model["arch"] not in ("pic", "pic_v2"):
            raise SystemExit(f"Expected a pic or pic_v2 checkpoint, got {model['arch']!r}")
        net, display, icc = model["net"], model["display"], model["icc"]
        predict = lambda patch: net(patch)
    else:
        params = json.loads(Path(a.global_json).read_text())["fields"]
        display = DisplayModel()
        with Image.open(next((ROOT / "dataset_split" / "train" / "target").glob("*.tif"))) as ref:
            icc = ref.info.get("icc_profile")
        predict = lambda patch: constant_fields(params, patch.shape)
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted((ROOT / "dataset_split" / "test" / "input").iterdir()):
        x, _ = _read_rgb(p, "sRGB IEC61966-2.1")
        h, w = x.shape[:2]
        out = np.empty((h, w, 3), np.uint8); oog = 0; max_excess = 0.0
        with torch.no_grad():
            for y0 in range(0, h, a.tile):
                for x0 in range(0, w, a.tile):
                    y1, x1 = min(y0 + a.tile, h), min(x0 + a.tile, w)
                    iy0, iy1 = max(0, y0 - a.overlap), min(h, y1 + a.overlap)
                    ix0, ix1 = max(0, x0 - a.overlap), min(w, x1 + a.overlap)
                    patch = torch.from_numpy(x[iy0:iy1, ix0:ix1].transpose(2, 0, 1).copy()).unsqueeze(0)
                    mapped, aux = apply_fields(display, patch, predict(patch))
                    sl = (slice(None), slice(y0 - iy0, y1 - iy0), slice(x0 - ix0, x1 - ix0))
                    lin = aux["linear_target"][0][sl]
                    excess = torch.maximum(-lin, lin - 1).amax(dim=0)
                    oog += int((excess > 0).sum()); max_excess = max(max_excess, float(excess.max()))
                    out[y0:y1, x0:x1] = (mapped[0][sl].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(out).save(out_dir / f"{p.stem}.png", icc_profile=icc)
        rows.append({"method": a.label, "image": p.stem, "pixels": h * w,
                     "out_of_gamut_pct_preclip": 100.0 * oog / (h * w), "max_excess": max(max_excess, 0.0)})
        print(f"{p.stem}: OOG before clipping {100.0 * oog / (h * w):.4f}%  max excess {max(max_excess, 0.0):.2e}", flush=True)
    with (out_dir / f"{a.label}_oog_preclip.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
