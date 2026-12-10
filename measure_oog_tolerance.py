"""Pre-clip out-of-gamut rate of the learned models under ONE rule.

For PIC-Gamut (two-field), PIC-Gamut (five fields) and the Direct U-Net, the unclipped linear Adobe RGB output
of every pixel of the ten full-resolution test images is tested (same 512 px tiles with
64 px context as the generators). A pixel is out of gamut if any channel is < -tol or
> 1 + tol. Two tolerances are reported: 0 (strict) and 1e-3 (about 0.1 of an 8-bit code
value near white, i.e. far below what survives 8-bit encoding). The Direct U-Net predicts
encoded values, which are linearised sign-preservingly with the Adobe RGB exponent.

Writes outputs/comparison/oog_tolerance.csv and prints per-model summaries.
Usage: python measure_oog_tolerance.py [--model 0|1|2 --threads N]  (per-model runs write oog_tolerance_<i>.csv)
"""
import csv
from pathlib import Path

import numpy as np
import torch

from data.dataset import _read_rgb
from inference import load_model
from models.display_model import apply_fields

ROOT = Path(__file__).resolve().parent
MODELS = (("PIC-Gamut (two-field)", ROOT / "outputs" / "best.pt"),
          ("PIC-Gamut", ROOT / "outputs" / "pic_v2" / "best.pt"),
          ("Direct U-Net", ROOT / "outputs" / "direct_unet" / "best.pt"))
TOLS = (0.0, 1e-3)
TILE, OVERLAP = 512, 64


def linear_output(model, patch):
    net, display = model["net"], model["display"]
    if model["arch"] in ("direct", "direct_unet"):
        raw = net(patch)
        return raw.sign() * raw.abs().pow(563.0 / 256.0)
    _, aux = apply_fields(display, patch, net(patch))
    return aux["linear_target"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, default=None, help="index into MODELS; default: all")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    models = MODELS if a.model is None else (MODELS[a.model],)
    rows = []
    inputs = sorted((ROOT / "dataset_split" / "test" / "input").iterdir())
    for name, ckpt in models:
        model = load_model(str(ckpt))
        device = model["device"]
        for p in inputs:
            x, _ = _read_rgb(p, "sRGB IEC61966-2.1")
            h, w = x.shape[:2]
            counts = {t: 0 for t in TOLS}
            worst = 0.0
            with torch.no_grad():
                for y0 in range(0, h, TILE):
                    for x0 in range(0, w, TILE):
                        y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
                        iy0, iy1 = max(0, y0 - OVERLAP), min(h, y1 + OVERLAP)
                        ix0, ix1 = max(0, x0 - OVERLAP), min(w, x1 + OVERLAP)
                        patch = torch.from_numpy(x[iy0:iy1, ix0:ix1].transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
                        lin = linear_output(model, patch)[0][:, y0 - iy0:y1 - iy0, x0 - ix0:x1 - ix0]
                        excess = torch.maximum(-lin, lin - 1).amax(dim=0)  # >0 means outside [0,1]
                        worst = max(worst, float(excess.max()))
                        for t in TOLS:
                            counts[t] += int((excess > t).sum())
            row = {"method": name, "image": p.stem, "pixels": h * w, "max_excess_linear": worst}
            for t in TOLS:
                row[f"oog_pct_tol_{t:g}"] = 100.0 * counts[t] / (h * w)
            rows.append(row)
            print(name, p.stem, {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items() if k.startswith(("oog", "max"))}, flush=True)
        for t in TOLS:
            sel = [r for r in rows if r["method"] == name]
            total = sum(r["pixels"] for r in sel)
            pct = sum(r[f"oog_pct_tol_{t:g}"] * r["pixels"] for r in sel) / total
            print(f"SUMMARY {name} tol={t:g}: {pct:.4f}% (images {min(r[f'oog_pct_tol_{t:g}'] for r in sel):.4f}-{max(r[f'oog_pct_tol_{t:g}'] for r in sel):.4f}%)", flush=True)
    out = ROOT / "outputs" / "comparison" / ("oog_tolerance.csv" if a.model is None else f"oog_tolerance_{a.model}.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
