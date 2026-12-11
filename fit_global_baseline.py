"""Global (spatially constant) baselines for review item 1.

Fits, on the 90 training and validation pairs only, constant values of the PIC-Gamut fields
and runs them through exactly the same display model as PIC-Gamut (boundary search, soft
compression, final boundary projection):

* global_chroma : one global chroma gain 2**g (all other fields neutral), chosen by a grid
  search over g in [-0.5, 0.5] (the bound of the learned field) minimising mean CIEDE2000;
* global_fields : all five fields as global constants (EOTF exponent, curvature, lightness
  offset, chroma gain, hue rotation), within the same bounds as the network, fitted with Adam
  on mean CIEDE2000 and started from the global_chroma solution.

Pixels: a fixed random sample of 40,000 pixels per pair (seed 0), 3.6 million in total.
Writes outputs/global/global_chroma.json and outputs/global/global_fields.json.
Usage: python fit_global_baseline.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from data.dataset import _read_rgb
from losses import xyz_to_lab
from models.display_model import DisplayModel
from utils.color_utils import adobe_to_linear, linear_adobe_to_xyz, delta_e_2000

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "global"
BOUNDS = {"eotf": 0.15, "curvature": 0.12, "lightness": 0.08, "chroma_gain": 0.5, "hue": 0.10}
PER_IMAGE = 40_000


def load_pixels():
    rng = np.random.default_rng(0); xs, ts = [], []
    for split in ("train", "val"):
        for p in sorted((ROOT / "dataset_split" / split / "input").iterdir()):
            tp = next((ROOT / "dataset_split" / split / "target").glob(p.stem + ".*"))
            x, _ = _read_rgb(p, "sRGB IEC61966-2.1")
            t, _ = _read_rgb(tp, "Adobe RGB (1998)", target=True)
            idx = rng.choice(x.shape[0] * x.shape[1], PER_IMAGE, replace=False)
            xs.append(x.reshape(-1, 3)[idx]); ts.append(np.clip(t.reshape(-1, 3)[idx], 0, 1))
            print(f"loaded {split}/{p.stem}", flush=True)
    to_t = lambda a: torch.from_numpy(np.concatenate(a).astype(np.float32)).T.reshape(1, 3, -1, 1)
    return to_t(xs), to_t(ts)


def target_lab(t):
    return xyz_to_lab(linear_adobe_to_xyz(adobe_to_linear(t)))


def mean_de(display, x, tlab, fields, chunk=400_000):
    total = 0.0; n = x.shape[2]
    with torch.no_grad():
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            f = {k: v.expand(1, 1, x[:, :, sl].shape[2], 1) for k, v in fields.items()}
            out, _ = display(x[:, :, sl], f["eotf"], f["curvature"], lightness=f["lightness"],
                             chroma_gain=f["chroma_gain"], hue=f["hue"])
            lab = xyz_to_lab(linear_adobe_to_xyz(adobe_to_linear(out)))
            total += float(delta_e_2000(lab, tlab[:, :, sl]).sum())
    return total / n


def bounded(raw):
    return {k: (BOUNDS[k] * torch.tanh(raw[k])).view(1, 1, 1, 1) for k in BOUNDS}


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    x, t = load_pixels(); tlab = target_lab(t)
    display = DisplayModel()
    zero = {k: torch.zeros(1, 1, 1, 1) for k in BOUNDS}
    base = mean_de(display, x, tlab, zero)
    print(f"neutral fields (straight compression): dE00={base:.4f}", flush=True)

    # 1) global chroma gain by grid search
    grid = []
    for g in np.round(np.arange(-0.5, 0.5001, 0.02), 3):
        f = dict(zero); f["chroma_gain"] = torch.full((1, 1, 1, 1), float(g))
        grid.append((float(g), mean_de(display, x, tlab, f)))
        print(f"g={g:+.2f} gain={2**g:.3f} dE00={grid[-1][1]:.4f}", flush=True)
    g_best, de_best = min(grid, key=lambda r: r[1])
    lo, hi = g_best - 0.02, g_best + 0.02
    for g in np.linspace(lo, hi, 9):
        g = float(np.clip(g, -0.5, 0.5)); f = dict(zero); f["chroma_gain"] = torch.full((1, 1, 1, 1), g)
        d = mean_de(display, x, tlab, f)
        if d < de_best: g_best, de_best = g, d
    chroma = {"fields": {"chroma_gain": g_best}, "chroma_scale": 2 ** g_best, "train_val_delta_e00": de_best,
              "neutral_train_val_delta_e00": base, "grid": grid}
    (OUT / "global_chroma.json").write_text(json.dumps(chroma, indent=2))
    print(f"best global chroma gain: g={g_best:+.4f} (x{2**g_best:.4f}) dE00={de_best:.4f}", flush=True)

    # 2) all five fields as global constants (Adam on minibatches, started from the chroma solution)
    raw = {k: torch.zeros(1, requires_grad=True) for k in BOUNDS}
    with torch.no_grad():
        raw["chroma_gain"].fill_(math.atanh(g_best / BOUNDS["chroma_gain"]))
    opt = torch.optim.Adam(raw.values(), lr=0.03)
    n = x.shape[2]; gen = torch.Generator().manual_seed(0)
    for it in range(300):
        idx = torch.randint(0, n, (100_000,), generator=gen)
        xb, tb = x[:, :, idx], tlab[:, :, idx]
        f = {k: v.expand(1, 1, xb.shape[2], 1) for k, v in bounded(raw).items()}
        out, _ = display(xb, f["eotf"], f["curvature"], lightness=f["lightness"], chroma_gain=f["chroma_gain"], hue=f["hue"])
        loss = delta_e_2000(xyz_to_lab(linear_adobe_to_xyz(adobe_to_linear(out))), tb).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 25 == 0 or it == 299:
            vals = {k: round(float(v), 4) for k, v in bounded(raw).items()}
            print(f"iter {it}: batch dE00={float(loss):.4f} {vals}", flush=True)
    fields = {k: float(v) for k, v in bounded(raw).items()}
    de_all = mean_de(display, x, tlab, {k: torch.full((1, 1, 1, 1), v) for k, v in fields.items()})
    (OUT / "global_fields.json").write_text(json.dumps(
        {"fields": fields, "exponent": 1 + fields["eotf"], "chroma_scale": 2 ** fields["chroma_gain"],
         "train_val_delta_e00": de_all, "neutral_train_val_delta_e00": base}, indent=2))
    print(f"global five fields: {fields} dE00={de_all:.4f}", flush=True)


if __name__ == "__main__":
    main()
