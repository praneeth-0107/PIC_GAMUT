"""Classical OKLab gamut-expansion baselines for sRGB -> Adobe RGB (no learning).

sRGB lies inside Adobe RGB, so gamut *compression* leaves every colour unchanged (it is the
colorimetric conversion). The meaningful classical baselines therefore *expand* chroma towards
the larger Adobe RGB boundary. Both variants work in OKLab and find the sRGB and Adobe RGB
boundaries per pixel by bisection, like PIC-Gamut:

* ``linear``  - linear chroma expansion at constant lightness and hue. Chroma below a knee
  ``k`` (as a fraction of the sRGB boundary) is kept; above it, chroma is stretched linearly so
  that the sRGB boundary maps onto the Adobe RGB boundary.
* ``cusp``    - the same knee expansion, but along the ray from an anchor on the grey axis at
  the Adobe RGB cusp lightness of that hue (cusp-directed mapping, as in Ottosson's OKLab
  gamut mapping), so lightness changes together with chroma.

A strength ``s`` blends between no expansion (s = 0, colorimetric) and full expansion (s = 1).
``k`` and ``s`` are tuned on the 80 training + 10 validation pairs only (images downsampled 8x),
by mean CIEDE2000 against the targets; the test images are never used for tuning. Only
expanding settings (s > 0) are searched, because s = 0 is the colorimetric baseline itself.

Usage (from the codex folder):
    python classical_gma.py tune        # grid search on train+val, writes classical_gma_params.json
    python classical_gma.py generate    # full-resolution test outputs + pre-clip OOG csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.dataset import _read_rgb
from losses import xyz_to_lab
from utils.color_utils import (ADOBE_TO_XYZ, SRGB_TO_XYZ, adobe_to_linear, delta_e_2000,
                               linear_adobe_to_xyz, linear_srgb_to_xyz, linear_to_adobe,
                               oklab_to_xyz, srgb_to_linear, xyz_to_oklab)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_split"
OUT = ROOT / "outputs" / "comparison" / "classical"
PARAMS = OUT / "classical_gma_params.json"
CACHE = OUT / "tuning_cache_8x.npz"
SRGB_PROFILE, ADOBE_PROFILE = "sRGB IEC61966-2.1", "Adobe RGB (1998)"
STEPS = 14                                   # bisection steps (resolution ~3e-5 in OKLab chroma)
MIN_CHROMA = 1e-3                            # below this OKLab chroma a pixel is treated as neutral
KNEES = (0.0, 0.2, 0.4, 0.6, 0.8)
STRENGTHS = (0.25, 0.5, 0.75, 1.0)

INV_SRGB = torch.linalg.inv(torch.tensor(SRGB_TO_XYZ, dtype=torch.float64)).float()
INV_ADOBE = torch.linalg.inv(torch.tensor(ADOBE_TO_XYZ, dtype=torch.float64)).float()


def inside(lab: torch.Tensor, inv: torch.Tensor, tol: float = 0.0) -> torch.Tensor:
    # Strict test, so expanded colours never exceed the +-1e-6 out-of-gamut threshold.
    rgb = torch.einsum("ij,bjhw->bihw", inv.to(lab.dtype), oklab_to_xyz(lab))
    return ((rgb >= -tol) & (rgb <= 1 + tol)).all(dim=1, keepdim=True)


def ray_limit(L0, dL, dC, a_dir, b_dir, inv, hi):
    """Largest u in [0, hi] with (L0 + u dL, u dC) inside the gamut (bisection)."""
    lo = torch.zeros_like(hi)
    for _ in range(STEPS):
        mid = (lo + hi) * 0.5
        C = mid * dC
        ok = inside(torch.cat((L0 + mid * dL, a_dir * C, b_dir * C), 1), inv)
        lo = torch.where(ok, mid, lo); hi = torch.where(ok, hi, mid)
    return lo


def adobe_cusp_table(bins: int = 720) -> torch.Tensor:
    """Lightness of the Adobe RGB cusp (maximum chroma) for each hue bin."""
    h = (torch.arange(bins, dtype=torch.float32) + 0.5) / bins * 2 * math.pi
    Ls = torch.linspace(0.02, 0.98, 97)
    a = torch.cos(h).view(1, 1, 1, bins).expand(1, 1, len(Ls), bins)
    b = torch.sin(h).view(1, 1, 1, bins).expand(1, 1, len(Ls), bins)
    L = Ls.view(1, 1, -1, 1).expand(1, 1, len(Ls), bins)
    cmax = ray_limit(L, torch.zeros_like(L), torch.ones_like(L), a, b, INV_ADOBE, torch.full_like(L, 0.5))
    return Ls[cmax[0, 0].argmax(0)]


CUSP_L = adobe_cusp_table()


def knee(r, g, k):
    """Knee expansion of normalised distance r in (0,1] with boundary ratio g = dst/src."""
    if k >= 1:
        return r
    return torch.where(r <= k, r, k + (r - k) * (g - k) / (1 - k))


def expand(srgb: torch.Tensor, mode: str, k: float, s: float) -> torch.Tensor:
    """sRGB (B,3,H,W) in [0,1] -> unclipped linear Adobe RGB after classical expansion.

    Computed in float64: in float32 the OKLab round trip alone moves white to 1.0000014,
    which would register as out of gamut at the +-1e-6 threshold used for all baselines.
    """
    srgb = srgb.double()
    lab = xyz_to_oklab(linear_srgb_to_xyz(srgb_to_linear(srgb)))
    L, a, b = lab[:, :1], lab[:, 1:2], lab[:, 2:3]
    C = torch.sqrt(a * a + b * b + 1e-12)
    a_dir, b_dir = a / (C + 1e-8), b / (C + 1e-8)
    if mode == "linear":
        L0, dL, dC = L, torch.zeros_like(L), torch.ones_like(L)   # ray at constant L, u = chroma
        hi = torch.full_like(L, 0.5)
        u_src = ray_limit(L0, dL, dC, a_dir, b_dir, INV_SRGB, hi.clone())
        u_dst = ray_limit(L0, dL, dC, a_dir, b_dir, INV_ADOBE, hi.clone())
        r = (C / (u_src + 1e-8)).clamp(0, 1)
        g = u_dst / (u_src + 1e-8)
        C_new = C + s * (knee(r, g, k) * u_src - C)
        # Near-neutral pixels and lightness extremes (e.g. clipped white, where the sRGB chroma
        # limit is ~0) have no meaningful boundary ratio: leave them unchanged.
        valid = (C > MIN_CHROMA) & (u_src > MIN_CHROMA)
        C_new = torch.where(valid, C_new, C)
        L_new = L
    elif mode == "cusp":
        hue = torch.atan2(b, a) % (2 * math.pi)
        idx = (hue / (2 * math.pi) * len(CUSP_L)).long().clamp(0, len(CUSP_L) - 1)
        L0 = CUSP_L.to(L.dtype)[idx]
        dL, dC = L - L0, C                                          # point P is at u = 1
        hi = (0.5 / C.clamp_min(1e-4)).clamp(max=1e4)
        u_src = ray_limit(L0, dL, dC, a_dir, b_dir, INV_SRGB, hi.clone()).clamp_min(1.0)
        u_dst = ray_limit(L0, dL, dC, a_dir, b_dir, INV_ADOBE, hi.clone())
        r = (1.0 / u_src).clamp(0, 1)
        g = (u_dst / u_src).clamp_min(1.0)
        u_new = 1.0 + s * (knee(r, g, k) * u_src - 1.0)
        # Near-neutral pixels and lightness extremes have no meaningful direction/ratio.
        valid = (C > MIN_CHROMA) & (u_src * C > MIN_CHROMA)
        u_new = torch.where(valid, u_new, torch.ones_like(u_new))
        L_new, C_new = L0 + u_new * dL, u_new * dC
    else:
        raise ValueError(mode)
    out = torch.cat((L_new, a_dir * C_new, b_dir * C_new), 1)
    return torch.einsum("ij,bjhw->bihw", INV_ADOBE.to(out.dtype), oklab_to_xyz(out))


def mean_de(linear_adobe: torch.Tensor, target_encoded: torch.Tensor) -> float:
    p = xyz_to_lab(linear_adobe_to_xyz(linear_adobe.clamp(0, 1)))
    t = xyz_to_lab(linear_adobe_to_xyz(adobe_to_linear(target_encoded.clamp(0, 1))))
    return float(delta_e_2000(p, t).mean())


def downsample(arr: np.ndarray, f: int = 8) -> np.ndarray:
    h, w = (arr.shape[0] // f) * f, (arr.shape[1] // f) * f
    return arr[:h, :w].reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3)).astype(np.float32)


def tuning_set():
    if CACHE.exists():
        z = np.load(CACHE)
        return list(zip(z["src"], z["tgt"]))
    pairs = []
    for split in ("train", "val"):
        inputs = sorted((DATA / split / "input").iterdir())
        for p in inputs:
            t = next((DATA / split / "target").glob(p.stem + ".*"))
            src, _ = _read_rgb(p, SRGB_PROFILE)
            tgt, _ = _read_rgb(t, ADOBE_PROFILE, target=True)
            pairs.append((downsample(src), downsample(tgt)))
            print(f"cached {split}/{p.stem}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, src=np.stack([p[0] for p in pairs]), tgt=np.stack([p[1] for p in pairs]))
    return pairs


def to_t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).unsqueeze(0)


def tune():
    pairs = [(to_t(s), to_t(t)) for s, t in tuning_set()]
    base = float(np.mean([mean_de(torch.einsum("ij,bjhw->bihw", INV_ADOBE, linear_srgb_to_xyz(srgb_to_linear(s))), t)
                          for s, t in pairs]))
    print(f"colorimetric (s=0) train+val mean dE00 = {base:.4f}", flush=True)
    result = {"tuning_images": len(pairs), "downsample": 8, "colorimetric_train_val_de00": base, "grid": {}}
    for mode in ("linear", "cusp"):
        best = None
        for k in KNEES:
            for s in STRENGTHS:
                with torch.no_grad():
                    de = float(np.mean([mean_de(expand(src, mode, k, s), tgt) for src, tgt in pairs]))
                result["grid"][f"{mode}|k={k}|s={s}"] = de
                print(f"{mode:6s} k={k:.1f} s={s:.2f}: dE00 = {de:.4f}", flush=True)
                if best is None or de < best[0]:
                    best = (de, k, s)
        result[mode] = {"knee": best[1], "strength": best[2], "train_val_de00": best[0]}
        print(f"BEST {mode}: k={best[1]} s={best[2]} dE00={best[0]:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(result, indent=2))


def generate(rows: int = 192):
    params = json.loads(PARAMS.read_text())
    icc = Image.open(next((DATA / "train" / "target").glob("*.tif"))).info.get("icc_profile")
    tests = sorted((DATA / "test" / "input").iterdir())
    oog_rows = []
    for mode in ("linear", "cusp"):
        k, s = params[mode]["knee"], params[mode]["strength"]
        folder = OUT / f"{mode}_expansion"
        folder.mkdir(parents=True, exist_ok=True)
        for p in tests:
            src, _ = _read_rgb(p, SRGB_PROFILE)
            h, w = src.shape[:2]
            out = np.empty((h, w, 3), np.uint8); oog = 0
            with torch.no_grad():
                for y in range(0, h, rows):
                    lin = expand(to_t(src[y:y + rows]), mode, k, s)
                    oog += int(((lin < -1e-6) | (lin > 1 + 1e-6)).any(dim=1).sum())
                    enc = linear_to_adobe(lin.clamp(0, 1))[0].permute(1, 2, 0).numpy()
                    out[y:y + rows] = (enc * 255 + 0.5).astype(np.uint8)
            Image.fromarray(out).save(folder / f"{p.stem}.png", icc_profile=icc)
            oog_rows.append({"method": f"{mode}_expansion", "image": p.stem, "pixels": h * w,
                             "out_of_gamut_pct_preclip": 100.0 * oog / (h * w)})
            print(f"{mode} {p.stem}: OOG {100.0 * oog / (h * w):.4f}%", flush=True)
    with (OUT / "classical_oog_preclip.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(oog_rows[0]))
        wr.writeheader(); wr.writerows(oog_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("tune", "generate"))
    cmd = ap.parse_args().command
    tune() if cmd == "tune" else generate()
