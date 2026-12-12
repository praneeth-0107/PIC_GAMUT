"""Cross-camera test on the NUS 8-camera dataset, without retraining.

For every RAW image (see nus_render.py) two sRGB inputs are rendered (pipeline A: neutral,
pipeline B: with approximate Adobe Camera Raw edits) together with one Adobe RGB target, and
every method maps the 8-bit sRGB input to an 8-bit Adobe RGB output:

  colorimetric   sRGB EOTF + matrices (no learning)
  s1_adobe       EOTF Strategy 1 (gamma 2.2/2.2/2.2), Adobe RGB primaries
  s2_adobe       EOTF Strategy 2 (gamma 2.2/2.8/2.8), Adobe RGB primaries
  s1_bt2020      EOTF Strategy 1, BT.2020 primaries (as published)
  s2_bt2020      EOTF Strategy 2, BT.2020 primaries (as published)
  direct_unet    parameter-matched U-Net, trained on the Le et al. pairs only
  pic_gamut      PIC-Gamut (pic_v2), trained on the Le et al. pairs only

Mean CIEDE2000 is computed against the target on three pixel sets: all pixels, all pixels
outside the colour-checker box ("no chart"), and the pixels outside the box whose scene colour
lies outside the sRGB gamut ("wide gamut"). The pre-clip out-of-gamut rate is recorded for the
EOTF strategies and the networks. One JSON line per image, pipeline and method is appended to
<out>/results_<cameras>.jsonl; finished entries are skipped on restart.

Usage: python nus_eval.py --cameras Canon600D SonyA57 --threads 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from inference import load_model  # noqa: E402
from losses import xyz_to_lab  # noqa: E402
from models.display_model import apply_fields  # noqa: E402
from nus_render import ADOBE_GAMMA, ADOBE_TO_XYZ, XYZ_TO_ADOBE, load_gt, render_pair, srgb_decode  # noqa: E402
from utils.color_utils import delta_e_2000  # noqa: E402

NUS = ROOT / "outputs" / "nus"
SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
BT2020_TO_XYZ = np.array([[0.6369580, 0.1446169, 0.1688810],
                          [0.2627002, 0.6779981, 0.0593017],
                          [0.0000000, 0.0280727, 1.0609851]])
EOTF = {"s1_adobe": ([2.2, 2.2, 2.2], ADOBE_TO_XYZ), "s2_adobe": ([2.2, 2.8, 2.8], ADOBE_TO_XYZ),
        "s1_bt2020": ([2.2, 2.2, 2.2], BT2020_TO_XYZ), "s2_bt2020": ([2.2, 2.8, 2.8], BT2020_TO_XYZ)}


def encode_adobe8(lin):
    """Clip linear Adobe RGB, encode and quantise to 8 bits; return the encoded float image."""
    return np.round(np.power(np.clip(lin, 0, 1), 1 / ADOBE_GAMMA) * 255) / 255


def run_eotf(x8, gammas, prim):
    lin = np.power(x8.astype(np.float64) / 255, np.array(gammas))
    adobe = lin @ (XYZ_TO_ADOBE @ prim).T
    oog = float(((adobe < -1e-6) | (adobe > 1 + 1e-6)).any(-1).mean())
    return encode_adobe8(adobe), oog


def run_colorimetric(x8):
    adobe = srgb_decode(x8.astype(np.float64) / 255) @ (XYZ_TO_ADOBE @ SRGB_TO_XYZ).T
    return encode_adobe8(adobe), float(((adobe < -1e-6) | (adobe > 1 + 1e-6)).any(-1).mean())


def run_net(model, x8, tile=512, overlap=64):
    x = x8.astype(np.float32) / 255
    h, w = x.shape[:2]
    out = np.empty((h, w, 3), np.float64); oog = 0
    with torch.no_grad():
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                iy0, iy1 = max(0, y0 - overlap), min(h, y1 + overlap)
                ix0, ix1 = max(0, x0 - overlap), min(w, x1 + overlap)
                patch = torch.from_numpy(x[iy0:iy1, ix0:ix1].transpose(2, 0, 1).copy()).unsqueeze(0)
                sl = (slice(None), slice(y0 - iy0, y1 - iy0), slice(x0 - ix0, x1 - ix0))
                if model["arch"] == "direct_unet":
                    enc = model["net"](patch)[0][sl]
                    oog += int(((enc < 0) | (enc > 1)).any(0).sum())
                else:
                    mapped, aux = apply_fields(model["display"], patch, model["net"](patch))
                    lin = aux["linear_target"][0][sl]
                    oog += int(((lin < 0) | (lin > 1)).any(0).sum())
                    enc = mapped[0][sl]
                out[y0:y1, x0:x1] = enc.clamp(0, 1).permute(1, 2, 0).numpy()
    return np.round(out * 255) / 255, oog / (h * w)


def de_map(pred_enc, target_enc, rows=256):
    """Per-pixel CIEDE2000 between two encoded Adobe RGB images (float64 in, float32 map out)."""
    h = pred_enc.shape[0]; out = np.empty(pred_enc.shape[:2], np.float32)
    m = torch.from_numpy(ADOBE_TO_XYZ).float()
    with torch.inference_mode():
        for t in range(0, h, rows):
            xyz = []
            for im in (pred_enc, target_enc):
                lin = torch.from_numpy(np.power(im[t:t + rows], ADOBE_GAMMA)).float()
                xyz.append(torch.einsum("ij,hwj->ihw", m, lin).unsqueeze(0))
            out[t:t + rows] = delta_e_2000(xyz_to_lab(xyz[0]), xyz_to_lab(xyz[1]))[0, 0].numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--pipelines", default="A", help="A (neutral), B (edited) or AB")
    ap.add_argument("--limit", type=int, default=0, help="first N images per camera (testing)")
    ap.add_argument("--out", default=str(NUS / "results"))
    ap.add_argument("--pic", default=str(ROOT / "outputs" / "pic_v2" / "best.pt"))
    ap.add_argument("--unet", default=str(ROOT / "outputs" / "direct_unet" / "best.pt"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob("results*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line); done.add((r["image"], r["pipeline"], r["method"]))
    models = {"pic_gamut": load_model(a.pic, device="cpu"), "direct_unet": load_model(a.unet, device="cpu")}
    methods = ["colorimetric", *EOTF, "direct_unet", "pic_gamut"]
    cams = a.cameras or sorted(p.name for p in (NUS / "raw").iterdir())
    res_path = out / f"results_{'_'.join(cams) if a.cameras else 'all'}.jsonl"
    for cam in cams:
        gt = load_gt(NUS / "zips" / f"{cam}_gt.mat")
        for raw in sorted((NUS / "raw" / cam).iterdir())[:a.limit or None]:
            name = raw.stem
            if all((name, p, m) in done for p in a.pipelines for m in methods):
                continue
            t0 = time.time()
            ill, cc = gt[name]
            inp_a, inp_b, target, chart, wide = render_pair(raw, ill, cc)
            target = target.astype(np.float64)
            keep = ~chart; widek = wide & keep
            for pipe, x8 in (("A", inp_a), ("B", inp_b)):
                if pipe not in a.pipelines:
                    continue
                for m in methods:
                    if (name, pipe, m) in done:
                        continue
                    if m == "colorimetric":
                        pred, oog = run_colorimetric(x8)
                    elif m in EOTF:
                        pred, oog = run_eotf(x8, *EOTF[m])
                    else:
                        pred, oog = run_net(models[m], x8)
                    d = de_map(pred, target)
                    r = {"camera": cam, "image": name, "pipeline": pipe, "method": m,
                         "de_all": float(d.mean()), "de_nochart": float(d[keep].mean()),
                         "de_chart": float(d[chart].mean()) if chart.any() else None,
                         "de_wide": float(d[widek].mean()) if widek.any() else None,
                         "wide_frac": float(widek.mean()), "chart_frac": float(chart.mean()),
                         "oog_preclip": oog, "h": int(d.shape[0]), "w": int(d.shape[1])}
                    with res_path.open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    done.add((name, pipe, m))
            print(f"{cam} {name} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
