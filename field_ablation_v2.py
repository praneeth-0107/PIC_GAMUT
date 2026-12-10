"""Inference-time field ablation of PIC-Gamut (five-field model) on the 256x256 test crops.

Each variant sets one predicted field to its neutral value (exponent 1, curvature 0,
lightness offset 0, chroma gain 1, hue rotation 0) without retraining, on the same
centre crops and metrics as evaluate.py. Also reports field statistics over the crops.
Writes outputs/pic_v2/field_ablation.json.  Usage: python field_ablation_v2.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import PairedGamutDataset
from evaluate import metrics
from models.display_model import DisplayModel, apply_fields
from models.network import build_net

cfg = yaml.safe_load(open("config.yaml"))
state = torch.load("outputs/pic_v2/best.pt", map_location="cpu", weights_only=False)
net = build_net(state["architecture"], cfg["model"]); net.load_state_dict(state["model"]); net.eval()
display = DisplayModel(cfg["model"].get("target_matrix"), bisection_steps=cfg["model"]["boundary_bisection_steps"])
ds = PairedGamutDataset(cfg["data"]["root"], "test", cfg["data"].get("crop_size", 256), cfg["data"].get("resize"),
                        None, cfg["data"].get("input_profile"), cfg["data"].get("target_profile"))
variants = {"full": None, "no_eotf": "eotf", "no_curvature": "curvature", "no_lightness": "lightness",
            "no_chroma_gain": "chroma_gain", "no_hue": "hue"}
res = {k: [] for k in variants}; field_vals = {}
with torch.no_grad():
    for batch in DataLoader(ds, batch_size=1, shuffle=False):
        x, t = batch["input"], batch["target"]
        fields = net(x)
        for k, f in fields.items():
            field_vals.setdefault(k, []).append(f.flatten())
        for name, drop in variants.items():
            fs = dict(fields)
            if drop: fs[drop] = torch.zeros_like(fs[drop])
            out, _ = apply_fields(display, x, fs, trajectory="learned_curvature")
            res[name].append(metrics(out, t))
summary = {}
for name, rows in res.items():
    summary[name] = {k: float(np.mean([r[k] for r in rows])) for k in ("delta_e00", "psnr", "ssim_global", "hue_error_degrees")}
    summary[name]["near_boundary"] = float(np.nanmean([r["boundary_delta_e00"]["near_boundary"] or np.nan for r in rows]))
stats = {}
for k, v in field_vals.items():
    v = torch.cat(v).numpy()
    stats[k] = {"mean": float(v.mean()), "p5": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
json.dump({"variants": summary, "field_stats": stats}, open("outputs/pic_v2/field_ablation.json", "w"), indent=2)
for n, s in summary.items(): print(n, {k: round(v, 4) for k, v in s.items()})
for k, s in stats.items(): print(k, {a: round(b, 4) for a, b in s.items()})
