"""Measure native-resolution Adobe RGB out-of-gamut pixels before output clipping."""
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from data.dataset import _read_rgb
from models.display_model import DisplayModel
from models.network import DirectRGBNet, PICGamutNet


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    state = torch.load("outputs/best.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda" if cfg["train"]["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if cfg["train"]["device"] == "auto" else cfg["train"]["device"]))
    architecture = state.get("architecture", "pic")
    net = (DirectRGBNet(cfg["model"]["width"]) if architecture == "direct" else
           PICGamutNet(cfg["model"]["width"], cfg["model"]["curvature_max"],
                       tuple(cfg["model"]["eotf_exponent_range"]))).to(device)
    net.load_state_dict(state["model"])
    net.eval()
    display = DisplayModel(cfg["model"].get("target_matrix"),
                           bisection_steps=cfg["model"]["boundary_bisection_steps"]).to(device)

    input_dir = Path(cfg["data"]["root"]) / "test" / "input"
    files = sorted(p for p in input_dir.iterdir() if p.is_file())
    per_image = []
    tile_size, context = 512, 64
    core = tile_size - 2 * context

    with torch.inference_mode():
        for path in files:
            rgb, _ = _read_rgb(path, cfg["data"].get("input_profile"), target=False)
            h, w = rgb.shape[:2]
            image_tiles = ((h + core - 1) // core) * ((w + core - 1) // core)
            tile_index = 0
            image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
            out_of_gamut = 0
            for top in range(0, h, core):
                bottom = min(top + core, h)
                for left in range(0, w, core):
                    right = min(left + core, w)
                    y0, y1 = max(0, top - context), min(h, bottom + context)
                    x0, x1 = max(0, left - context), min(w, right + context)
                    tile = image[:, :, y0:y1, x0:x1].to(device)
                    if architecture == "direct":
                        raw = net(tile)
                        linear_adobe = raw.clamp_min(0).pow(563.0 / 256.0)
                    else:
                        fields = net(tile)
                        _, details = display(tile, fields["eotf"], fields["curvature"])
                        linear_adobe = details["linear_target"]
                    core_linear = linear_adobe[:, :, top-y0:bottom-y0, left-x0:right-x0]
                    in_gamut = ((core_linear >= 0) & (core_linear <= 1)).all(dim=1)
                    out_of_gamut += int((~in_gamut).sum().item())
                    tile_index += 1
                    if tile_index % 20 == 0 or tile_index == image_tiles:
                        print(f"{path.stem}: tiles {tile_index}/{image_tiles}", flush=True)

            total = h * w
            per_image.append({"image": path.stem, "width": w, "height": h,
                              "pixels": total, "adobe_rgb_oog_before_clipping_rate": out_of_gamut / total})
            print(f"{path.stem}: Adobe RGB OOG before clipping = {100*out_of_gamut/total:.4f}%", flush=True)

    all_pixels = sum(row["pixels"] for row in per_image)
    all_oog = sum(row["pixels"] * row["adobe_rgb_oog_before_clipping_rate"] for row in per_image)
    result = {"summary": {"adobe_rgb_oog_before_clipping_rate": all_oog / all_pixels,
                          "adobe_rgb_oog_before_clipping_percent": 100 * all_oog / all_pixels,
                          "images": len(per_image), "evaluation_split": "test",
                          "evaluation_resolution": "native full resolution"},
              "per_image": per_image,
              "definition": "Fraction of pixels whose model-predicted linear Adobe RGB value has any channel below 0 or above 1, measured before the output clamp.",
              "inference": "Same 512-pixel tiles with 64-pixel context used to generate comparison images."}
    out_path = Path("outputs/comparison/oog_before_clipping.json")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    full_metrics_path = Path("outputs/comparison/full_resolution_metrics.json")
    full_metrics = json.loads(full_metrics_path.read_text(encoding="utf-8"))
    full_metrics["summary"].update(result["summary"])
    lookup = {row["image"]: row["adobe_rgb_oog_before_clipping_rate"] for row in per_image}
    for row in full_metrics["per_image"]:
        row["adobe_rgb_oog_before_clipping_rate"] = lookup[row["image"]]
    full_metrics["notes"].append(result["definition"])
    full_metrics_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
    print(f"Overall Adobe RGB OOG before clipping: {100*all_oog/all_pixels:.4f}%")
    print(f"Saved {out_path} and updated {full_metrics_path}")


if __name__ == "__main__":
    main()
