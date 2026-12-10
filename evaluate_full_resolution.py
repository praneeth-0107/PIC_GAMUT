"""Evaluate saved full-resolution generated Adobe RGB images against test targets."""
import json
from pathlib import Path

import numpy as np
import torch

from data.dataset import _read_rgb
from evaluate import xyz_to_lab
from utils.color_utils import adobe_to_linear, delta_e_2000, linear_adobe_to_xyz, xyz_to_oklab


def evaluate_pair(generated_path: Path, target_path: Path, rows_per_chunk: int = 64):
    generated, generated_size = _read_rgb(generated_path, "Adobe RGB (1998)", target=False)
    target, target_size = _read_rgb(target_path, "Adobe RGB (1998)", target=True)
    if generated_size != target_size or generated.shape != target.shape:
        raise ValueError(f"Image dimensions differ: {generated_path} {generated_size}, {target_path} {target_size}")

    height, width = target.shape[:2]
    pixel_count = height * width
    sum_p = np.zeros(3, dtype=np.float64)
    sum_t = np.zeros(3, dtype=np.float64)
    sum_p2 = np.zeros(3, dtype=np.float64)
    sum_t2 = np.zeros(3, dtype=np.float64)
    sum_pt = np.zeros(3, dtype=np.float64)
    squared_error = 0.0
    de_sum = hue_sum = chroma_p_sum = chroma_t_sum = 0.0
    clipped_count = valid_count = 0
    boundary_sums = {key: 0.0 for key in ("interior", "intermediate", "near_boundary")}
    boundary_counts = {key: 0 for key in boundary_sums}

    with torch.inference_mode():
        for top in range(0, height, rows_per_chunk):
            bottom = min(top + rows_per_chunk, height)
            p = torch.from_numpy(generated[top:bottom].copy()).permute(2, 0, 1).unsqueeze(0)
            t = torch.from_numpy(target[top:bottom].copy()).permute(2, 0, 1).unsqueeze(0)
            p = p.clamp(0, 1)
            t = t.clamp(0, 1)
            count = p.shape[2] * p.shape[3]

            p_np = p[0].permute(1, 2, 0).numpy().astype(np.float64)
            t_np = t[0].permute(1, 2, 0).numpy().astype(np.float64)
            sum_p += p_np.sum(axis=(0, 1)); sum_t += t_np.sum(axis=(0, 1))
            sum_p2 += (p_np * p_np).sum(axis=(0, 1)); sum_t2 += (t_np * t_np).sum(axis=(0, 1))
            sum_pt += (p_np * t_np).sum(axis=(0, 1))
            squared_error += float(((p_np - t_np) ** 2).sum())

            p_lin = adobe_to_linear(p)
            t_lin = adobe_to_linear(t)
            xyz_p = linear_adobe_to_xyz(p_lin)
            xyz_t = linear_adobe_to_xyz(t_lin)
            de_map = delta_e_2000(xyz_to_lab(xyz_p), xyz_to_lab(xyz_t))[0, 0]
            de_sum += float(de_map.sum())
            ok_p = xyz_to_oklab(xyz_p)
            ok_t = xyz_to_oklab(xyz_t)
            hp = torch.atan2(ok_p[:, 2], ok_p[:, 1])
            ht = torch.atan2(ok_t[:, 2], ok_t[:, 1])
            hue_diff = torch.atan2(torch.sin(hp - ht), torch.cos(hp - ht)).abs()
            hue_sum += float(hue_diff.sum())
            chroma_p_sum += float(torch.sqrt(ok_p[:, 1] ** 2 + ok_p[:, 2] ** 2).sum())
            chroma_t_sum += float(torch.sqrt(ok_t[:, 1] ** 2 + ok_t[:, 2] ** 2).sum())

            p_linear = p_lin[0]
            clipped_count += int((((p_linear <= 1e-5) | (p_linear >= 1 - 1e-5)).any(0)).sum())
            valid_count += int(((p_linear >= 0) & (p_linear <= 1)).all(0).sum())
            headroom = torch.minimum(t_lin[0], 1 - t_lin[0]).amin(0)
            for key, mask in (("interior", headroom > .12),
                              ("intermediate", (headroom >= .03) & (headroom <= .12)),
                              ("near_boundary", headroom < .03)):
                n = int(mask.sum())
                if n:
                    boundary_sums[key] += float(de_map[mask].sum())
                    boundary_counts[key] += n

    mu_p = sum_p / pixel_count; mu_t = sum_t / pixel_count
    var_p = np.maximum(sum_p2 / pixel_count - mu_p ** 2, 0)
    var_t = np.maximum(sum_t2 / pixel_count - mu_t ** 2, 0)
    cov = sum_pt / pixel_count - mu_p * mu_t
    ssim = (((2 * mu_p * mu_t + .01 ** 2) * (2 * cov + .03 ** 2)) /
            ((mu_p ** 2 + mu_t ** 2 + .01 ** 2) * (var_p + var_t + .03 ** 2))).mean()
    mse = squared_error / (pixel_count * 3)
    return {
        "width": width, "height": height, "pixels": pixel_count,
        "delta_e00": de_sum / pixel_count,
        "psnr": 99.0 if mse == 0 else float(-10 * np.log10(mse)),
        "ssim_global": float(ssim),
        "hue_error_degrees": hue_sum / pixel_count * 180 / np.pi,
        "chroma_expansion_ratio": chroma_p_sum / max(chroma_t_sum, 1e-8),
        "gamut_clipping_rate": clipped_count / pixel_count,
        "physical_validity_rate": valid_count / pixel_count,
        "boundary_delta_e00": {
            key: boundary_sums[key] / boundary_counts[key] if boundary_counts[key] else None
            for key in boundary_sums
        },
    }


def main():
    root = Path("outputs/comparison")
    generated_dir = root / "generated"
    target_dir = root / "target"
    generated = {p.stem: p for p in generated_dir.glob("*.png")}
    targets = {p.stem: p for p in target_dir.iterdir() if p.is_file()}
    if generated.keys() != targets.keys():
        raise ValueError(f"Unpaired full-resolution files: generated-only={sorted(generated.keys()-targets.keys())}, target-only={sorted(targets.keys()-generated.keys())}")

    per_image = []
    for name in sorted(generated):
        values = evaluate_pair(generated[name], targets[name])
        per_image.append({"image": name, **values})
        print(f"{name}: {values['width']}x{values['height']} DeltaE00={values['delta_e00']:.4f} PSNR={values['psnr']:.3f} dB", flush=True)

    numeric_keys = [key for key in per_image[0] if key not in ("image", "width", "height", "pixels", "boundary_delta_e00")]
    summary = {key: float(np.mean([row[key] for row in per_image])) for key in numeric_keys}
    summary.update({"images": len(per_image), "evaluation_split": "test", "evaluation_resolution": "native full resolution"})
    summary["mean_width"] = float(np.mean([row["width"] for row in per_image]))
    summary["mean_height"] = float(np.mean([row["height"] for row in per_image]))
    summary["boundary_delta_e00"] = {
        key: float(np.mean([row["boundary_delta_e00"][key] for row in per_image if row["boundary_delta_e00"][key] is not None]))
        for key in ("interior", "intermediate", "near_boundary")
    }
    for key in ("delta_e00", "hue_error_degrees"):
        vals = [row[key] for row in per_image]
        summary[f"{key}_median_per_image"] = float(np.median(vals))
        summary[f"{key}_p95_per_image"] = float(np.percentile(vals, 95, method="linear"))

    result = {"summary": summary, "per_image": per_image,
              "comparison": "generated Adobe RGB images against matched Adobe RGB target images",
              "notes": ["Every pixel in each native-resolution image was included.",
                        "Summary percentiles are computed across per-image mean values, not across individual pixels.",
                        "Generated PNG images are 8-bit; targets are read at their stored TIFF precision."]}
    out = root / "full_resolution_metrics.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
