"""Score PIC-Gamut and every baseline with ONE protocol (review point 1: fair comparison).

Every method is evaluated identically:

* the same ten held-out test images at native 5616x3744 resolution (no resizing);
* the same targets (``outputs/comparison/target``, read at stored 16-bit TIFF precision);
* the same metric code: ``evaluate_full_resolution.evaluate_pair`` for CIEDE2000,
  PSNR, global SSIM and hue error, plus a windowed 11x11 SSIM and LDR-FLIP
  (67 ppd) computed here for all methods;
* outputs are 8-bit Adobe RGB PNGs, clipped to the gamut, for every method.

Pre-clip out-of-gamut rates come from each method's own unclipped linear
values (``oog_before_clipping.json`` for PIC-Gamut, ``baseline_oog_preclip.csv``
for the analytical baselines), both at full resolution.

Paired per-image statistics compare PIC-Gamut with each baseline: a two-sided
exact Wilcoxon signed-rank test and the Hodges-Lehmann median difference with
the exact 95% CI obtained by inverting that same test, so CI and p agree.

Run from the codex folder after ``traditional_mapping/generate_paper_baseline.py``:

    python evaluate_fair_comparison.py            # add --skip-flip to omit FLIP
    python evaluate_fair_comparison.py --stats-only   # statistics from existing per_image.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
TARGET_DIR = ROOT / "outputs" / "comparison" / "target"
BASELINES = ROOT.parent / "traditional_mapping" / "results" / "image_model" / "comparison"
OUT_DIR = ROOT / "outputs" / "comparison" / "fair_comparison"

# label -> folder of full-resolution Adobe RGB PNGs
METHODS = {
    "PIC-Gamut (ours)": ROOT / "outputs" / "comparison" / "generated",
    "Colorimetric sRGB->Adobe RGB": BASELINES / "colorimetric",
    "EOTF Strategy 1 (BT.2020, as published)": BASELINES / "paper_strategy1",
    "EOTF Strategy 2 (BT.2020, as published)": BASELINES / "paper_strategy2",
    "EOTF Strategy 1 (Adobe RGB primaries)": BASELINES / "paper_strategy1_adobe",
    "EOTF Strategy 2 (Adobe RGB primaries)": BASELINES / "paper_strategy2_adobe",
    "Classical OKLab linear expansion": ROOT / "outputs" / "comparison" / "classical" / "linear_expansion",
    "Classical OKLab cusp expansion": ROOT / "outputs" / "comparison" / "classical" / "cusp_expansion",
    "Direct U-Net (parameter-matched)": ROOT / "outputs" / "comparison" / "direct_unet",
    "PIC-Gamut v2": ROOT / "outputs" / "comparison" / "pic_v2",
    "PIC-Gamut v2 (final projection)": ROOT / "outputs" / "comparison" / "pic_v2_proj",
    "Global chroma scale (fitted)": ROOT / "outputs" / "comparison" / "global_chroma",
    "Global five fields (fitted)": ROOT / "outputs" / "comparison" / "global_fields",
}
# Extra pre-clip OOG files: label -> (csv path, method key in that csv)
EXTRA_OOG = {
    "Classical OKLab linear expansion": (ROOT / "outputs" / "comparison" / "classical" / "classical_oog_preclip.csv", "linear_expansion"),
    "Classical OKLab cusp expansion": (ROOT / "outputs" / "comparison" / "classical" / "classical_oog_preclip.csv", "cusp_expansion"),
    "Direct U-Net (parameter-matched)": (ROOT / "outputs" / "comparison" / "direct_unet" / "direct_unet_oog_preclip.csv", "direct_unet"),
    "PIC-Gamut v2": (ROOT / "outputs" / "comparison" / "pic_v2" / "pic_v2_oog_preclip.csv", "pic_v2"),
    "PIC-Gamut v2 (final projection)": (ROOT / "outputs" / "comparison" / "pic_v2_proj" / "pic_v2_oog_preclip.csv", "pic_v2"),
    "Global chroma scale (fitted)": (ROOT / "outputs" / "comparison" / "global_chroma" / "global_chroma_oog_preclip.csv", "global_chroma"),
    "Global five fields (fitted)": (ROOT / "outputs" / "comparison" / "global_fields" / "global_fields_oog_preclip.csv", "global_fields"),
}
OOG_KEYS = {
    "Colorimetric sRGB->Adobe RGB": "colorimetric",
    "EOTF Strategy 1 (BT.2020, as published)": "paper_strategy1",
    "EOTF Strategy 2 (BT.2020, as published)": "paper_strategy2",
    "EOTF Strategy 1 (Adobe RGB primaries)": "paper_strategy1_adobe",
    "EOTF Strategy 2 (Adobe RGB primaries)": "paper_strategy2_adobe",
}
OURS = "PIC-Gamut (ours)"
# metric -> True when lower is better
METRICS = {
    "delta_e00": True, "psnr": False, "ssim_windowed": False, "ssim_global": False,
    "flip": True, "hue_error_degrees": True, "oog_preclip_pct": True,
}
SSIM_C1, SSIM_C2, SSIM_WIN = 0.01 ** 2, 0.03 ** 2, 11


def ssim_windowed(a: np.ndarray, b: np.ndarray, rows: int = 512) -> float:
    """Mean 11x11 box-window SSIM over RGB, chunked with a halo so it is exact."""
    h = a.shape[0]
    half = SSIM_WIN // 2
    total = 0.0
    for c in range(3):
        acc = 0.0
        for top in range(0, h, rows):
            bottom = min(h, top + rows)
            lo, hi = max(0, top - half), min(h, bottom + half)
            x = a[lo:hi, :, c].astype(np.float64)
            y = b[lo:hi, :, c].astype(np.float64)
            f = lambda z: uniform_filter(z, SSIM_WIN, mode="reflect")
            mx, my = f(x), f(y)
            vx = np.maximum(f(x * x) - mx * mx, 0)
            vy = np.maximum(f(y * y) - my * my, 0)
            cov = f(x * y) - mx * my
            s = ((2 * mx * my + SSIM_C1) * (2 * cov + SSIM_C2)) / (
                (mx * mx + my * my + SSIM_C1) * (vx + vy + SSIM_C2))
            acc += float(s[top - lo: top - lo + (bottom - top)].sum())
        total += acc / (a.shape[0] * a.shape[1])
    return total / 3


def flip_error(target: np.ndarray, generated: np.ndarray) -> float:
    import flip_evaluator as flip
    _, mean_error, _ = flip.evaluate(
        np.ascontiguousarray(target, dtype=np.float32),
        np.ascontiguousarray(generated, dtype=np.float32), "LDR",
        inputsRGB=True, applyMagma=False, computeMeanError=True,
        parameters={"ppd": 67.0})
    return float(mean_error)


def load_oog() -> dict[tuple[str, str], float]:
    lookup = {}
    pic = json.loads((ROOT / "outputs" / "comparison" / "oog_before_clipping.json").read_text())
    for row in pic["per_image"]:
        lookup[(OURS, row["image"])] = 100 * row["adobe_rgb_oog_before_clipping_rate"]
    with (BASELINES / "baseline_oog_preclip.csv").open(newline="", encoding="utf-8") as f:
        inverse = {v: k for k, v in OOG_KEYS.items()}
        for row in csv.DictReader(f):
            if row["method"] in inverse and row["image"] != "ALL_PIXELS":
                lookup[(inverse[row["method"]], row["image"])] = float(row["out_of_gamut_pct_preclip"])
    for label, (path, key) in EXTRA_OOG.items():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["method"] == key:
                    lookup[(label, row["image"])] = float(row["out_of_gamut_pct_preclip"])
    return lookup


def _signed_rank_cdf(n: int) -> np.ndarray:
    """Exact null CDF of the Wilcoxon signed-rank statistic T+ for n pairs (no ties)."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r].copy()
    return np.cumsum(counts) / 2 ** n


def hodges_lehmann_ci(diff: np.ndarray, alpha: float = 0.05):
    """Hodges-Lehmann estimate and exact CI obtained by inverting the Wilcoxon test.

    The CI is [W_(c), W_(N+1-c)] over the N = n(n+1)/2 ordered Walsh averages,
    with c the largest integer such that 2 * P(T+ <= c-1) <= alpha. It is
    therefore consistent with the two-sided Wilcoxon p-value: the CI excludes 0
    only when p < alpha (for n = 10: the 9th and 47th of 55 averages).
    """
    n = diff.size
    i, j = np.triu_indices(n)
    walsh = np.sort((diff[i] + diff[j]) / 2)
    cdf = _signed_rank_cdf(n)
    c = int(np.sum(2 * cdf <= alpha))  # number of t with 2 P(T+ <= t) <= alpha, i.e. (c-1)+1
    if c == 0:
        return float(np.median(walsh)), float(walsh[0]), float(walsh[-1])
    return float(np.median(walsh)), float(walsh[c - 1]), float(walsh[walsh.size - c])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-flip", action="store_true")
    parser.add_argument("--reuse", action="store_true",
                        help="keep rows of methods already in per_image.csv; score only new methods")
    parser.add_argument("--stats-only", action="store_true",
                        help="recompute summary.json and table.md from the existing per_image.csv without scoring images")
    parser.add_argument("--ours", default=OURS,
                        help="method label tested against all others; a non-default label writes summary/table files "
                             "with a _vs_<label> suffix so the default outputs are kept")
    args = parser.parse_args()
    ours_label = args.ours
    suffix = "" if ours_label == OURS else "_vs_" + "".join(ch if ch.isalnum() else "_" for ch in ours_label).strip("_")

    if args.stats_only:
        targets = {}
        args.reuse = True
    else:
        # Image scoring needs torch; imported here so --stats-only runs without it.
        global _read_rgb, evaluate_pair
        from data.dataset import _read_rgb
        from evaluate_full_resolution import evaluate_pair
        targets = {p.stem: p for p in TARGET_DIR.iterdir() if p.is_file()}
        for label, folder in METHODS.items():
            missing = [s for s in targets if not (folder / f"{s}.png").exists()]
            if missing:
                raise FileNotFoundError(f"{label}: missing {missing} in {folder}")
    oog = {} if args.stats_only else load_oog()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, done = [], set()
    if args.reuse and (OUT_DIR / "per_image.csv").exists():
        with (OUT_DIR / "per_image.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] in METHODS:
                    rows.append({k: (r[k] if k in ("method", "image") else (float(r[k]) if r[k] not in ("", "None") else None))
                                 for k in r})
                    done.add((r["method"], r["image"]))
        print(f"Reusing {len(rows)} existing rows", flush=True)
    for stem in sorted(targets):
        target = None
        for label, folder in METHODS.items():
            if (label, stem) in done:
                continue
            path = folder / f"{stem}.png"
            values = evaluate_pair(path, targets[stem])
            if target is None:
                target, _ = _read_rgb(targets[stem], "Adobe RGB (1998)", target=True)
                target = np.clip(target, 0, 1)
            generated, _ = _read_rgb(path, "Adobe RGB (1998)", target=False)
            row = {"method": label, "image": stem,
                   "delta_e00": values["delta_e00"], "psnr": values["psnr"],
                   "ssim_global": values["ssim_global"],
                   "ssim_windowed": ssim_windowed(target, generated),
                   "hue_error_degrees": values["hue_error_degrees"],
                   "flip": None if args.skip_flip else flip_error(target, generated),
                   "oog_preclip_pct": oog.get((label, stem))}
            del generated
            rows.append(row)
            flip_txt = "" if row["flip"] is None else f" FLIP={row['flip']:.4f}"
            print(f"{stem} | {label}: dE00={row['delta_e00']:.3f} SSIMw={row['ssim_windowed']:.4f}{flip_txt}",
                  flush=True)
        del target

    fields = ["method", "image", *METRICS]
    with (OUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary, stats = {}, {}
    by = lambda label, m: np.array([r[m] for r in rows if r["method"] == label and r[m] is not None], float)
    for label in METHODS:
        summary[label] = {m: (float(by(label, m).mean()) if by(label, m).size else None) for m in METRICS}
    for label in METHODS:
        if label == ours_label:
            continue
        stats[label] = {}
        for m in ("delta_e00", "ssim_windowed", "flip", "psnr", "hue_error_degrees"):
            ours, base = by(ours_label, m), by(label, m)
            if ours.size != base.size or not ours.size:
                continue
            diff = ours - base
            hl, lo, hi = hodges_lehmann_ci(diff)
            better = (diff < 0) if METRICS[m] else (diff > 0)
            stats[label][m] = {"mean_diff_ours_minus_baseline": float(diff.mean()),
                               "hodges_lehmann_diff": hl,
                               "ci95": [lo, hi], "wilcoxon_p": float(wilcoxon(ours, base).pvalue),
                               "images_ours_better": int(better.sum()), "images": int(diff.size)}

    result = {"protocol": {
        "resolution": "native 5616x3744, every pixel, no resizing",
        "targets": "outputs/comparison/target (16-bit Adobe RGB TIFF, stored precision)",
        "outputs": "8-bit Adobe RGB PNG, clipped, for every method",
        "metric_code": "evaluate_full_resolution.evaluate_pair + windowed SSIM (11x11 box) + LDR-FLIP 67 ppd, identical for all methods",
        "oog": "pre-clip linear Adobe RGB, full resolution, from each method's own pipeline",
        "statistics": "paired per-image two-sided exact Wilcoxon signed-rank; Hodges-Lehmann median difference "
                      "with exact 95% CI from inverting the same Wilcoxon test"},
        "tested_method": ours_label, "summary": summary, "paired_tests_vs_pic_gamut": stats}
    (OUT_DIR / f"summary{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    fmt = {"delta_e00": "{:.3f}", "psnr": "{:.2f}", "ssim_windowed": "{:.4f}", "ssim_global": "{:.4f}",
           "flip": "{:.4f}", "hue_error_degrees": "{:.2f}", "oog_preclip_pct": "{:.3f}"}
    heads = ["Method", "ΔE00 ↓", "PSNR dB ↑", "SSIM (11×11) ↑", "SSIM (global) ↑", "FLIP ↓",
             "Hue err ° ↓", "OOG pre-clip % ↓"]
    lines = ["# Fair comparison (identical protocol for all methods)", "",
             *[f"- **{k}:** {v}" for k, v in result["protocol"].items()], "",
             "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for label, vals in summary.items():
        cells = [("–" if vals[m] is None else fmt[m].format(vals[m])) for m in
                 ("delta_e00", "psnr", "ssim_windowed", "ssim_global", "flip", "hue_error_degrees", "oog_preclip_pct")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"## Paired tests: {ours_label} minus baseline (per image, n = 10)", "",
              "| Baseline | Metric | Mean diff | HL median diff | 95% CI (HL) | Wilcoxon p | Images PIC better |",
              "|---|---|---|---|---|---|---|"]
    for label, ms in stats.items():
        for m, s in ms.items():
            lines.append(f"| {label} | {m} | {s['mean_diff_ours_minus_baseline']:+.4f} | "
                         f"{s['hodges_lehmann_diff']:+.4f} | "
                         f"[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['wilcoxon_p']:.4f} | "
                         f"{s['images_ours_better']}/{s['images']} |")
    (OUT_DIR / f"table{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved table{suffix}.md, summary{suffix}.json and per_image.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
