"""Quick full-resolution CIEDE2000/PSNR scoring of one output folder against the test targets."""
import sys, json
from pathlib import Path
from evaluate_full_resolution import evaluate_pair
folder = Path(sys.argv[1]); res = {}
for t in sorted(Path("outputs/comparison/target").iterdir()):
    v = evaluate_pair(folder / f"{t.stem}.png", t); res[t.stem] = {k: v[k] for k in ("delta_e00", "psnr", "hue_error_degrees")}
    print(t.stem, round(v["delta_e00"], 3), flush=True)
json.dump(res, open(folder / "quick_scores.json", "w"), indent=1)
print("mean dE00", sum(r["delta_e00"] for r in res.values()) / len(res))
