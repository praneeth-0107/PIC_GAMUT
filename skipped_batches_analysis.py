"""Which training images are in the batches that were skipped for non-finite gradients?

The epoch order is deterministic (make_order(seed, epoch)), so every 'skipped batch N' line of a
training log maps to the two training images of that batch. For each image the script reports
how often it was in a skipped batch relative to how often it was trained on, together with the
share of its pixels that are exactly neutral (R=G=B) in both the 8-bit input and the 16-bit
target, the configuration that makes the original CIEDE2000 gradient undefined.

Usage: python skipped_batches_analysis.py out.json log1 [log2 ...]
"""
import json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import make_order

cfg = yaml.safe_load(open("config.yaml"))
root = Path(cfg["data"]["root"]) / "train"
names = sorted(p.stem for p in (root / "input").iterdir())
bs = cfg["data"]["batch_size"]


def parse(log, seed):
    skipped, seen, pending = Counter(), Counter(), []
    for line in open(log, encoding="utf-8", errors="ignore"):
        m = re.search(r"skipped batch (\d+): non-finite gradients", line)
        if m:
            pending.append(int(m.group(1))); continue
        if line.startswith('{"epoch"'):
            r = json.loads(line); e = r["epoch"]; order = make_order(len(names), seed, e)
            for i in order: seen[names[i]] += 1
            for b in pending:
                for i in order[(b - 1) * bs:b * bs]: skipped[names[i]] += 1
            pending = []
    return skipped, seen


def neutral_share(stem):
    x = np.asarray(Image.open(root / "input" / f"{stem}.JPG").convert("RGB")).astype(np.int32)
    xi = (x[..., 0] == x[..., 1]) & (x[..., 1] == x[..., 2])
    t = np.asarray(Image.open(next((root / "target").glob(stem + ".*"))))
    ti = (t[..., 0] == t[..., 1]) & (t[..., 1] == t[..., 2])
    both = xi & ti
    return float(both.mean()), float((both & (x[..., 0] < 13)).mean())


out = {"logs": {}, "images": {}}
tot_s, tot_n = Counter(), Counter()
for log in sys.argv[2:]:
    seed = int(re.search(r"s(\d\d)", log).group(1)) if re.search(r"_s(\d\d)", log) else cfg["train"]["seed"]
    s, n = parse(log, seed); tot_s.update(s); tot_n.update(n)
    out["logs"][log] = {"seed": seed, "skipped_image_slots": sum(s.values()), "image_slots": sum(n.values())}
for stem in names:
    both, dark = neutral_share(stem)
    out["images"][stem] = {"skipped": tot_s[stem], "seen": tot_n[stem], "neutral_both": both, "neutral_dark": dark}
    print(stem, tot_s[stem], tot_n[stem], f"{100*both:.3f}% {100*dark:.3f}%", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
