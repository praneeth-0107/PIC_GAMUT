"""Five global constant fields fitted without gradients (Nelder-Mead on mean CIEDE2000).

The gradient fit in fit_global_baseline.py diverged (non-finite gradients through the
power and square-root terms), so the five constants are fitted here with Nelder-Mead over the
raw (pre-tanh) values, started from the global chroma solution, on a fixed sample of 8,000
pixels from each of the 90 training and validation pairs, and then scored on the full
3.6-million-pixel sample of fit_global_baseline.py. Writes outputs/global/global_fields.json.
"""
import json, math
import numpy as np, torch
from scipy.optimize import minimize
import fit_global_baseline as G
from models.display_model import DisplayModel

x, t = G.load_pixels(); tlab = G.target_lab(t); d = DisplayModel()
keep = torch.arange(x.shape[2]).view(-1, G.PER_IMAGE)[:, :8000].reshape(-1)
xs, ts = x[:, :, keep], tlab[:, :, keep]
keys = list(G.BOUNDS)
g0 = json.load(open(G.OUT / "global_chroma.json"))["fields"]["chroma_gain"]
r0 = np.zeros(5); r0[keys.index("chroma_gain")] = math.atanh(g0 / G.BOUNDS["chroma_gain"])
def fields(r): return {k: torch.full((1, 1, 1, 1), G.BOUNDS[k] * math.tanh(v)) for k, v in zip(keys, r)}
it = [0]
def f(r):
    v = G.mean_de(d, xs, ts, fields(r)); it[0] += 1
    if it[0] % 20 == 0: print(it[0], round(v, 4), {k: round(float(a), 4) for k, a in zip(keys, [G.BOUNDS[k]*math.tanh(z) for k, z in zip(keys, r)])}, flush=True)
    return v
res = minimize(f, r0, method="Nelder-Mead", options={"maxfev": 400, "xatol": 1e-3, "fatol": 1e-4, "initial_simplex": np.vstack([r0] + [r0 + 0.3 * np.eye(5)[i] for i in range(5)])})
fl = {k: float(G.BOUNDS[k] * math.tanh(v)) for k, v in zip(keys, res.x)}
de = G.mean_de(d, x, tlab, {k: torch.full((1, 1, 1, 1), v) for k, v in fl.items()})
json.dump({"fields": fl, "exponent": 1 + fl["eotf"], "chroma_scale": 2 ** fl["chroma_gain"], "train_val_delta_e00": de,
           "method": "Nelder-Mead", "evaluations": int(res.nfev)}, open(G.OUT / "global_fields.json", "w"), indent=2)
print("global five fields:", fl, "dE00=%.4f" % de, flush=True)
