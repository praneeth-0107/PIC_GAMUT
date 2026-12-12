"""Summarise NUS cross-camera results. Usage: python nus_summary.py [A|B]

A: unedited sRGB input (outputs/nus/results -> summary.json); B: input with the Camera-Raw-like edit
(outputs/nus/results_B -> summary_B.json)."""
import glob, json, sys
import numpy as np
from scipy.stats import wilcoxon
P = sys.argv[1] if len(sys.argv) > 1 else 'A'
SRC, DST = {'A': ('results', 'summary.json'), 'B': ('results_B', 'summary_B.json')}[P]
rows = {}
for f in glob.glob(f'outputs/nus/{SRC}/results*.jsonl'):
    for l in open(f):
        d = json.loads(l); rows[(d['image'], d['pipeline'], d['method'])] = d
methods = ['colorimetric','s1_adobe','s2_adobe','s1_bt2020','s2_bt2020','direct_unet','pic_gamut']
cams = sorted({k[0].rsplit('_',1)[0] for k in rows})
def table(sel):
    imgs = sorted({k[0] for k in rows if sel(k[0])})
    imgs = [i for i in imgs if all((i,P,m) in rows for m in methods)]
    out = {'n': len(imgs)}
    for m in methods:
        r = [rows[(i,P,m)] for i in imgs]
        o = {}
        for key in ['de_all','de_nochart','de_wide']:
            v = np.array([x[key] for x in r], float); v = v[np.isfinite(v)]
            o[key] = dict(mean=float(v.mean()), median=float(np.median(v)), p95=float(np.percentile(v,95)))
        o['oog_mean_pct'] = float(np.mean([x['oog_preclip'] for x in r]))*100
        out[m] = o
    pairs = {}
    for a,b in [('pic_gamut','direct_unet'),('pic_gamut','colorimetric'),('pic_gamut','s1_adobe'),('direct_unet','colorimetric'),('pic_gamut','s1_bt2020'),('pic_gamut','s2_adobe'),('pic_gamut','s2_bt2020')]:
        x = np.array([rows[(i,P,a)]['de_nochart'] for i in imgs]); y = np.array([rows[(i,P,b)]['de_nochart'] for i in imgs])
        pairs[f'{a}_vs_{b}'] = dict(mean_diff=float((x-y).mean()), a_better=int((x<y).sum()), p=float(wilcoxon(x,y).pvalue))
    out['paired_nochart'] = pairs
    wp = {}
    for b in methods[:-1]:
        x = np.array([rows[(i,P,'pic_gamut')]['de_wide'] for i in imgs], float); y = np.array([rows[(i,P,b)]['de_wide'] for i in imgs], float)
        k = np.isfinite(x) & np.isfinite(y); wp[b] = dict(pic_better=int((x[k]<y[k]).sum()), n=int(k.sum()), p=float(wilcoxon(x[k],y[k]).pvalue))
    out['paired_wide'] = wp
    out['wide_frac_mean'] = float(np.mean([rows[(i,P,'colorimetric')]['wide_frac'] for i in imgs]))
    return out
S = {c: table(lambda i,c=c: i.startswith(c+'_')) for c in cams}
S['new7'] = table(lambda i: not i.startswith('Canon1DsMkIII_'))
json.dump(S, open(f'outputs/nus/{DST}','w'), indent=1)
for c, t in S.items():
    print(f"\n{c} n={t['n']} wide={t['wide_frac_mean']:.3f}")
    for m in methods:
        o=t[m]; print(f"  {m:13s} all {o['de_all']['mean']:.3f}  nochart {o['de_nochart']['mean']:.3f} (med {o['de_nochart']['median']:.3f}, p95 {o['de_nochart']['p95']:.3f})  wide {o['de_wide']['mean']:.3f}  oog {o['oog_mean_pct']:.2f}%")
    print('   wide', {b:(v['pic_better'],v['n'],float('%.2g'%v['p'])) for b,v in t['paired_wide'].items()})
    for k,v in t['paired_nochart'].items(): print('   ',k, f"{v['mean_diff']:+.3f} better {v['a_better']}/{t['n']} p={v['p']:.2g}")
