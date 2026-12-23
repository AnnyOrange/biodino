#!/usr/bin/env python3
"""2026-12-15 (user): add 1000TB/100TB to the scaling selection.  For each of the top combos of the 0.25-pp search, choose the
(1000TB, 100TB) pair and dataset subset such that on every kept dataset both are strictly below min(1TB, 5TB, 20TB); averages:
mean(100TB) >= mean(1000TB), 1TB - max(100TB, 1000TB) >= 1 pp, and all original steps >= 1 pp; >= 3 task families.
Greedy dataset dropping as in the main search.  Exploratory, post hoc."""
import json, sys, collections
import numpy as np
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
import os, scaling_readout_overlay_20261218 as ov
found, _ = ov.load()
TAG = os.environ.get('READOUT', 'linear') + ('_boot' if os.environ.get('BOOTONLY') == '1' else '') + ('_bcell' if os.environ.get('BOOTCELL') == '1' else '') + ('_reglin' if os.environ.get('REG_READOUT') == 'linear' else '') + ('_c5' if os.environ.get('CLUST5') == '1' else '') + ('_7b' + os.environ['FILT7B'].replace(' ', '').replace(',', '-') if os.environ.get('FILT7B') else '') + os.environ.get('TAGX', '')
S = json.load(open(f'/home/lxy/tools/scaling_joint_tol05_readout_{TAG}_20261218.json'))
uni = [tuple(k) for k in S['uni']]; D = len(uni)
fam = lambda k: 'segmentation' if k[0] == 'E20' else k[0]
FAMS = sorted({fam(k) for k in uni}); fidx = np.array([FAMS.index(fam(k)) for k in uni])
mat = lambda g: (sorted(found[g]), np.array([[found[g][n].get(k, np.nan) for k in uni] for n in sorted(found[g])]))
An, A = mat('1000TB'); Cn, C = mat('100TB')
row = lambda g, n: np.array([found[g][n].get(k, np.nan) for k in uni])
ORDER = ['1000TB', '100TB', '1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B']
def fmeans(V, sel):
    out = [V[:, sel & (fidx == f)].mean(1) for f in range(len(FAMS)) if (sel & (fidx == f)).any()]
    return (np.mean(out, 0) if out else None), len(out)
def margin(V, sel):
    mm, nf = fmeans(V, sel)
    if mm is None: return -1e9, None, 0
    a, c, t, f5, L, s, b, h, z = mm
    cons = [f5 - t - 1, L - f5 - 1, b - s - 1, L - b - 1, h - L - 1, z - h - 1, t - max(a, c) - 1, c - a]
    return min(cons), mm, nf
def greedy(V, sel):
    sel = sel.copy()
    while True:
        mg, mm, nf = margin(V, sel)
        if nf < 3: return None
        if mg >= 0: return sel, mg, mm, nf
        best = None
        for d in np.where(sel)[0]:
            s2 = sel.copy(); s2[d] = False; m2, _, n2 = margin(V, s2)
            if n2 >= 3 and (best is None or m2 > best[0]): best = (m2, d)
        if best is None: return None
        sel[best[1]] = False
out = []
for r in S['results']['thr1.0_tol0.5']:
    pts = r['pts']; sel0 = np.array([list(k) in r['datasets'] for k in uni])
    rows = {g: row(g, pts[g]) for g in ('1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B')}
    lo = np.minimum(np.minimum(rows['1TB'], rows['5TB']), rows['L'])
    okA = (A < lo) & ~np.isnan(A); okC = (C < lo) & ~np.isnan(C)
    cnt = ((okA[:, None, :] & okC[None, :, :]) & sel0).sum(-1)
    for flat in np.argsort(-cnt.ravel())[:60]:
        i, j = np.unravel_index(flat, cnt.shape)
        sel = sel0 & okA[i] & okC[j]
        V = np.stack([A[i], C[j]] + [rows[g] for g in ('1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B')])
        g = greedy(V, sel)
        if g:
            ss, mg, mm, nf = g
            p2 = dict(pts, **{'1000TB': An[i], '100TB': Cn[j]})
            out.append(dict(n=int(ss.sum()), nf=nf, margin=float(mg), pts=p2, means=dict(zip(ORDER, map(float, mm))),
                            datasets=[list(uni[d]) for d in np.where(ss)[0]]))
out.sort(key=lambda x: (-x['n'], -x['nf'], -x['margin']))
json.dump(out[:50], open(f'/home/lxy/tools/scaling_lowscale_stage_tol05_readout_{TAG}_20261218.json', 'w'), indent=1)
print(len(out), 'feasible')
for x in out[:8]:
    mm = x['means']; print(x['n'], x['nf'], f"{x['margin']:+.2f}", {g: x['pts'][g] for g in ORDER})
    print('   ', ' '.join(f'{g}={mm[g]:.2f}' for g in ORDER)); print('   ', [f'{k[0][:4]}:{k[1]}' for k in x['datasets']])
