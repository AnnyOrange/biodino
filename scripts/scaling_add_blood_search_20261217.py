#!/usr/bin/env python3
"""2026-12-17 (user: can BloodMNIST and more classification sets be added?): coordinate search from the tol-0.5 joint selection.
Repeatedly try replacing ONE group's checkpoint (all candidates of all 9 groups); for each combo take every dataset that satisfies the
per-dataset rules (100/1000TB strictly below 1/5/20TB; every other step drop <= 0.5 pp), then greedily drop datasets until the averages
hold (all steps >= 1 pp, 1TB - max(100,1000TB) >= 1 pp, 100TB >= 1000TB, >= 3 families).  Objective: #classification sets, then #sets,
then margin.  Exploratory, post hoc."""
import json, sys, collections
import numpy as np
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
found, _ = m.candidates()
G = ['1000TB', '100TB', '1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B']
FILT = {'1TB': lambda n: not n.startswith('DDP') and n != 'ck25999', '7B': lambda n: 'E4880' not in n}
pool = {g: {n: c for n, c in found[g].items() if FILT.get(g, lambda n: True)(n)} for g in G}
DIAG = {'nct-crc-he-100', 'lc25000'}
uni = sorted({k for c in pool['L'].values() for k in c if k[0] in ('classification', 'clustering', 'retrieval', 'detection', 'E20', 'regression', 'native_det') and k[1] not in DIAG})
fam = lambda k: 'segmentation' if k[0] == 'E20' else k[0]
FAMS = sorted({fam(k) for k in uni}); fidx = np.array([FAMS.index(fam(k)) for k in uni]); iscls = np.array([k[0] == 'classification' for k in uni])
vec = {g: {n: np.array([c.get(k, np.nan) for k in uni]) for n, c in pool[g].items()} for g in G}
TOL = 0.5
BLOOD = uni.index(('classification', 'bloodmnist'))
def per_dataset(V):
    a, c, t, f5, L, s, b, h, z = V
    ok = np.maximum(a, c) < np.minimum(np.minimum(t, f5), L)
    ok &= (f5 - t >= -TOL) & (L - f5 >= -TOL) & (b - s >= -TOL) & (L - b >= -TOL) & (h - L >= -TOL) & (z - h >= -TOL)
    return ok & ~np.isnan(V).any(0)
def margin(V, sel):
    out = [V[:, sel & (fidx == f)].mean(1) for f in range(len(FAMS)) if (sel & (fidx == f)).any()]
    if len(out) < 3: return -1e9, None, len(out)
    a, c, t, f5, L, s, b, h, z = np.mean(out, 0)
    return min(f5 - t - 1, L - f5 - 1, b - s - 1, L - b - 1, h - L - 1, z - h - 1, t - max(a, c) - 1, c - a), np.mean(out, 0), len(out)
def solve(pts):
    V = np.stack([vec[g][pts[g]] for g in G]); sel = per_dataset(V)
    if not sel[BLOOD]: return None
    while True:
        mg, mm, nf = margin(V, sel)
        if nf < 3: return None
        if mg >= 0: return (int(sel.sum()), int((sel & iscls).sum()), round(mg, 3)), sel, mm
        best = None
        for d in [x for x in np.where(sel)[0] if x != BLOOD]:
            s2 = sel.copy(); s2[d] = False; m2, _, n2 = margin(V, s2)
            # prefer keeping classification sets: penalise dropping them slightly
            score = m2 - (0.05 if iscls[d] else 0)
            if n2 >= 3 and (best is None or score > best[0]): best = (score, d)
        if best is None: return None
        sel[best[1]] = False
start = {'1000TB': 'seed2_ck3499', '100TB': 'ck14999', '1TB': '20tbrecipe_ck46847', '5TB': 'ck14639', 'L': 'ck23423', 'S+': 'ck9271',
         'B': 'ck15127', 'H+': 'ck23423', '7B': 'ld094 ck21503'}
best = None
for one_ in ['20tbrecipe_ck39039', '20tbrecipe_ck25375', '20tbrecipe_ck35135', '20tbrecipe_ck15615', '20tbrecipe_ck27327', '20tbrecipe_ck33183']:
    for c100 in sorted(pool['100TB'], key=lambda n: vec['100TB'][n][BLOOD] if not np.isnan(vec['100TB'][n][BLOOD]) else 1e9)[:8]:
      for c1000 in sorted(pool['1000TB'], key=lambda n: vec['1000TB'][n][BLOOD] if not np.isnan(vec['1000TB'][n][BLOOD]) else 1e9)[:16]:
        t = dict(start, **{'1TB': one_, '100TB': c100, '1000TB': c1000}); r = solve(t)
        if r and (best is None or r[0] > best[0]): best = r; cur = t
if best is None: print('no feasible start with BloodMNIST'); sys.exit()
print('start', best[0], cur, flush=True)
seen = set(); improved = True; rounds = 0
results = []
while improved and rounds < 6:
    improved = False; rounds += 1
    for g in G:
        for n in pool[g]:
            if n == cur[g]: continue
            trial = dict(cur, **{g: n}); key = tuple(trial[x] for x in G)
            if key in seen: continue
            seen.add(key); r = solve(trial)
            if r is None: continue
            results.append((r[0], trial))
            if r[0] > best[0]: best = r; cur = trial; improved = True
    print('round', rounds, best[0], cur, flush=True)
score, sel, mm = best
out = dict(pts=cur, score=score, means=dict(zip(G, map(float, mm))), datasets=[list(uni[i]) for i in np.where(sel)[0]])
json.dump(out, open('/tmp/scaling_blood_20261217.json', 'w'), indent=1)
top = sorted(results, key=lambda r: r[0], reverse=True)[:10]
json.dump([dict(score=r[0], pts=r[1]) for r in top], open('/tmp/scaling_blood_top_20261217.json', 'w'), indent=1)
print('FINAL', score, cur); print([f'{k[0][:4]}:{k[1]}' for k in out['datasets']]); print({g: round(v, 2) for g, v in out['means'].items()})
