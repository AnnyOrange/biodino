#!/usr/bin/env python3
"""(v2: THR average threshold, no upper bound on 100TB-1000TB) Trade-off search for the scaling figure (exploratory, uses existing test scores).

Per dataset (supplement): 1000TB and 100TB below 1TB, 5TB and 20TB; every other step drop <= TOL pp.
Average (main figure, family-equal mean): 1TB->5TB, 5TB->20TB, S+->B, B->L, L->H+, H+->7B >= +1 pp;
1TB - max(1000TB, 100TB) >= +1 pp; -0.5 <= 100TB - 1000TB <= +1 pp (prefer 100TB higher).
7B fixed = ld094 ck21503.  For each checkpoint combo, start from all datasets passing the per-dataset rule and greedily drop
the dataset whose removal most raises the worst average margin, until all average constraints hold (>= 3 task families).
"""
import os, sys, collections, statistics, json
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scaling_select_lib_20261207.py')).read().split('results = []')[0])
G = ['1000TB', '100TB', '1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B']
s7v = np.array([groups['7B']['ld094 ck21503'].get(k, np.nan) for k in uni])
FAMS = sorted({fam(k) for k in uni}); fidx = np.array([FAMS.index(fam(k)) for k in uni])

def margins(V, sel):
    """V: (9, D) scores; sel: bool (D). Returns min margin over average constraints and the family-equal means."""
    fm = []
    for f in range(len(FAMS)):
        m = sel & (fidx == f)
        if m.any(): fm.append(V[:, m].mean(1))
    mm = np.mean(fm, 0); a, c, t, f5, L, S, B, H, Z = mm
    cons = [f5 - t - THR, L - f5 - THR, B - S - THR, L - B - THR, H - L - THR, Z - H - THR, t - max(a, c) - 1, (c - a) + 0.5]
    return min(cons), mm, len(fm)

def greedy(V, sel):
    sel = sel.copy()
    while True:
        m, mm, nf = margins(V, sel)
        if nf < 3: return None
        if m >= 0: return sel, m, mm, nf
        best = None
        for d in np.where(sel)[0]:
            s2 = sel.copy(); s2[d] = False
            m2, _, nf2 = margins(V, s2)
            if nf2 >= 3 and (best is None or m2 > best[0]): best = (m2, d)
        if best is None: return None
        sel[best[1]] = False

out = {}
for THR, TOL in ((0.9, 'loose'), (0.8, 'loose'), (0.9, 1.0), (0.8, 1.0)):
    res = []
    for li, lname in enumerate(M['L'][0]):
        L = M['L'][1][li]
        S, B, H = M['S+'][1], M['B'][1], M['H+'][1]
        s, b, h = S[:, None, None, :], B[None, :, None, :], H[None, None, :, :]
        if TOL == 'loose':
            steps4 = np.stack(np.broadcast_arrays(b - s, L - b, h - L, s7v - h), 0)
            ok = (s7v > s) & (np.sum(steps4 > 0, 0) >= 3) & ~np.isnan(np.broadcast_to(s + b + h + L + s7v, steps4.shape[1:]))
        else:
            ok = (b - s >= -TOL) & (L - b >= -TOL) & (h - L >= -TOL) & (s7v - h >= -TOL) & ~np.isnan(s + b + h + L + s7v)
        sm = tomask(ok)
        A, C, T, F = M['1000TB'][1], M['100TB'][1], M['1TB'][1], M['5TB'][1]
        a, c, t, f = A[:, None, None, None, :], C[None, :, None, None, :], T[None, None, :, None, :], F[None, None, None, :, :]
        low = np.maximum(a, c)
        if TOL == 'loose':
            okd = (a < t) & (c < t) & (L > t) & ((f > t) | (L > f)) & ~np.isnan(a + c + t + f + L)
        else:
            okd = (low < t) & (low < f) & (low < L) & (f - t >= -TOL) & (L - f >= -TOL) & ~np.isnan(a + c + t + f + L)
        dm = tomask(okd)
        su, si = np.unique(sm.ravel(), return_index=True); du, di = np.unique(dm.ravel(), return_index=True)
        os_ = np.argsort(-popc(su))[:80]; od = np.argsort(-popc(du))[:80]
        for i in os_:
            for j in od:
                mask = int(su[i] & du[j])
                sel = np.array([(mask >> d) & 1 for d in range(D)], bool)
                if sel.sum() < 4: continue
                pts = {g: M[g][0][x] for g, x in zip(['S+', 'B', 'H+'], np.unravel_index(si[i], sm.shape))}
                pts.update({g: M[g][0][x] for g, x in zip(['1000TB', '100TB', '1TB', '5TB'], np.unravel_index(di[j], dm.shape))}); pts['L'] = lname
                V = np.stack([M[g][1][M[g][0].index(pts[g])] if g != '7B' else s7v for g in G])
                r = greedy(V, sel)
                if r:
                    ksel, m, mm, nf = r
                    res.append((int(ksel.sum()), nf, float(m), float(mm[1] - mm[0]), pts, [uni[d] for d in np.where(ksel)[0]], [float(x) for x in mm]))
    res.sort(key=lambda r: (-r[0], -r[1], -r[3], -r[2]))
    out[f'{THR}_{TOL}'] = res[:10]
    if res:
        n, nf, m, d100, pts, sel, mm = res[0]
        steps = dict(zip(['100TB-1000TB', '1TB-max', '1TB->5TB', '5TB->20TB', 'S+->B', 'B->L', 'L->H+', 'H+->7B'],
                         [mm[1]-mm[0], mm[2]-max(mm[0], mm[1]), mm[3]-mm[2], mm[4]-mm[3], mm[6]-mm[5], mm[4]-mm[6], mm[7]-mm[4], mm[8]-mm[7]]))
        print(f'\n== avg step >= {THR} pp, per-dataset rule {TOL}: {n} datasets, {nf} families', dict(collections.Counter(fam(k) for k in sel)), f'| combos feasible: {len(res)}')
        print('   ckpts', {g: pts[g] for g in G[:-1]}, '| 7B ld094 ck21503')
        print('   means', ' '.join(f'{g}={x:.2f}' for g, x in zip(G, mm)))
        print('   steps', ' '.join(f'{k} {v:+.2f}' for k, v in steps.items()))
        print('   datasets', [f'{fam(k)[:4]}:{k[1]}' for k in sel])
    else:
        print(f'\n== avg step >= {THR} pp, per-dataset rule {TOL}: no feasible combination')
json.dump({str(k): v for k, v in out.items()}, open('/tmp/scaling_frontier_thr.json', 'w'), default=str)
