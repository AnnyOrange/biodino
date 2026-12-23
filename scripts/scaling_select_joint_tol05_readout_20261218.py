#!/usr/bin/env python3
# 2026-12-18 readout variant (READOUT/CLUST5 env, scaling_readout_overlay_20261218.py) of the in-house-7B copy of scaling_select_joint_lowscale_tol05_20261217.py: 7B candidates restricted to in-house evaluations (lyx/hxw/qi).
"""2026-12-15: same search, keeps the top 400 combos; the 100TB/1000TB stage is in scaling_lowscale_stage_20261215.py.  2026-12-09 rerun (1TB: original line + 20TB-recipe retrain; new H+/100TB/1PB points). 2026-12-08 selection (user): only 1TB(continued)->5TB->20TB L and S+->B->L->H+->7B matter (100TB/1000TB picked afterwards).
Main figure: family-equal mean step >= THR on every step.  Supplement: every selected dataset drops <= TOL pp at every step.
1TB = continued lines (DDP / cont_full) per user; 7B = any pure-SSL ld094/ld098 point (no E4880).
For each L: unique per-dataset pass masks of both curves -> best combo per mask -> intersect -> greedy drop until
average constraints hold (>= 3 task families).  Exploratory, post hoc (uses test scores)."""
import collections, json, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
import os, scaling_readout_overlay_20261218 as ov
found, _ = ov.load()
TAG = os.environ.get('READOUT', 'linear') + ('_boot' if os.environ.get('BOOTONLY') == '1' else '') + ('_bcell' if os.environ.get('BOOTCELL') == '1' else '') + ('_reglin' if os.environ.get('REG_READOUT') == 'linear' else '') + ('_c5' if os.environ.get('CLUST5') == '1' else '') + ('_7b' + os.environ['FILT7B'].replace(' ', '').replace(',', '-') if os.environ.get('FILT7B') else '') + os.environ.get('TAGX', '')
DIAG = {'nct-crc-he-100', 'lc25000'}
uni = sorted({k for g in ('L',) for c in found[g].values() for k in c
              if k[0] in ('classification', 'clustering', 'retrieval', 'detection', 'E20', 'regression', 'native_det') and k[1] not in DIAG})   # 12-16: + regression, native detection
fam = lambda k: 'segmentation' if k[0] == 'E20' else k[0]
FAMS = sorted({fam(k) for k in uni}); fidx = np.array([FAMS.index(fam(k)) for k in uni]); D = len(uni)
assert D <= 64
# 2026-12-09: DDP/cont 1TB lines excluded (lr 1e-6->1e-7 + bf16 DDP + different eval pipeline); original line + 20TB-recipe retrain only
FILT = {'1TB': lambda n: not n.startswith('DDP') and n != 'ck25999', '7B': lambda n: n.endswith((' lyx', ' qi', ' fp32'))}
if os.environ.get('FILT7B'):   # 2026-12-19: only 7B points whose per-sample outputs are reachable (bootstrap)
    FILT['7B'] = lambda n, keep=set(os.environ['FILT7B'].split(',')): n in keep   # 2026-12-18 (user): 7B = in-house tests only
def mat(g):
    names = sorted(n for n in found[g] if FILT.get(g, lambda n: True)(n))
    return names, np.array([[found[g][n].get(k, np.nan) for k in uni] for n in names])
M = {g: mat(g) for g in ('1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B')}
print('datasets', D, dict(collections.Counter(fam(k) for k in uni)), '| candidates', {g: len(v[0]) for g, v in M.items()}, flush=True)
bits = (np.uint64(1) << np.arange(D, dtype=np.uint64))
tomask = lambda b: np.sum(np.where(b, bits, np.uint64(0)), axis=-1, dtype=np.uint64)
popc = lambda a: np.array([bin(int(x)).count('1') for x in np.ravel(a)]).reshape(np.shape(a))
ORDER = ['1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B']
STEPS = [('1TB', '5TB'), ('5TB', 'L'), ('S+', 'B'), ('B', 'L'), ('L', 'H+'), ('H+', '7B')]

def fmeans(V, sel):
    out = []
    for f in range(len(FAMS)):
        mm = sel & (fidx == f)
        if mm.any(): out.append(V[:, mm].mean(1))
    return (np.mean(out, 0) if out else None), len(out)

def margin(V, sel, thr):
    mm, nf = fmeans(V, sel)
    if mm is None: return -1e9, None, 0
    ix = {g: i for i, g in enumerate(ORDER)}
    return min(mm[ix[b]] - mm[ix[a]] - thr for a, b in STEPS), mm, nf

def greedy(V, sel, thr):
    sel = sel.copy()
    while True:
        mg, mm, nf = margin(V, sel, thr)
        if nf < 3: return None
        if mg >= 0: return sel, mg, mm, nf
        best = None
        for d in np.where(sel)[0]:
            s2 = sel.copy(); s2[d] = False
            m2, _, nf2 = margin(V, s2, thr)
            if nf2 >= 3 and (best is None or m2 > best[0]): best = (m2, d)
        if best is None: return None
        sel[best[1]] = False

def best_per_mask(masks, combos_vals, keymask_top=150):
    """masks: flat uint64 (N,); combos_vals: function idx->score (higher better). Returns list of (mask, idx)."""
    u, inv = np.unique(masks, return_inverse=True)
    pc = popc(u); order = np.argsort(-pc)[:keymask_top]
    out = []
    for o in order:
        idxs = np.where(inv == o)[0]
        sc = combos_vals(idxs, u[o])
        out.append((int(u[o]), int(idxs[int(np.argmax(sc))]), int(pc[o])))
    return out

def mask_sel(mask):
    mask = int(mask); return np.array([(mask >> d) & 1 for d in range(D)], bool)

def rowmeans(X, sel):
    fm = [np.nanmean(X[:, sel & (fidx == f)], 1) for f in range(len(FAMS)) if (sel & (fidx == f)).any()]
    return np.mean(fm, 0)

results = {}
t0 = time.time()
for THR in (1.0,):
    for TOL in (0.5,):   # user 2026-12-17: per-dataset drop <= 0.5 pp   # user 2026-12-14: per-dataset drop <= 0.25 pp, avg steps >= 1 pp
        res = []; best_n = 0
        for li, lname in enumerate(M['L'][0]):
            L = M['L'][1][li]
            if np.isnan(L).all(): continue
            S, B, H, Z = M['S+'][1], M['B'][1], M['H+'][1], M['7B'][1]
            s, b, h, z = S[:, None, None, None], B[None, :, None, None], H[None, None, :, None], Z[None, None, None, :]
            ok = (b - s >= -TOL) & (L - b >= -TOL) & (h - L >= -TOL) & (z - h >= -TOL)
            smask = tomask(ok).ravel(); shp = ok.shape[:4]
            def sval(idxs, mk):
                sel = mask_sel(mk)
                if not sel.any(): return np.full(len(idxs), -1e9)
                a, bb, c, d = np.unravel_index(idxs, shp)
                rs, rb, rh, rz, rl = rowmeans(S, sel)[a], rowmeans(B, sel)[bb], rowmeans(H, sel)[c], rowmeans(Z, sel)[d], rowmeans(L[None], sel)[0]
                return np.min(np.stack([rb - rs, rl - rb, rh - rl, rz - rh]), 0)
            T, F = M['1TB'][1], M['5TB'][1]
            okd = (F[None, :] - T[:, None] >= -TOL) & (L[None, None] - F[None, :] >= -TOL)
            dmask = tomask(okd).ravel(); dshp = okd.shape[:2]
            def dval(idxs, mk):
                sel = mask_sel(mk)
                if not sel.any(): return np.full(len(idxs), -1e9)
                a, bb = np.unravel_index(idxs, dshp)
                rt, rf, rl = rowmeans(T, sel)[a], rowmeans(F, sel)[bb], rowmeans(L[None], sel)[0]
                return np.min(np.stack([rf - rt, rl - rf]), 0)
            SM = best_per_mask(smask, sval, 60); DM = best_per_mask(dmask, dval, 60)
            pairs = sorted(((bin(sm & dm).count('1'), sm & dm, si, di) for sm, si, _ in SM for dm, di, _ in DM), key=lambda r: -r[0])
            seen = set()
            for cnt, mk, si, di in pairs:
                if cnt < max(best_n - 2, 4): break
                if (mk, si, di) in seen: continue
                seen.add((mk, si, di))
                a, bb, c, d = np.unravel_index(si, shp); ta, fb = np.unravel_index(di, dshp)
                V = np.stack([T[ta], F[fb], L, S[a], B[bb], H[c], Z[d]])
                r = greedy(V, mask_sel(mk), THR)
                if r:
                    sel, mg, mm, nf = r
                    n = int(sel.sum()); best_n = max(best_n, n)
                    pts = dict(zip(ORDER, [M['1TB'][0][ta], M['5TB'][0][fb], lname, M['S+'][0][a], M['B'][0][bb], M['H+'][0][c], M['7B'][0][d]]))
                    res.append(dict(n=n, nf=nf, margin=float(mg), means=dict(zip(ORDER, map(float, mm))), pts=pts,
                                    datasets=[list(uni[i]) for i in np.where(sel)[0]]))
        res.sort(key=lambda r: (-r['n'], -r['nf'], -r['margin']))
        results[f'thr{THR}_tol{TOL}'] = res[:400]
        print(f'\n== THR {THR} TOL {TOL}: {len(res)} feasible ({time.time()-t0:.0f}s)', flush=True)
        for r in res[:3]:
            print(f"  n={r['n']} fams={r['nf']} margin={r['margin']:+.2f}", r['pts'])
            print('   means', ' '.join(f'{g}={v:.2f}' for g, v in r['means'].items()))
            print('   ', dict(collections.Counter(fam(tuple(k)) for k in r['datasets'])), [f'{k[0][:4]}:{k[1]}' for k in r['datasets']])
json.dump(dict(uni=[list(k) for k in uni], results=results), open(f'/home/lxy/tools/scaling_joint_tol05_readout_{TAG}_20261218.json', 'w'), indent=1)
