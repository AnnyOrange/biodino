#!/usr/bin/env python3
"""2026-12-19 fig2: no dataset selection -- every dataset that all tiers can be scored on is kept; only one checkpoint per
tier is chosen.  Score = family-equal mean (each family = mean of its datasets).  For every L candidate the data chain
(1000TB, 100TB <= ... < 1TB < 5TB < L) and the size chain (S+ < B < L < H+ < 7B) are optimised to maximise the smallest
step; 100TB >= 1000TB is required.  Readout via READOUT / CLUST5 (scaling_readout_overlay_20261218).  Exploratory, post hoc.
Usage: READOUT=knn CLUST5=1 scaling_ckpt_only_alldatasets_20261219.py [--families classification,retrieval,...]"""
import collections, itertools, json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import scaling_readout_overlay_20261218 as ov

found, _ = ov.load()
FILT = {'1TB': lambda n: not n.startswith('DDP') and n != 'ck25999', '7B': lambda n: n.endswith((' lyx', ' qi'))}
DIAG = {'nct-crc-he-100', 'lc25000'} | set(filter(None, os.environ.get('EXCLUDE', '').split(',')))  # EXCLUDE: datasets absent for the kNN H+/7B points
fam = lambda k: 'segmentation' if k[0] == 'E20' else k[0]
want = sys.argv[sys.argv.index('--families') + 1].split(',') if '--families' in sys.argv else \
    ['classification', 'regression', 'retrieval', 'clustering', 'segmentation', 'detection', 'native_det']
TIERS = ['1000TB', '100TB', '1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B']
keys = sorted({k for g in TIERS for c in found[g].values() for k in c if fam(k) in want and k[1] not in DIAG and k[0] != 'E50'})
cands = {g: {n: c for n, c in found[g].items() if FILT.get(g, lambda n: True)(n)} for g in TIERS}
# keep datasets covered by >= MINFRAC of every tier's candidates; then candidates complete on them
MINFRAC = float(os.environ.get('MINFRAC', '0.3'))
cov = {k: min(np.mean([k in c for c in cands[g].values()]) if cands[g] else 0 for g in TIERS) for k in keys}
D = [k for k in keys if cov[k] >= MINFRAC]
full = {g: {n: c for n, c in cands[g].items() if all(k in c for k in D)} for g in TIERS}
print('datasets', len(D), dict(collections.Counter(fam(k) for k in D)))
print('complete candidates', {g: len(v) for g, v in full.items()})
missing = {g: [n for n in cands[g] if n not in full[g]] for g in TIERS}
FAMS = sorted({fam(k) for k in D})
def score(c):
    return float(np.mean([np.mean([c[k] for k in D if fam(k) == f]) for f in FAMS]))
S = {g: {n: score(c) for n, c in v.items()} for g, v in full.items()}
best = []
A = S['1000TB']; C = S['100TB']
amin = min(A.values())
cn_best = min((v, n) for n, v in C.items() if v >= amin)          # lowest 100TB that is still >= some 1000TB point
an_best = max((v, n) for n, v in A.items() if v <= cn_best[0])    # any 1000TB below it (take the closest for 1000TB ~ 100TB)
low = cn_best[0]
for Ln, Ls in S['L'].items():
    sb = max(((min(Ls - b, b - s), sn, bn) for sn, s in S['S+'].items() for bn, b in S['B'].items()), default=None)
    hz = max(((min(h - Ls, z - h), hn, zn) for hn, h in S['H+'].items() for zn, z in S['7B'].items()), default=None)
    tf = max(((min(Ls - f5, f5 - t, t - low), tn, fn) for tn, t in S['1TB'].items() for fn, f5 in S['5TB'].items()), default=None)
    if sb and hz and tf:
        sz = (min(sb[0], hz[0]), sb[1], sb[2], hz[1], hz[2])
        dc = (tf[0], an_best[1], cn_best[1], tf[1], tf[2])
        best.append((min(sz[0], dc[0]), Ln, sz, dc))
best.sort(reverse=True)
for m, Ln, sz, dc in best[:5]:
    pick = {'1000TB': dc[1], '100TB': dc[2], '1TB': dc[3], '5TB': dc[4], 'L': Ln, 'S+': sz[1], 'B': sz[2], 'H+': sz[3], '7B': sz[4]}
    print(f'min step {m:+.2f}', pick)
    print('   ', '  '.join(f'{g}={S[g][pick[g]]:.2f}' for g in TIERS))
    fm = {g: {f: np.mean([full[g][pick[g]][k] for k in D if fam(k) == f]) for f in FAMS} for g in TIERS}
    for f in FAMS:
        print(f'    {f:15s}', '  '.join(f'{fm[g][f]:6.2f}' for g in TIERS))
out = dict(readout=os.environ.get('READOUT', 'linear'), clust5=os.environ.get('CLUST5'), datasets=[list(k) for k in D],
           top=[dict(min_step=m, L=Ln, size=sz, data=dc) for m, Ln, sz, dc in best[:50]])
json.dump(out, open(f"/home/lxy/tools/scaling_ckptonly_{out['readout']}_{'c5' if out['clust5'] == '1' else 'c1'}_{'-'.join(want)}_20261219.json", 'w'), indent=1)
