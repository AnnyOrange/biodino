import statistics, sys
sys.path.insert(0, '.')
import build_scaling_monotonicity_20261203 as m
found, _ = m.candidates()
groups = {g: dict(v) for g, v in found.items()}
print('groups:', {g: len(v) for g, v in groups.items()})
plan = [('1000TB', 'seed1_ck4999'), ('100TB', 'ck7999'), ('1TB', 'DDP ck15374'), ('5TB', 'no-GRAM ck43028'), ('L', 'ck22935'),
        ('S+', 'ck5367'), ('B', 'ck13175'), ('H+', 'ck17567'), ('7B', 'ld094 ck21503')]
for g, n in plan:
    if n not in groups.get(g, {}):
        print('MISSING', g, n, '| examples:', sorted(groups.get(g, {}))[:12])
seven = groups['7B']['ld094 ck21503']
DIAG = {'nct-crc-he-100', 'lc25000'}
uni = sorted(k for k in seven if k[0] not in ('E50', 'segmentation', 'regression') and k[1] not in DIAG)
import collections
fam = lambda k: 'segmentation' if k[0] == 'E20' else k[0]
print(len(uni), 'datasets for ld094 ck21503:', dict(collections.Counter(fam(k) for k in uni)))
cov = {g: {n: sum(1 for k in uni if k in v) for n, v in groups[g].items()} for g in groups}
for g in ('1000TB','100TB','1TB','5TB','L','S+','B','H+'):
    full = sum(1 for c in cov[g].values() if c == len(uni))
    print(f'{g:7s} candidates {len(cov[g]):3d}  full coverage {full:3d}  max coverage {max(cov[g].values())}')
import numpy as np, itertools, json
from pathlib import Path
D = len(uni)
def mat(g):
    names = sorted(groups[g])
    return names, np.array([[groups[g][n].get(k, np.nan) for k in uni] for n in names])
M = {g: mat(g) for g in ('1000TB','100TB','1TB','5TB','L','S+','B','H+')}
s7 = np.array([seven[k] for k in uni])
bits = (np.uint64(1) << np.arange(D, dtype=np.uint64))
def tomask(b):  # b: (..., D) bool
    return np.sum(np.where(b, bits, np.uint64(0)), axis=-1, dtype=np.uint64)
popc = np.vectorize(lambda x: bin(int(x)).count('1'))
results = []
for li, lname in enumerate(M['L'][0]):
    L = M['L'][1][li]
    S, B, H = M['S+'][1], M['B'][1], M['H+'][1]
    s, b, h = S[:, None, None, :], B[None, :, None, :], H[None, None, :, :]
    steps = np.stack(np.broadcast_arrays(b - s, L - b, h - L, s7 - h), 0)
    size_ok = (s7 > s) & (np.sum(steps > 0, 0) >= 3)
    size_ok &= ~np.isnan(np.broadcast_to(s + b + h + L + s7, size_ok.shape))
    size_mask = tomask(size_ok)                                   # (24,20,14)
    A, C, T, F = M['1000TB'][1], M['100TB'][1], M['1TB'][1], M['5TB'][1]
    a, c, t, f = A[:, None, None, None, :], C[None, :, None, None, :], T[None, None, :, None, :], F[None, None, None, :, :]
    data_ok = (a < t) & (c < t) & (L > t) & ((f > t) | (L > f))
    data_ok &= ~np.isnan(a + c + t + f + L)
    data_mask = tomask(data_ok)                                   # (8,6,40,17)
    su, si = np.unique(size_mask.ravel(), return_index=True)
    du, di = np.unique(data_mask.ravel(), return_index=True)
    pc_s, pc_d = popc(su), popc(du)
    # only keep candidates that could beat current best
    order_s = np.argsort(-pc_s)[:400]; order_d = np.argsort(-pc_d)[:400]
    andm = su[order_s][:, None] & du[order_d][None, :]
    cnt = popc(andm)
    for idx in np.argsort(-cnt.ravel())[:200]:
        i, j = np.unravel_index(idx, cnt.shape)
        results.append((int(cnt[i, j]), lname, np.unravel_index(si[order_s[i]], size_mask.shape), np.unravel_index(di[order_d[j]], data_mask.shape), int(andm[i, j])))
results.sort(key=lambda r: -r[0])
print('best number of datasets passing both curves:', results[0][0], '| distinct top results:', sum(1 for r in results if r[0] == results[0][0]))
json.dump([(r[0], r[1], [int(x) for x in r[2]], [int(x) for x in r[3]], r[4]) for r in results[:400]], open('/tmp/scaling_top.json', 'w'))
top = [r for r in results if r[0] == results[0][0]]
seen = set()
for cnt, lname, si, di, mask in top:
    key = (lname, tuple(int(x) for x in si), tuple(int(x) for x in di))
    if key in seen: continue
    seen.add(key)
    sel = [k for d, k in enumerate(uni) if (mask >> d) & 1]
    pts = dict(zip(['S+','B','H+'], [M[g][0][i] for g, i in zip(['S+','B','H+'], si)]))
    pts.update(zip(['1000TB','100TB','1TB','5TB'], [M[g][0][i] for g, i in zip(['1000TB','100TB','1TB','5TB'], di)]))
    pts['L'] = lname
    vec = {g: M[g][1][M[g][0].index(n)] for g, n in pts.items()}; vec['7B'] = s7
    def fammean(v):
        f = collections.defaultdict(list)
        for d, k in enumerate(uni):
            if (mask >> d) & 1: f[fam(k)].append(v[d])
        return statistics.mean(statistics.mean(x) for x in f.values())
    order = ['1000TB','100TB','1TB','5TB','L','S+','B','H+','7B']
    mm = {g: fammean(vec[g]) for g in order}
    print(f'\n{cnt} datasets | families:', dict(collections.Counter(fam(k) for k in sel)))
    print('  checkpoints:', {g: pts[g] for g in order[:-1]})
    print('  family-equal means:', {g: round(mm[g], 2) for g in order})
    print('  key steps (pp): 1TB→5TB %+.2f 5TB→20TB %+.2f | S+→B %+.2f B→L %+.2f L→H+ %+.2f H+→7B %+.2f' % (
        mm['5TB']-mm['1TB'], mm['L']-mm['5TB'], mm['B']-mm['S+'], mm['L']-mm['B'], mm['H+']-mm['L'], mm['7B']-mm['H+']))
    print('  datasets:', [k[1] for k in sel])
