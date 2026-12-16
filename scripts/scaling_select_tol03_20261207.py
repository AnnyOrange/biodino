exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__), 'scaling_select_lib_20261207.py')).read().split('results = []')[0])
TOL = -0.3
s7v = np.array([groups['7B']['ld094 ck21503'].get(k, np.nan) for k in uni])
O = ['1000TB','100TB','1TB','5TB','L','S+','B','H+','7B']
cands = []
for li, lname in enumerate(M['L'][0]):
    L = M['L'][1][li]
    S, B, H = M['S+'][1], M['B'][1], M['H+'][1]
    s, b, h = S[:, None, None, :], B[None, :, None, :], H[None, None, :, :]
    ok = (b - s > TOL) & (L - b > TOL) & (h - L > TOL) & (s7v - h > TOL) & ~np.isnan(s + b + h + L + s7v)
    sm = tomask(ok)
    A, C, T, F = M['1000TB'][1], M['100TB'][1], M['1TB'][1], M['5TB'][1]
    a, c, t, f = A[:, None, None, None, :], C[None, :, None, None, :], T[None, None, :, None, :], F[None, None, None, :, :]
    low = np.maximum(a, c)
    okd = (low < t) & (low < f) & (low < L) & (f - t > TOL) & (L - f > TOL) & ~np.isnan(a + c + t + f + L)
    dm = tomask(okd)
    su, si = np.unique(sm.ravel(), return_index=True); du, di = np.unique(dm.ravel(), return_index=True)
    andm = su[:, None] & du[None, :]; cnt = popc(andm)
    top = cnt.max()
    for i, j in zip(*np.where(cnt >= top - 1)):
        mask = int(andm[i, j])
        pts = {g: M[g][0][x] for g, x in zip(['S+','B','H+'], np.unravel_index(si[i], sm.shape))}
        pts.update({g: M[g][0][x] for g, x in zip(['1000TB','100TB','1TB','5TB'], np.unravel_index(di[j], dm.shape))}); pts['L'] = lname
        cands.append((int(cnt[i, j]), mask, pts))
def agg(mask, pts):
    vec = {g: M[g][1][M[g][0].index(n)] for g, n in pts.items()}; vec['7B'] = s7v
    f = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in range(D):
        if (mask >> d) & 1:
            for g in O: f[fam(uni[d])][g].append(vec[g][d])
    mm = {g: statistics.mean(statistics.mean(f[x][g]) for x in f) for g in O}
    steps = [mm['1TB']-mm['1000TB'], mm['1TB']-mm['100TB'], mm['5TB']-mm['1TB'], mm['L']-mm['5TB'], mm['B']-mm['S+'], mm['L']-mm['B'], mm['H+']-mm['L'], mm['7B']-mm['H+']]
    return mm, steps, len(f)
best = max(c[0] for c in cands)
print('max datasets with every step > -0.3 pp:', best, '| combos at max:', sum(1 for c in cands if c[0] == best))
scored = []
for n, mask, pts in cands:
    mm, steps, nf = agg(mask, pts)
    scored.append((n, nf, min(steps), mask, pts, mm, steps))
scored.sort(key=lambda r: (-r[0], -r[1], -r[2]))
for n, nf, ms, mask, pts, mm, steps in scored[:3]:
    sel = [uni[d] for d in range(D) if (mask >> d) & 1]
    print(f'\n{n} datasets, {nf} families, min aggregate step {ms:+.2f}', dict(collections.Counter(fam(k) for k in sel)))
    print('  ckpts', {g: pts[g] for g in O[:-1]})
    print('  steps', ' '.join(f'{x:+.2f}' for x in steps))
    print('  ', [f'{fam(k)[:4]}:{k[1]}' for k in sel])
import csv
n, nf, ms, mask, pts, mm, steps = scored[0]
vec = {g: M[g][1][M[g][0].index(x)] for g, x in pts.items()}; vec['7B'] = s7v
cols = [('1000TB', '1PB L'), ('100TB', '100TB L'), ('1TB', '1TB L'), ('5TB', '5TB L'), ('L', '20TB L'),
        ('S+', '20TB S+'), ('B', '20TB B'), ('L', '20TB L'), ('H+', '20TB H+'), ('7B', '20TB 7B')]
header = ['task_family', 'dataset', 'metric_x100'] + [f'data: {lab} {pts[g]}' if g != '7B' else '' for g, lab in cols[:5]] \
         + [f'size: {lab} {pts[g] if g != "7B" else "ld094 ck21503"}' for g, lab in cols[5:]] + ['largest_drop_pp']
metric = {'classification': 'balanced_accuracy', 'segmentation': 'E20 test mDice (PanNuke: 3-fold mean)', 'retrieval': 'recall@1 / task metric',
          'clustering': 'NMI', 'detection': 'detection-proxy F1'}
T = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112')
rows = []
for d in range(D):
    if not (mask >> d) & 1: continue
    vals = [vec[g][d] for g, _ in cols]
    drops = [vec[b][d] - vec[a][d] for ch in (['1TB', '5TB', 'L'], ['S+', 'B', 'L', 'H+', '7B']) for a, b in zip(ch, ch[1:])]
    rows.append([fam(uni[d]), uni[d][1], metric.get(fam(uni[d]), '')] + [f'{v:.4f}' for v in vals] + [f'{min(0, min(drops)):.2f}'])
rows.sort()
fams = sorted({r[0] for r in rows})
for fname in fams:
    sub = [r for r in rows if r[0] == fname]
    rows.append([fname, f'{fname}_mean ({len(sub)})', 'equal weight within family'] + [f'{statistics.mean(float(r[3 + i]) for r in sub):.4f}' for i in range(len(cols))] + [''])
rows.append(['all', 'family_equal_mean', 'mean of the family means'] + [f'{mm[g]:.4f}' for g, _ in cols] + [''])
from pathlib import Path as _P
with open(T / 'scaling_9_datasets_planA_tol03_20261207.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(header); w.writerows(rows)
print('\nwritten', T / 'scaling_9_datasets_planA_tol03_20261207.csv')
for r in rows: print('  ', r[0][:5], f'{r[1]:28s}', ' '.join(f'{float(x):7.2f}' for x in r[3:3 + len(cols)]), r[-1])
