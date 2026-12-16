#!/usr/bin/env python3
"""2026-12-09 (user): choose the 100TB and 1000TB points before the final curve selection.
Reference per dataset = minimum over ALL 1TB (original line), 5TB and 20TB L candidates (strict lower envelope, so the
choice stays valid whatever 1/5/20TB points are picked later).  Constraint: 0 <= mean(100TB) - mean(1000TB) <= 0.5 pp
(family-equal mean).  Rank: #datasets where both are below the envelope, then mean margin below the envelope.
Only fully covered points (all 44 datasets).  Exploratory, post hoc."""
import collections, csv, itertools, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/scaling_two_curves_20261208')
f, loc = m.candidates()
ref = f['7B']['ld094 ck21503']
keys = [k for k in ref if k[0] in ('classification', 'clustering', 'retrieval', 'detection', 'E20') and k[1] not in ('nct-crc-he-100', 'lc25000')]
one = {n: c for n, c in f['1TB'].items() if not n.startswith('DDP') and n != 'ck25999'}
pool = list(one.values()) + list(f['5TB'].values()) + list(f['L'].values())
env = {k: min(c[k] for c in pool if k in c) for k in keys}
def fmean(c, ks):
    by = collections.defaultdict(list)
    for k in ks: by[k[0]].append(c[k])
    return st.mean(st.mean(v) for v in by.values())
full = lambda g: {n: c for n, c in f[g].items() if all(k in c for k in keys)}
A, C = full('1000TB'), full('100TB')
print('fully covered: 1000TB', sorted(A), '| 100TB', sorted(C))
res = []
for a, c in itertools.product(A, C):
    ma, mc = fmean(A[a], keys), fmean(C[c], keys)
    if not (0 <= mc - ma <= 0.5): continue
    below = [k for k in keys if max(A[a][k], C[c][k]) < env[k]]
    margin = st.mean(env[k] - max(A[a][k], C[c][k]) for k in keys)
    res.append((len(below), margin, a, c, ma, mc, below))
res.sort(key=lambda r: (-r[0], -r[1]))
for r in res[:8]:
    print(f'{r[0]}/{len(keys)} below envelope, margin {r[1]:+.2f} | 1000TB {r[2]} {r[4]:.2f} | 100TB {r[3]} {r[5]:.2f} (diff {r[5]-r[4]:+.2f})')
n, mg, a, c, ma, mc, below = res[0]
rows = []
for k in sorted(keys):
    rows.append(dict(family=k[0], dataset=k[1], **{f'1000TB {a}': f'{A[a][k]:.2f}', f'100TB {c}': f'{C[c][k]:.2f}'},
                     envelope_min_1_5_20TB=f'{env[k]:.2f}', both_below='yes' if k in below else 'no'))
with open(OUT / 'select_100tb_1000tb_20261209.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('\nnot below envelope:', [(r['family'], r['dataset'], r[f'1000TB {a}'], r[f'100TB {c}'], r['envelope_min_1_5_20TB']) for r in rows if r['both_below'] == 'no'])
json.dump(dict(choice={'1000TB': a, '100TB': c}, means={'1000TB': ma, '100TB': mc}, below=len(below), of=len(keys),
               top=[dict(below=r[0], margin=r[1], a=r[2], c=r[3], ma=r[4], mc=r[5]) for r in res[:10]]),
          open(OUT / 'select_100tb_1000tb_20261209.json', 'w'), indent=1)
