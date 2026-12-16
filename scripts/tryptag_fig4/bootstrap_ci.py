#!/usr/bin/env python3
"""Gene-level bootstrap CIs (2,000) for overall metrics, node macro-AP and Complete records of one run."""
import argparse, json
import numpy as np
from sklearn.metrics import average_precision_score
p = argparse.ArgumentParser(); p.add_argument('--per-unit', required=True); p.add_argument('--records', required=True)
p.add_argument('--trainable-run', required=True); p.add_argument('--out', required=True); p.add_argument('--B', type=int, default=2000)
a = p.parse_args()
d = np.load(a.per_unit); rec = json.load(open(a.records)); tr = np.array(json.load(open(f'{a.trainable_run}/run.json'))['trainable'])
genes = d['genes']; ug, inv = np.unique(genes, return_inverse=True)
lw = {(r['gene']): r for r in rec['test_primary_records']}
rng = np.random.default_rng(0); out = {k: [] for k in ('coverage', 'precision', 'recall', 'node_macro_ap', 'lw_acceptance', 'lw_coverage')}
deliv = np.array([lw[g]['delivered'] for g in genes]); corr = np.array([lw[g]['correct'] for g in genes])
cols = [j for j in np.where(tr)[0]]
for b in range(a.B):
    gi = rng.integers(0, len(ug), len(ug)); w = np.bincount(gi, minlength=len(ug))[inv]
    idx = np.repeat(np.arange(len(genes)), w)
    tp, fp, pos = d['tp'][idx].sum(), d['fp'][idx].sum(), d['pos'][idx].sum()
    out['coverage'].append(d['cov'][idx].mean()); out['precision'].append(tp / (tp + fp)); out['recall'].append(tp / pos)
    Y, X = d['Y'][idx], d['X'][idx]; aps = []
    for j in cols:
        v = Y[:, j] >= 0
        if (Y[v, j] == 1).sum() >= 10 and (Y[v, j] == 0).sum():
            aps.append(average_precision_score(Y[v, j], X[v, j]))
    out['node_macro_ap'].append(np.mean(aps))
    M = deliv[idx].sum(); out['lw_acceptance'].append(corr[idx][deliv[idx]].mean() if M else np.nan); out['lw_coverage'].append(M / len(idx))
res = {k: dict(lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5)), sd=float(np.nanstd(v))) for k, v in out.items()}
json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=0))
