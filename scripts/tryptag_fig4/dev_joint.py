#!/usr/bin/env python3
"""Dev joint metrics for one run (one construct per gene): node macro-AP (>=10 Dev positives), coverage/precision/recall with
per-node thresholds locked on Cal (precision >= .9, >= 5 Cal positives). Test is not read. Writes <run>/devjoint.json."""
import hashlib, json, sys
import numpy as np
from sklearn.metrics import average_precision_score
run = sys.argv[1]; L = [json.loads(l) for l in open('labels_v2.jsonl')]
R = json.load(open(f'{run}/run.json')); P = np.load(f'{run}/pred.npz'); tr = np.array(R['trainable'])
pos = {int(i): k for k, i in enumerate(P['ids'])}; pn = P['node_prob']
def stable(x): return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)
prim = {}
for i, x in enumerate(L):
    if x['split'] in ('dev', 'cal') and i in pos:
        h = stable('primary-unit-' + x['gene'] + x['tag'])
        if x['gene'] not in prim or h < prim[x['gene']][0]:
            prim[x['gene']] = (h, i)
U = {s: np.array(sorted(i for _, i in prim.values() if L[i]['split'] == s)) for s in ('dev', 'cal')}
X = {s: pn[[pos[i] for i in U[s]]] for s in U}; Y = {s: np.array([L[i]['y'] for i in U[s]]) for s in U}
hp = np.full(len(tr), np.inf)
for j in np.where(tr)[0]:
    v = Y['cal'][:, j] >= 0
    if (Y['cal'][v, j] == 1).sum() >= 5:
        o = np.argsort(-X['cal'][v, j]); yy = Y['cal'][v, j][o]; pr = np.cumsum(yy) / np.arange(1, len(yy) + 1); ok = np.where(pr >= .9)[0]
        if len(ok):
            hp[j] = X['cal'][v, j][o][ok.max()]
Xd, Yd = X['dev'], Y['dev']; call = (Xd >= hp) & tr
tp = (call & (Yd == 1)).sum(); fp = (call & (Yd == 0)).sum()
aps = [average_precision_score(Yd[Yd[:, j] >= 0, j], Xd[Yd[:, j] >= 0, j]) for j in np.where(tr)[0]
       if (Yd[Yd[:, j] >= 0, j] == 1).sum() >= 10 and (Yd[Yd[:, j] >= 0, j] == 0).sum()]
out = dict(dev_macro_ap=float(np.mean(aps)), dev_coverage=float(call.any(1).mean()), dev_precision=float(tp / (tp + fp)),
           dev_recall=float(tp / (Yd == 1).sum()), n_dev_genes=int(len(U['dev'])))
json.dump(out, open(f'{run}/devjoint.json', 'w')); print(run, json.dumps({k: round(v, 4) for k, v in out.items()}))
