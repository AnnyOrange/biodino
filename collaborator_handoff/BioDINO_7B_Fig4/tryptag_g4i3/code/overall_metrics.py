#!/usr/bin/env python3
"""Overall (uniform node-call) metrics + Complete-record test metrics for one run; units = primary | alt | all.
Per-node high-precision thresholds are the Cal-locked ones stored in the records file (node_hp_thresholds)."""
import argparse, hashlib, json
import numpy as np
from sklearn.metrics import average_precision_score
p = argparse.ArgumentParser(); p.add_argument('--run', required=True); p.add_argument('--records', required=True)
p.add_argument('--labels', default='labels_v2.jsonl'); p.add_argument('--nodes', default='ontology_nodes.json')
p.add_argument('--units', default='primary'); p.add_argument('--out', required=True); p.add_argument('--per-unit', default='')
a = p.parse_args()
R = json.load(open(f'{a.run}/run.json')); P = np.load(f'{a.run}/pred.npz'); rec = json.load(open(a.records))
L = [json.loads(l) for l in open(a.labels)]; nodes = json.load(open(a.nodes))['nodes']
tr = np.array(R['trainable']); hp = np.array([np.inf if rec['node_hp_thresholds'][n] is None else rec['node_hp_thresholds'][n] for n in nodes])
pos = {int(i): k for k, i in enumerate(P['ids'])}; pn = P['node_prob']
def stable(x): return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)
by = {}
for i, x in enumerate(L):
    if x['split'] == 'test' and i in pos:
        by.setdefault(x['gene'], []).append(i)
units = []
for g, cs in by.items():
    cs = sorted(cs, key=lambda i: stable('primary-unit-' + L[i]['gene'] + L[i]['tag']))
    if a.units == 'primary': units.append(cs[0])
    elif a.units == 'alt':
        if len(cs) > 1: units.append(cs[1])
    else: units.extend(cs)
units = np.array(units)
Y = np.array([L[i]['y'] for i in units]); X = pn[[pos[i] for i in units]]
call = (X >= hp) & tr
tp = (call & (Y == 1)).sum(1); fp = (call & (Y == 0)).sum(1); unk = (call & (Y < 0)).sum(1); posn = (Y == 1).sum(1)
aps = []
for j in np.where(tr)[0]:
    v = Y[:, j] >= 0
    if (Y[v, j] == 1).sum() >= 10 and (Y[v, j] == 0).sum():
        aps.append(average_precision_score(Y[v, j], X[v, j]))
res = dict(units=a.units, N=int(len(units)), genes=int(len({L[i]['gene'] for i in units})),
           coverage=float(call.any(1).mean()), precision=float(tp.sum() / (tp.sum() + fp.sum())), recall=float(tp.sum() / posn.sum()),
           unjudgeable=int(unk.sum()), precision_if_unjudgeable_wrong=float(tp.sum() / (tp.sum() + fp.sum() + unk.sum())),
           node_macro_ap=float(np.mean(aps)), n_ap_nodes=len(aps))
if a.units == 'primary':
    for lvl in ('rec_lw', 'rec_loc'):
        t = rec['levels'][lvl]['test']; res[lvl] = {k: t[k] for k in ('N', 'M', 'C', 'acceptance', 'acceptance_lower95', 'coverage', 'top1_exact_all')}
        res[lvl]['decoder'] = rec['levels'][lvl].get('decoder'); res[lvl]['conf'] = rec['levels'][lvl]['conf_choice']
json.dump(res, open(a.out, 'w'), indent=1)
if a.per_unit:
    np.savez(a.per_unit, units=units, genes=np.array([L[i]['gene'] for i in units]), tp=tp, fp=fp, unk=unk, pos=posn, cov=call.any(1), Y=Y, X=X)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, dict)}))
