#!/usr/bin/env python3
"""Mean of node/template probabilities over runs on the intersection of their ids (templates must match)."""
import argparse, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('--runs', nargs='+', required=True); p.add_argument('--out', required=True)
a = p.parse_args()
Rs = [json.load(open(Path(r) / 'run.json')) for r in a.runs]; Ps = [np.load(Path(r) / 'pred.npz') for r in a.runs]
for R in Rs:
    for k in ('rec_lw', 'rec_loc', 'rec_full'):
        assert R['templates'][k] == Rs[0]['templates'][k], 'template lists differ'
    assert R['trainable'] == Rs[0]['trainable']
common = set(Ps[0]['ids'].tolist())
for P in Ps[1:]:
    common &= set(P['ids'].tolist())
ids = np.array(sorted(common)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
keys = ['node_prob', 't_rec_lw', 't_rec_loc', 't_rec_full']
avg = {}
for k in keys:
    mats = []
    for P in Ps:
        pos = {int(i): j for j, i in enumerate(P['ids'])}; mats.append(P[k][[pos[i] for i in ids]])
    avg[k] = np.mean(mats, 0).astype(np.float32)
np.savez_compressed(out / 'pred.npz', ids=ids, **avg)
R = dict(Rs[0]); R['args'] = dict(R['args'], ensemble_of=a.runs); R['best_ep'] = [r['best_ep'] for r in Rs]
json.dump(R, open(out / 'run.json', 'w')); print('ensemble', out, len(ids))
