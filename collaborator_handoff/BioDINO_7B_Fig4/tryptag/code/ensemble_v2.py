#!/usr/bin/env python3
"""Mean of node/template probabilities over runs with identical train genes and template lists."""
import argparse, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('--runs', nargs='+', required=True); p.add_argument('--out', required=True)
a = p.parse_args()
Rs = [json.load(open(Path(r) / 'run.json')) for r in a.runs]; Ps = [np.load(Path(r) / 'pred.npz') for r in a.runs]
assert all(R['templates'] == Rs[0]['templates'] for R in Rs), 'template lists differ'
assert all(np.array_equal(P['ids'], Ps[0]['ids']) for P in Ps)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / 'pred.npz', ids=Ps[0]['ids'], **{k: np.mean([P[k] for P in Ps], 0) for k in Ps[0].files if k != 'ids'})
R = dict(Rs[0]); R['args'] = dict(R['args'], ensemble_of=a.runs); R['best_ep'] = [r['best_ep'] for r in Rs]
json.dump(R, open(out / 'run.json', 'w'))
print('ensemble', out)
